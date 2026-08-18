"""Direct LIBERO-to-PI0.5 inference bridge.

Upstream provenance:
- Hugging Face LeRobot v0.6.1 (Apache-2.0)
  - ``envs/libero.py``: ``LiberoEnv._format_raw_obs``
  - ``envs/utils.py``: ``preprocess_observation``
  - ``processor/env_processor.py``: ``LiberoProcessorStep``
  - ``policies/factory.py``: ``make_pre_post_processors``
  - ``policies/pi05/modeling_pi05.py``: ``PI05Policy.predict_action_chunk``

This module deliberately uses a direct ``OffScreenRenderEnv`` wrapper rather
than LeRobot's vectorized, auto-reset evaluation wrapper. State restoration
and noise-controlled action-chunk sampling therefore remain explicit.
"""

from pathlib import Path

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS


def load_pi05_bundle(checkpoint, device, overrides):
    """Load a PI0.5 checkpoint together with its matching processors.

    The policy, preprocessor, and postprocessor are one checkpoint-specific
    bundle and must be used together for inference. ``overrides`` is only for
    runtime-dependent processor settings, such as device or a local tokenizer
    path; the checkpoint's saved normalization statistics are still restored.
    """
    policy_config = PreTrainedConfig.from_pretrained(
        pretrained_name_or_path=checkpoint, local_files_only=True
    )

    if not isinstance(policy_config, PI05Config):
        raise TypeError(f"Expected PI05Config, got {type(policy_config).__name__}")

    policy_config.pretrained_path = Path(checkpoint)
    policy_config.device = str(device)

    policy = PI05Policy.from_pretrained(
        checkpoint, config=policy_config, local_files_only=True, strict=True
    )

    policy.eval()

    policy_preprocessor, policy_postprocessor = make_pre_post_processors(
        policy_config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides=overrides,
    )

    return policy, policy_preprocessor, policy_postprocessor


def _format_raw_obs(raw_obs):
    """Map a flat direct LIBERO observation to LeRobot's intermediate layout.

    This is the direct, unbatched counterpart of LeRobot's
    ``LiberoEnv._format_raw_obs``. It intentionally does not involve a
    ``SyncVectorEnv`` or LeRobot's automatic-reset wrapper.
    """
    camera_names = ["agentview_image", "robot0_eye_in_hand_image"]

    camera_name_mapping = {
        "agentview_image": "image",
        "robot0_eye_in_hand_image": "image2",
    }

    images = {}
    for camera_name in camera_names:
        image = raw_obs[camera_name]
        images[camera_name_mapping[camera_name]] = image

    eef_pos = raw_obs.get("robot0_eef_pos")
    eef_quat = raw_obs.get("robot0_eef_quat")

    gripper_qpos = raw_obs.get("robot0_gripper_qpos")
    gripper_qvel = raw_obs.get("robot0_gripper_qvel")
    joint_pos = raw_obs.get("robot0_joint_pos")
    joint_vel = raw_obs.get("robot0_joint_vel")
    obs = {
        "pixels": images,
        "robot_state": {
            "eef": {
                "pos": eef_pos,  # (3,)
                "quat": eef_quat,  # (4,)
            },
            "gripper": {
                "qpos": gripper_qpos,  # (2,)
                "qvel": gripper_qvel,  # (2,)
            },
            "joints": {
                "pos": joint_pos,  # (7,)
                "vel": joint_vel,  # (7,)
            },
        },
    }

    return obs


def _add_batch_dim(value):
    """Wrap direct OffScreenRenderEnv NumPy leaves as a B=1 batch."""
    if isinstance(value, dict):
        return {key: _add_batch_dim(item) for key, item in value.items()}

    if isinstance(value, np.ndarray):
        return value[None, ...]

    return value


def offscreen_obs_to_pi05_input(
    raw_obs, instruction, env_preprocessor, policy_preprocessor
):
    """Build a B=1, model-ready PI0.5 batch from one direct LIBERO observation.

    This composes LeRobot's environment-side preprocessing with the checkpoint
    policy preprocessor. The result contains the image tensors, 8-D state, and
    tokenized language fields required by ``PI05Policy.predict_action_chunk``.
    """
    observation = _format_raw_obs(raw_obs)
    observation = _add_batch_dim(observation)
    observation = preprocess_observation(observation)

    observation["task"] = [instruction]

    observation = env_preprocessor(observation)

    observation = policy_preprocessor(observation)

    return observation


def _make_noise(policy, batch, seed):
    """Create deterministic standard-normal noise for one PI0.5 action chunk.

    A local ``torch.Generator`` prevents sampling from mutating PyTorch's global
    RNG state. The shape matches PI0.5's native sampler:
    ``(B, chunk_size, max_action_dim)``, not the final 7-D action shape.
    """
    tokens = batch[OBS_LANGUAGE_TOKENS]
    batch_size = tokens.shape[0]
    device = tokens.device

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))

    return torch.randn(
        (
            batch_size,
            policy.config.chunk_size,
            policy.config.max_action_dim,
        ),
        generator=generator,
        device=device,
        dtype=torch.float32,
    )


def sample_action_chunk(policy, batch, policy_postprocessor, noise_seed):
    """Sample one postprocessed PI0.5 action chunk from a prepared batch.

    This intentionally calls ``predict_action_chunk`` rather than
    ``select_action`` so refresh timing and the noise seed remain
    under the control. The returned tensor has shape ``(B, T, 7)``
    after the checkpoint policy postprocessor and before direct-environment
    conversion.
    """
    noise = _make_noise(policy, batch, noise_seed)

    normalized_chunk = policy.predict_action_chunk(
        batch,
        noise=noise,
    )

    env_chunk = policy_postprocessor(normalized_chunk)
    return env_chunk


def to_env_actions(env_chunk):
    """Convert a B=1 postprocessed chunk to direct LIBERO NumPy actions.

    LIBERO's official environment postprocessor is identity in this setup.
    Returns an array of shape ``(T, 7)``; the rollout loop decides how many
    actions from the chunk to execute.
    """
    if env_chunk.shape[0] != 1:
        raise ValueError(
            "Expected a postprocessed PI0.5 chunk with B=1, got "
            f"shape {tuple(env_chunk.shape)}"
        )
    return env_chunk[0].detach().cpu().numpy().astype(np.float32)
