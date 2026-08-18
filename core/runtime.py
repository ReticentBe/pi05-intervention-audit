"""Shared construction helpers for direct PI0.5 LIBERO experiments."""

import os
from dataclasses import dataclass
from pathlib import Path

import torch
from lerobot.processor.env_processor import LiberoProcessorStep
from lerobot.processor.pipeline import PolicyProcessorPipeline
from libero.libero import get_libero_path

from .branching import ActionChunkQueue
from .env import Env
from .policy import load_pi05_bundle


@dataclass
class PolicyRuntime:
    """Policy and processors shared by collection and evaluation."""

    policy: object
    env_preprocessor: object
    policy_preprocessor: object
    policy_postprocessor: object


def required_path(variable_name: str) -> Path:
    """Read one required local runtime path from the environment."""
    value = os.environ.get(variable_name)
    if value is None:
        raise RuntimeError(f"Set ${variable_name} before running this script.")

    path = Path(value).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"${variable_name} does not exist: {path}")
    return path


def make_env(task) -> tuple[Env, object]:
    """Build one direct LIBERO environment and load its initial states."""
    bddl_path = (
        Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    )
    init_states_path = (
        Path(get_libero_path("init_states"))
        / task.problem_folder
        / Path(task.init_states_file).name
    )
    init_states = torch.load(init_states_path, weights_only=False)
    return Env(bddl_path, init_states), init_states


def make_queue(runtime, instruction, base_noise_seed, execution_horizon):
    """Build a fresh queue that shares a loaded policy runtime."""
    return ActionChunkQueue(
        policy=runtime.policy,
        instruction=instruction,
        env_preprocessor=runtime.env_preprocessor,
        policy_preprocessor=runtime.policy_preprocessor,
        policy_postprocessor=runtime.policy_postprocessor,
        base_noise_seed=base_noise_seed,
        execution_horizon=execution_horizon,
    )


def load_runtime(checkpoint: Path, tokenizer_path: Path, device: torch.device):
    """Load PI0.5 and the processors needed for direct LIBERO inference."""
    processor_overrides = {
        "device_processor": {"device": str(device)},
        "tokenizer_processor": {"tokenizer_name": str(tokenizer_path)},
    }
    policy, policy_preprocessor, policy_postprocessor = load_pi05_bundle(
        checkpoint,
        device,
        processor_overrides,
    )
    return PolicyRuntime(
        policy=policy,
        env_preprocessor=PolicyProcessorPipeline(steps=[LiberoProcessorStep()]),
        policy_preprocessor=policy_preprocessor,
        policy_postprocessor=policy_postprocessor,
    )
