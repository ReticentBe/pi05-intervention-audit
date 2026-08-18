"""Verify the shared direct LIBERO-to-PI0.5 runtime path on one case.

This is a manual integration preflight for every experiment family that uses
``core.runtime``. It loads the real checkpoint, samples one action chunk,
executes one action, and verifies that an environment-plus-queue snapshot can
be restored without changing the next queued action.
"""

import argparse
import os

import numpy as np
import torch
from core.branching import execute_queue
from core.runtime import load_runtime, make_env, make_queue, required_path
from libero.libero import benchmark


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Verify the shared direct LIBERO-to-PI0.5 runtime on one case"
    )
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--init-state-index", type=int, required=True)
    parser.add_argument("--env-seed", type=int, required=True)
    parser.add_argument("--noise-seed", type=int, required=True)
    parser.add_argument("--execution-horizon", type=int, required=True)
    return parser.parse_args()


def _assert_same_queue_state(expected, actual) -> None:
    assert expected["offset"] == actual["offset"]
    assert expected["next_call_index"] == actual["next_call_index"]
    assert expected["sample_trace"] == actual["sample_trace"]

    if expected["actions"] is None:
        assert actual["actions"] is None
    else:
        np.testing.assert_array_equal(expected["actions"], actual["actions"])


def main() -> None:
    args = _parse_args()

    checkpoint = required_path("PI05_CHECKPOINT")
    tokenizer_path = required_path("PI05_TOKENIZER")
    device = torch.device(os.environ.get("PI05_DEVICE", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "PI05_DEVICE requests CUDA, but torch.cuda.is_available() is False."
        )

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task = suite.get_task(args.task_id)
    env, init_states = make_env(task)
    if not 0 <= args.init_state_index < len(init_states):
        raise ValueError(
            f"init_state_index={args.init_state_index} is outside "
            f"[0, {len(init_states)})"
        )

    try:
        runtime = load_runtime(checkpoint, tokenizer_path, device)
        env.reset(seed=args.env_seed, init_state_index=args.init_state_index)
        queue = make_queue(
            runtime,
            task.language,
            args.noise_seed,
            args.execution_horizon,
        )

        first_step = execute_queue(env, queue, max_steps=1)
        if first_step["executed_steps"] != 1:
            raise RuntimeError(
                "Expected one executed action during runtime verification, got "
                f"{first_step['executed_steps']}"
            )
        if first_step["executed_actions"].shape != (1, 7):
            raise RuntimeError(
                "Expected one 7-D LIBERO action, got "
                f"{first_step['executed_actions'].shape}"
            )
        if not np.isfinite(first_step["executed_actions"]).all():
            raise RuntimeError("PI0.5 produced a non-finite action")

        frozen_env_state = env.save_state()
        frozen_queue_state = queue.snapshot()

        if args.execution_horizon > 1:
            next_action = queue.pop(env.obs)
            queue.restore(frozen_queue_state)
            _assert_same_queue_state(frozen_queue_state, queue.snapshot())
            restored_next_action = queue.pop(env.obs)
            np.testing.assert_array_equal(restored_next_action, next_action)

        env.step(np.zeros(7, dtype=np.float32))
        env.restore_state(frozen_env_state)
        np.testing.assert_array_equal(env.env.get_sim_state(), frozen_env_state["sim"])

        queue.restore(frozen_queue_state)
        _assert_same_queue_state(frozen_queue_state, queue.snapshot())

        print("runtime verification passed")
        print(
            "renderer: "
            f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '<unset>')}, "
            f"PYOPENGL_PLATFORM={os.environ.get('PYOPENGL_PLATFORM', '<unset>')}"
        )
        print(f"suite: {args.suite}")
        print(f"task: {task.name}")
        print(f"init state index: {args.init_state_index}")
        print(f"execution horizon: {args.execution_horizon}")
        print(f"first action: {first_step['executed_actions'][0]}")
        print(f"native chunk shape: {queue.sample_trace[0]['native_chunk_shape']}")
        print(f"retained queue shape: {queue.sample_trace[0]['retained_chunk_shape']}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
