import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .policy import offscreen_obs_to_pi05_input, sample_action_chunk, to_env_actions

NOISE_CALL_STRIDE = 1_000_003


@dataclass
class ActionChunkQueue:
    """A queued PI0.5 action prefix with reproducible refreshes."""

    policy: object
    instruction: str
    env_preprocessor: object
    policy_preprocessor: object
    policy_postprocessor: object
    base_noise_seed: int
    execution_horizon: int
    actions: np.ndarray | None = field(default=None, init=False)
    offset: int = field(default=0, init=False)
    next_call_index: int = field(default=0, init=False)
    sample_trace: list[dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        if self.execution_horizon <= 0:
            raise ValueError(
                f"execution_horizon must be positive, got {self.execution_horizon}"
            )

    @staticmethod
    def candidate_noise_seed(base_seed, call_index, candidate_index=0):
        """Derive one stable local seed for a query/candidate pair."""
        return (base_seed + call_index * NOISE_CALL_STRIDE + candidate_index) % (
            2**63 - 1
        )

    def refresh(self, raw_obs, candidate_index=0):
        """Replace the queue with a fresh, reproducibly sampled action chunk."""

        call_index = self.next_call_index
        noise_seed = self.candidate_noise_seed(
            base_seed=self.base_noise_seed,
            call_index=call_index,
            candidate_index=candidate_index,
        )

        observation = offscreen_obs_to_pi05_input(
            raw_obs, self.instruction, self.env_preprocessor, self.policy_preprocessor
        )
        env_chunk = sample_action_chunk(
            self.policy, observation, self.policy_postprocessor, noise_seed
        )
        chunk = to_env_actions(env_chunk)

        if self.execution_horizon > len(chunk):
            raise ValueError(
                f"execution_horizon={self.execution_horizon} exceeds "
                f"native chunk length {len(chunk)}"
            )

        self.actions = chunk[: self.execution_horizon].copy()
        self.offset = 0
        self.next_call_index += 1

        metadata = {
            "call_index": call_index,
            "candidate_index": candidate_index,
            "noise_seed": noise_seed,
            "native_chunk_shape": tuple(chunk.shape),
            "execution_horizon": self.execution_horizon,
            "retained_chunk_shape": tuple(self.actions.shape),
        }
        self.sample_trace.append(metadata.copy())
        return metadata

    def pop(self, raw_obs):
        if self.actions is None or self.offset >= len(self.actions):
            self.refresh(raw_obs)

        action = self.actions[self.offset].copy()
        self.offset += 1
        return action

    def snapshot(self):
        """Capture the queue state needed to restart a paired branch."""
        return {
            "actions": None if self.actions is None else self.actions.copy(),
            "offset": self.offset,
            "next_call_index": self.next_call_index,
            "sample_trace": copy.deepcopy(self.sample_trace),
        }

    def restore(self, state):
        """Restore a queue state returned by :meth:`snapshot`."""
        self.actions = None if state["actions"] is None else state["actions"].copy()
        self.offset = state["offset"]
        self.next_call_index = state["next_call_index"]
        self.sample_trace = copy.deepcopy(state["sample_trace"])


def execute_queue(env, queue, max_steps):
    """Execute queued actions until success, termination, or the step budget."""
    if max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {max_steps}.")
    done = False
    success = env.is_success()
    actions = []

    start_time = time.perf_counter()
    for _ in range(max_steps):
        if done or success:
            break
        action = queue.pop(env.obs)
        _, done = env.step(action)
        success = env.is_success()
        actions.append(action.copy())

    if success:
        terminal = "success"
    elif done:
        terminal = "environment_done"
    else:
        terminal = "action_budget_exhausted"

    executed_actions = np.asarray(actions, dtype=np.float32).reshape(-1, 7)

    return {
        "executed_actions": executed_actions,
        "executed_steps": len(executed_actions),
        "done": bool(done),
        "success": bool(success),
        "stop_reason": terminal,
        "policy_sample_trace": copy.deepcopy(queue.sample_trace),
        "wall_time_s": time.perf_counter() - start_time,
    }


def run_from_frozen_state(
    env,
    queue,
    env_state,
    queue_state,
    max_steps,
    condition,
    candidate_index=None,
):
    """Run one continuation or forced-refresh branch from matching state."""
    env.restore_state(env_state)
    queue.restore(queue_state)

    entry_offset = queue.offset
    entry_call_index = queue.next_call_index

    if condition == "continue":
        refresh_metadata = None

    elif condition == "fresh_candidate":
        if candidate_index is None or candidate_index < 0:
            raise ValueError(
                f"candidate_index must be non-negative, got {candidate_index}"
            )
        refresh_metadata = queue.refresh(env.obs, candidate_index=candidate_index)

    else:
        raise ValueError(
            f"condition must be 'continue' or 'fresh_candidate', got {condition!r}"
        )

    result = execute_queue(env, queue, max_steps)
    result.update(
        {
            "condition": condition,
            "candidate_index": candidate_index,
            "forced_refresh": refresh_metadata,
            "queue_offset_at_branch_entry": entry_offset,
            "next_call_index_at_branch_entry": entry_call_index,
        }
    )
    return result


def evaluate_candidate_bank(
    env,
    queue,
    env_state,
    queue_state,
    max_steps,
    candidate_count,
):
    """Compare continuation with a bank of fresh policy chunks."""
    if candidate_count <= 0:
        raise ValueError(f"candidate_count must be positive, got {candidate_count}.")

    continue_result = run_from_frozen_state(
        env,
        queue,
        env_state,
        queue_state,
        max_steps,
        condition="continue",
    )

    fresh_candidates = []
    for candidate_index in range(candidate_count):
        result = run_from_frozen_state(
            env,
            queue,
            env_state,
            queue_state,
            max_steps,
            condition="fresh_candidate",
            candidate_index=candidate_index,
        )
        result["is_refresh_candidate"] = candidate_index == 0
        fresh_candidates.append(result)

    return {
        "continue": continue_result,
        "fresh_candidates": fresh_candidates,
    }
