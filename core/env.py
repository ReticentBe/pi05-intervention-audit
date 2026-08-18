"""Direct LIBERO environment wrapper for controlled rollouts and branching.

The wrapper uses ``OffScreenRenderEnv`` rather than LeRobot's Gym wrapper so it
does not auto-reset at termination and can retain a policy-observation snapshot
alongside simulator state for branching.
"""

import copy

import libero.libero.envs.bddl_utils as bddl_utils
import numpy as np
from libero.libero.envs import OffScreenRenderEnv


def _flatten_goal_predicates(goal_state):
    """Turn a nested LIBERO BDDL goal into individual predicates"""
    if not isinstance(goal_state, (list, tuple)) or not goal_state:
        return [] if goal_state is None else [goal_state]

    first = goal_state[0]

    if isinstance(first, (list, tuple)):
        predicates = []
        for item in goal_state:
            predicates.extend(_flatten_goal_predicates(item))
        return predicates

    if str(first).lower() == "and":
        predicates = []
        for item in goal_state[1:]:
            predicates.extend(_flatten_goal_predicates(item))
        return predicates

    return [goal_state]


class Env:
    """Expose one controllable LIBERO task instance and its branchable state."""

    def __init__(self, bddl_path, init_states, res=256):
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=res,
            camera_widths=res,
        )
        self.init_states = init_states
        self._parsed_problem = bddl_utils.robosuite_parse_problem(str(bddl_path))

    def reset(self, seed, init_state_index):
        """Reset to one indexed LIBERO initial state and settle the physics."""
        self.env.seed(seed)
        raw_obs = self.env.reset()
        raw_obs = self.env.set_init_state(
            self.init_states[init_state_index % len(self.init_states)]
        )
        for _ in range(10):
            raw_obs, _reward, _done, _info = self.env.step([0, 0, 0, 0, 0, 0, -1])
        self.obs = raw_obs
        return raw_obs

    def step(self, action):
        """Apply one direct 7-D LIBERO action without automatic reset."""
        action_array = np.asarray(action)
        self.obs, _reward, _done, _info = self.env.step(action_array)
        return self.obs, _done

    def is_success(self):
        return bool(self.env.check_success())

    def eef_position(self):
        """Return the current end-effector position from the raw observation."""
        return np.asarray(
            self.obs["robot0_eef_pos"],
            dtype=np.float64,
        ).copy()

    def body_position(self, body_name):
        """Return a body's privileged MuJoCo world position."""
        body_id = self.env.sim.model.body_name2id(body_name)
        position = self.env.sim.data.body_xpos[body_id]
        return np.asarray(position, dtype=np.float64).copy()

    def manipulation_object_name(self):
        """Infer the single moved object from an On/In LIBERO goal."""
        parsed_problem = self._parsed_problem

        pairs = []
        for predicate in _flatten_goal_predicates(parsed_problem.get("goal_state")):
            if not isinstance(predicate, (list, tuple)) or len(predicate) < 3:
                continue

            relation = str(predicate[0]).lower()
            if relation not in {"on", "in"}:
                continue

            pair = (str(predicate[1]), str(predicate[2]))
            if pair not in pairs:
                pairs.append(pair)

        if len(pairs) == 1:
            return pairs[0][0]

        if not pairs:
            raise ValueError("GT pre-grasp applies only to tasks with an On/In goal")

        raise ValueError(f"GT pre-grasp is ambiguous: found goal pairs {pairs}")

    def object_position(self, object_name):
        """Return a task object's current privileged world position."""
        observation_key = f"{object_name}_pos"
        if observation_key in self.obs:
            return np.asarray(
                self.obs[observation_key],
                dtype=np.float64,
            ).copy()

        try:
            return self.body_position(object_name)
        except ValueError:
            return self.body_position(f"{object_name}_main")

    def save_state(self):
        """Snapshot simulator state and the exact raw observation seen by policy."""
        return {
            "sim": self.env.get_sim_state().copy(),
            "obs": copy.deepcopy(self.obs),
        }

    def restore_state(self, state):
        """Restore simulator dynamics and the cached policy observation snapshot."""
        self.env.set_state(state["sim"])
        self.env.sim.forward()

        np.testing.assert_array_equal(
            self.env.get_sim_state(),
            state["sim"],
        )

        self.obs = copy.deepcopy(state["obs"])
        return self.obs

    def close(self):
        self.env.close()
