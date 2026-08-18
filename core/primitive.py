"""Privileged GT pre-grasp controller for direct LIBERO environments."""

import numpy as np


def run_pregrasp_servo(
    env,
    object_name,
    pregrasp_height,
    max_steps,
    max_action,
    meters_per_action,
    tolerance,
):
    """Move the open gripper to a GT object's pre-grasp position."""

    initial_eef = env.eef_position()
    initial_object = env.object_position(object_name)

    safe_z = max(
        float(initial_eef[2]),
        float(initial_object[2]) + float(pregrasp_height),
    )
    targets = [
        np.asarray([initial_eef[0], initial_eef[1], safe_z]),
        np.asarray([initial_object[0], initial_object[1], safe_z]),
        np.asarray(
            [
                initial_object[0],
                initial_object[1],
                initial_object[2] + float(pregrasp_height),
            ]
        ),
    ]

    stage = 0
    servo_steps = 0
    done = False
    reached_pregrasp = False

    while servo_steps < max_steps:
        eef = env.eef_position()
        error = targets[stage] - eef

        if np.linalg.norm(error) <= tolerance:
            stage += 1
            if stage == len(targets):
                reached_pregrasp = True
                break
            continue

        translation = np.clip(
            error / meters_per_action,
            -max_action,
            max_action,
        )
        action = np.concatenate(
            [
                translation,
                np.zeros(3),
                np.asarray([-1.0]),
            ]
        ).astype(np.float32)

        _, done = env.step(action)
        servo_steps += 1

        if done:
            break

    final_eef = env.eef_position()
    final_object = env.object_position(object_name)
    final_target = np.asarray(
        [
            final_object[0],
            final_object[1],
            final_object[2] + float(pregrasp_height),
        ]
    )

    if reached_pregrasp:
        stop_reason = "reached_pregrasp"
    elif done:
        stop_reason = "environment_done"
    else:
        stop_reason = "servo_step_limit"

    return {
        "object_name": object_name,
        "reached_pregrasp": reached_pregrasp,
        "stop_reason": stop_reason,
        "servo_steps": servo_steps,
        "initial_eef_position": initial_eef.tolist(),
        "initial_object_position": initial_object.tolist(),
        "final_eef_position": final_eef.tolist(),
        "final_object_position": final_object.tolist(),
        "final_pregrasp_error": float(np.linalg.norm(final_target - final_eef)),
    }
