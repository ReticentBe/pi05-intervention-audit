"""Run paired baseline and privileged GT pre-grasp rollouts."""

import argparse
import os
from pathlib import Path

import torch
import yaml
from core.branching import execute_queue
from core.jsonl import prepare_output_path, write_jsonl_line
from core.primitive import run_pregrasp_servo
from core.runtime import load_runtime, make_env, make_queue, required_path
from libero.libero import benchmark


def _run_condition(
    env,
    runtime,
    instruction,
    base_noise_seed,
    execution_horizon,
    action_budget,
    primitive_config=None,
):
    servo = None

    if primitive_config is not None:
        object_name = env.manipulation_object_name()

        servo = run_pregrasp_servo(
            env=env,
            object_name=object_name,
            pregrasp_height=primitive_config["pregrasp_height"],
            max_steps=min(
                primitive_config["max_servo_steps"],
                action_budget,
            ),
            max_action=primitive_config["max_action"],
            meters_per_action=primitive_config["meters_per_action"],
            tolerance=primitive_config["tolerance"],
        )

    servo_steps = 0 if servo is None else servo["servo_steps"]
    remaining_action_budget = action_budget - servo_steps

    queue = make_queue(
        runtime,
        instruction,
        base_noise_seed,
        execution_horizon,
    )

    policy_rollout = None
    if (
        remaining_action_budget > 0
        and not env.is_success()
        and (servo is None or servo["stop_reason"] != "environment_done")
    ):
        policy_rollout = execute_queue(
            env,
            queue,
            max_steps=remaining_action_budget,
        )

    return {
        "servo": servo,
        "servo_steps": servo_steps,
        "remaining_action_budget": remaining_action_budget,
        "policy_rollout": policy_rollout,
        "success": env.is_success(),
    }


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run paired baseline and GT pre-grasp PI0.5 rollouts"
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the intervention-study YAML file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSONL file.",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        metavar="CASE_ID",
        help="Run only this declared GT case; may be passed more than once.",
    )
    return parser.parse_args()


def _load_study(config_path: Path) -> tuple[dict, dict]:
    with config_path.open("r", encoding="utf-8") as file:
        study = yaml.safe_load(file)

    if not isinstance(study, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")

    episode_budgets = study.get("episode_budgets")
    if not isinstance(episode_budgets, dict) or not episode_budgets:
        raise ValueError(
            f"Expected a non-empty 'episode_budgets' mapping in {config_path}"
        )

    gt_pregrasp = study.get("gt_pregrasp")
    if not isinstance(gt_pregrasp, dict):
        raise ValueError(f"Expected a 'gt_pregrasp' section in {config_path}")

    if not isinstance(gt_pregrasp.get("servo"), dict):
        raise ValueError("'gt_pregrasp.servo' must be a mapping")

    if not gt_pregrasp.get("cases"):
        raise ValueError("'gt_pregrasp.cases' must not be empty")

    return study, gt_pregrasp


def _summarize_rollout(result):
    if result is None:
        return None

    return {
        "success": result["success"],
        "done": result["done"],
        "stop_reason": result["stop_reason"],
        "executed_steps": result["executed_steps"],
        "wall_time_s": result["wall_time_s"],
        "policy_sample_trace": result["policy_sample_trace"],
    }


def _summarize_condition(result):
    return {
        "success": result["success"],
        "servo": result["servo"],
        "servo_steps": result["servo_steps"],
        "remaining_action_budget": result["remaining_action_budget"],
        "policy_rollout": _summarize_rollout(result["policy_rollout"]),
    }


def main() -> None:
    args = _parse_args()
    study, gt_pregrasp = _load_study(args.config)

    prepare_output_path(args.output)

    checkpoint = required_path("PI05_CHECKPOINT")
    tokenizer_path = required_path("PI05_TOKENIZER")
    device = torch.device(os.environ.get("PI05_DEVICE", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "PI05_DEVICE requests CUDA, but torch.cuda.is_available() is False."
        )

    runtime = load_runtime(checkpoint, tokenizer_path, device)

    requested_case_ids = set(args.case_ids or [])
    matched_case_ids = set()

    with args.output.open("x", encoding="utf-8") as output_file:
        for case in gt_pregrasp["cases"]:
            case_id = case["id"]
            if requested_case_ids and case_id not in requested_case_ids:
                continue
            matched_case_ids.add(case_id)

            suite_name = case["suite"]
            action_budget = case.get(
                "action_budget",
                study["episode_budgets"][suite_name],
            )
            if not isinstance(action_budget, int) or action_budget <= 0:
                raise ValueError(
                    f"{case_id}.action_budget must be a positive integer, "
                    f"got {action_budget!r}"
                )
            suite = benchmark.get_benchmark_dict()[suite_name]()
            task = suite.get_task(case["task_id"])
            env, init_states = make_env(task)

            try:
                init_state_index = case["init_state_index"]
                if not 0 <= init_state_index < len(init_states):
                    raise ValueError(
                        f"{case_id}.init_state_index={init_state_index} is "
                        f"outside [0, {len(init_states)})"
                    )

                env.reset(
                    seed=case["env_seed"],
                    init_state_index=init_state_index,
                )
                start_state = env.save_state()

                baseline = _run_condition(
                    env=env,
                    runtime=runtime,
                    instruction=task.language,
                    base_noise_seed=case["base_noise_seed"],
                    execution_horizon=case["execution_horizon"],
                    action_budget=action_budget,
                )

                env.restore_state(start_state)

                primitive_config = gt_pregrasp["servo"]

                gt_result = _run_condition(
                    env=env,
                    runtime=runtime,
                    instruction=task.language,
                    base_noise_seed=case["base_noise_seed"],
                    execution_horizon=case["execution_horizon"],
                    action_budget=action_budget,
                    primitive_config=primitive_config,
                )

                record = {
                    "study": study["study"],
                    "experiment": "gt_pregrasp",
                    "case_id": case_id,
                    "suite": suite_name,
                    "task_id": case["task_id"],
                    "task_name": task.name,
                    "instruction": task.language,
                    "env_seed": case["env_seed"],
                    "init_state_index": init_state_index,
                    "base_noise_seed": case["base_noise_seed"],
                    "execution_horizon": case["execution_horizon"],
                    "action_budget": action_budget,
                    "servo_config": primitive_config,
                    "baseline": _summarize_condition(baseline),
                    "gt_pregrasp": _summarize_condition(gt_result),
                }
                write_jsonl_line(output_file, record)

                print(
                    f"{case_id}: "
                    f"baseline={baseline['success']}, "
                    f"gt_pregrasp={gt_result['success']}, "
                    f"servo_steps={gt_result['servo_steps']}"
                )
            finally:
                env.close()

    missing_case_ids = requested_case_ids - matched_case_ids
    if missing_case_ids:
        raise ValueError(f"Unknown GT case id(s): {sorted(missing_case_ids)}")


if __name__ == "__main__":
    main()
