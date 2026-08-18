"""Run paired fixed-horizon PI0.5 rollouts from a YAML study."""

import argparse
import os
from pathlib import Path

import torch
import yaml
from core.branching import execute_queue
from core.jsonl import prepare_output_path, write_jsonl_line
from core.runtime import load_runtime, make_env, make_queue, required_path
from libero.libero import benchmark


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

    fixed_horizon = study.get("fixed_horizon")
    if not isinstance(fixed_horizon, dict):
        raise ValueError(f"Expected a 'fixed_horizon' section in {config_path}")

    if not fixed_horizon.get("horizons"):
        raise ValueError("'fixed_horizon.horizons' must not be empty")

    if not fixed_horizon.get("groups"):
        raise ValueError("'fixed_horizon.groups' must not be empty")

    return study, fixed_horizon


def _resolve_indices(selection, count, field_name):
    if selection == "all":
        return range(count)

    if not isinstance(selection, list):
        raise ValueError(
            f"{field_name} must be 'all' or a list of indices, " f"got {selection!r}"
        )

    if len(selection) != len(set(selection)):
        raise ValueError(f"{field_name} contains duplicate indices")

    invalid_indices = [
        index
        for index in selection
        if not isinstance(index, int) or index < 0 or index >= count
    ]
    if invalid_indices:
        raise ValueError(
            f"{field_name} has invalid indices {invalid_indices}; "
            f"valid range is [0, {count})"
        )

    return selection


def _case_id(
    suite_name,
    task_id,
    init_state_index,
    env_seed,
    base_noise_seed,
):
    return (
        f"{suite_name}-task{task_id:02d}"
        f"-init{init_state_index:02d}"
        f"-env{env_seed}"
        f"-noise{base_noise_seed}"
    )


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Run paired fixed-horizon PI0.5 rollout"
    )

    parser.add_argument(
        "config",
        type=Path,
        help="Path to the intervention-study YAML file.",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Destination JSONL file."
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        metavar="CASE_ID",
        help="Run only this declared case; may be passed more than once.",
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    study, fixed_horizon = _load_study(args.config)

    checkpoint = required_path("PI05_CHECKPOINT")
    tokenizer_path = required_path("PI05_TOKENIZER")
    device = torch.device(os.environ.get("PI05_DEVICE", "cuda"))

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "PI05_DEVICE requests CUDA, but torch.cuda.is_available() is False."
        )

    prepare_output_path(args.output)

    runtime = load_runtime(checkpoint, tokenizer_path, device)

    requested_case_ids = set(args.case_ids or [])
    matched_case_ids = set()

    with args.output.open("x", encoding="utf-8") as output_file:

        for group in fixed_horizon["groups"]:
            suite_name = group["suite"]
            env_seed = group["env_seed"]
            base_noise_seed = group["base_noise_seed"]
            if "action_budget" in group:
                action_budget = group["action_budget"]
            else:
                action_budget = study["episode_budgets"][suite_name]

            if not isinstance(action_budget, int) or action_budget <= 0:
                raise ValueError(
                    f"{suite_name}.action_budget must be a positive integer, "
                    f"got {action_budget!r}"
                )

            suite = benchmark.get_benchmark_dict()[suite_name]()
            task_ids = _resolve_indices(
                group["task_ids"],
                suite.n_tasks,
                f"{suite_name}.task_ids",
            )

            for task_id in task_ids:
                task = suite.get_task(task_id)

                env, init_states = make_env(task)

                init_state_indices = _resolve_indices(
                    group["init_state_indices"],
                    len(init_states),
                    f"{suite_name}.task{task_id}.init_state_indices",
                )

                try:
                    for init_state_index in init_state_indices:

                        case_id = _case_id(
                            suite_name,
                            task_id,
                            init_state_index,
                            env_seed,
                            base_noise_seed,
                        )

                        if requested_case_ids and case_id not in requested_case_ids:
                            continue
                        matched_case_ids.add(case_id)

                        env.reset(
                            seed=env_seed,
                            init_state_index=init_state_index,
                        )
                        start_state = env.save_state()

                        for horizon in fixed_horizon["horizons"]:
                            env.restore_state(start_state)

                            queue = make_queue(
                                runtime,
                                task.language,
                                base_noise_seed,
                                horizon,
                            )

                            result = execute_queue(env, queue, max_steps=action_budget)

                            expected_queries = (
                                result["executed_steps"] + horizon - 1
                            ) // horizon

                            actual_queries = len(result["policy_sample_trace"])
                            if actual_queries != expected_queries:
                                raise RuntimeError(
                                    f"{case_id}, H={horizon}: expected {expected_queries} "
                                    f"policy queries, got {actual_queries}"
                                )

                            record = {
                                "study": study["study"],
                                "experiment": "fixed_horizon",
                                "case_id": case_id,
                                "suite": suite_name,
                                "task_id": task_id,
                                "task_name": task.name,
                                "instruction": task.language,
                                "env_seed": env_seed,
                                "init_state_index": init_state_index,
                                "base_noise_seed": base_noise_seed,
                                "execution_horizon": horizon,
                                "action_budget": action_budget,
                                "success": result["success"],
                                "done": result["done"],
                                "stop_reason": result["stop_reason"],
                                "executed_steps": result["executed_steps"],
                                "wall_time_s": result["wall_time_s"],
                                "policy_sample_trace": result["policy_sample_trace"],
                            }

                            write_jsonl_line(output_file, record)

                            print(
                                f"{case_id} H={horizon}: "
                                f"success={record['success']}, "
                                f"steps={record['executed_steps']}, "
                                f"queries={actual_queries}"
                            )
                finally:
                    env.close()

        missing_case_ids = requested_case_ids - matched_case_ids
        if missing_case_ids:
            raise ValueError(f"Unknown case id(s): {sorted(missing_case_ids)}")


if __name__ == "__main__":
    main()
