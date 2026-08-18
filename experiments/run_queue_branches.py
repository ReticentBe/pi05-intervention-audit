"""Collect and evaluate frozen-state queue branches for PI0.5 on LIBERO."""

import argparse
import json
import os
from pathlib import Path

import torch
import yaml
from core.branching import evaluate_candidate_bank, execute_queue
from core.jsonl import prepare_output_path, write_jsonl_line
from core.runtime import load_runtime, make_env, make_queue, required_path
from libero.libero import benchmark

STATE_INDEX_NAME = "states.jsonl"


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

    queue_branches = study.get("queue_branches")
    if not isinstance(queue_branches, dict):
        raise ValueError(f"Expected a 'queue_branches' section in {config_path}")

    if not queue_branches.get("candidate_count"):
        raise ValueError("'queue_branches.candidate_count' must not be empty")

    if not queue_branches.get("groups"):
        raise ValueError("'queue_branches.groups' must not be empty")

    return study, queue_branches


def _resolve_indices(selection, count, field_name):
    if selection == "all":
        return range(count)

    if not isinstance(selection, list):
        raise ValueError(
            f"{field_name} must be 'all' or a list of indices, got {selection!r}"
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


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Collect or evaluate frozen-state PI0.5 queue branches"
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to the intervention-study YAML file.",
    )
    parser.add_argument(
        "--phase",
        choices=["collect", "evaluate", "all"],
        default="all",
        help="Run source collection, branch evaluation, or both.",
    )
    parser.add_argument(
        "--state-dir",
        type=Path,
        required=True,
        help="Directory containing states.jsonl and frozen-state payloads.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination JSONL for branch-evaluation results.",
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_ids",
        metavar="STATE_ID",
        help="Run only this generated frozen-state ID; may be passed more than once.",
    )

    args = parser.parse_args()
    if args.phase in {"evaluate", "all"} and args.output is None:
        parser.error("--output is required for --phase evaluate or all")
    return args


def _source_case_id(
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


def _state_id(source_case_id, execution_horizon, freeze_step):
    return f"{source_case_id}-H{execution_horizon}-freeze{freeze_step:03d}"


def _summarize_branch(result):
    """Select JSON-safe branch fields and omit the NumPy action trace."""
    return {
        "condition": result["condition"],
        "candidate_index": result["candidate_index"],
        "is_refresh_candidate": result.get("is_refresh_candidate", False),
        "success": result["success"],
        "done": result["done"],
        "stop_reason": result["stop_reason"],
        "executed_steps": result["executed_steps"],
        "wall_time_s": result["wall_time_s"],
        "queue_offset_at_branch_entry": result["queue_offset_at_branch_entry"],
        "next_call_index_at_branch_entry": result["next_call_index_at_branch_entry"],
        "forced_refresh": result["forced_refresh"],
        "policy_sample_trace": result["policy_sample_trace"],
    }


def _resolve_group_settings(study, queue_branches, group) -> dict:
    """Resolve one queue-branch group and validate its freeze protocol."""
    group_id = group["id"]
    suite_name = group["suite"]
    execution_horizon = group["execution_horizon"]
    freeze_steps = group["freeze_steps"]

    if "action_budget" in group:
        action_budget = group["action_budget"]
    else:
        action_budget = study["episode_budgets"][suite_name]

    if not isinstance(action_budget, int) or action_budget <= 0:
        raise ValueError(
            f"{group_id}.action_budget must be a positive integer, got {action_budget!r}"
        )

    if execution_horizon <= 0:
        raise ValueError(f"{group_id}.execution_horizon must be positive")

    if not freeze_steps:
        raise ValueError(f"{group_id}.freeze_steps must not be empty")

    if freeze_steps != sorted(freeze_steps):
        raise ValueError(f"{group_id}.freeze_steps must be in increasing order")

    if len(freeze_steps) != len(set(freeze_steps)):
        raise ValueError(f"{group_id}.freeze_steps contains duplicates")

    for freeze_step in freeze_steps:
        if not 0 < freeze_step < action_budget:
            raise ValueError(
                f"{group_id}: freeze step {freeze_step} is outside "
                f"(0, {action_budget})"
            )
        if freeze_step % execution_horizon == 0:
            raise ValueError(
                f"{group_id}: freeze step {freeze_step} lies at a queue boundary"
            )

    return {
        "group_id": group_id,
        "suite": suite_name,
        "task_ids": group["task_ids"],
        "init_state_indices": group["init_state_indices"],
        "env_seed": group["env_seed"],
        "base_noise_seed": group["base_noise_seed"],
        "execution_horizon": execution_horizon,
        "freeze_steps": freeze_steps,
        "action_budget": action_budget,
        "candidate_count": group.get(
            "candidate_count",
            queue_branches["candidate_count"],
        ),
    }


def _settings_by_id(study, queue_branches) -> dict[str, dict]:
    settings_by_id = {}
    for group in queue_branches["groups"]:
        settings = _resolve_group_settings(study, queue_branches, group)
        group_id = settings["group_id"]
        if group_id in settings_by_id:
            raise ValueError(f"Duplicate queue-branch group id: {group_id}")
        settings_by_id[group_id] = settings
    return settings_by_id


def _prepare_collection_dir(state_dir: Path) -> Path:
    if state_dir.exists() and any(state_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to mix a new collection into non-empty state directory: {state_dir}"
        )
    state_dir.mkdir(parents=True, exist_ok=True)
    return state_dir / STATE_INDEX_NAME


def _state_index_path(state_dir: Path) -> Path:
    index_path = state_dir / STATE_INDEX_NAME
    if not index_path.is_file():
        raise FileNotFoundError(f"Frozen-state index does not exist: {index_path}")
    return index_path


def _assert_requested_ids_found(requested_case_ids, matched_case_ids) -> None:
    missing_case_ids = requested_case_ids - matched_case_ids
    if missing_case_ids:
        raise ValueError(f"Unknown state id(s): {sorted(missing_case_ids)}")


def collect_states(
    study,
    settings_by_id,
    runtime,
    state_dir,
    requested_case_ids,
) -> set[str]:
    """Run source rollouts and persist each requested nonterminal freeze state."""
    index_path = state_dir / STATE_INDEX_NAME
    matched_case_ids = set()
    written_state_ids = set()

    with index_path.open("x", encoding="utf-8") as index_file:
        for settings in settings_by_id.values():
            suite_name = settings["suite"]
            suite = benchmark.get_benchmark_dict()[suite_name]()
            task_ids = _resolve_indices(
                settings["task_ids"],
                suite.n_tasks,
                f"{suite_name}.task_ids",
            )

            for task_id in task_ids:
                task = suite.get_task(task_id)
                env, init_states = make_env(task)
                try:
                    init_state_indices = _resolve_indices(
                        settings["init_state_indices"],
                        len(init_states),
                        f"{suite_name}.task{task_id}.init_state_indices",
                    )

                    for init_state_index in init_state_indices:
                        source_case_id = _source_case_id(
                            suite_name,
                            task_id,
                            init_state_index,
                            settings["env_seed"],
                            settings["base_noise_seed"],
                        )
                        state_ids_by_step = {
                            freeze_step: _state_id(
                                source_case_id,
                                settings["execution_horizon"],
                                freeze_step,
                            )
                            for freeze_step in settings["freeze_steps"]
                        }
                        selected_freeze_steps = [
                            freeze_step
                            for freeze_step in settings["freeze_steps"]
                            if not requested_case_ids
                            or state_ids_by_step[freeze_step] in requested_case_ids
                        ]
                        if not selected_freeze_steps:
                            continue

                        matched_case_ids.update(
                            state_ids_by_step[freeze_step]
                            for freeze_step in selected_freeze_steps
                        )

                        env.reset(
                            seed=settings["env_seed"],
                            init_state_index=init_state_index,
                        )
                        source_queue = make_queue(
                            runtime,
                            task.language,
                            settings["base_noise_seed"],
                            settings["execution_horizon"],
                        )

                        source_steps = 0
                        source_stop_reason = None
                        frozen_by_step = {}

                        for freeze_step in selected_freeze_steps:
                            segment = execute_queue(
                                env,
                                source_queue,
                                max_steps=freeze_step - source_steps,
                            )
                            source_steps += segment["executed_steps"]

                            if (
                                source_steps != freeze_step
                                or segment["success"]
                                or segment["done"]
                            ):
                                source_stop_reason = segment["stop_reason"]
                                break

                            env_state = env.save_state()
                            queue_state = source_queue.snapshot()
                            if queue_state["actions"] is None or not 0 < queue_state[
                                "offset"
                            ] < len(queue_state["actions"]):
                                raise RuntimeError(
                                    f"{source_case_id}, step {freeze_step}: "
                                    "expected an in-queue branch state"
                                )

                            frozen_by_step[freeze_step] = {
                                "env_state": env_state,
                                "queue_state": queue_state,
                            }

                        for freeze_step in selected_freeze_steps:
                            state_id = state_ids_by_step[freeze_step]
                            if state_id in written_state_ids:
                                raise ValueError(
                                    f"Duplicate frozen-state id: {state_id}"
                                )
                            written_state_ids.add(state_id)

                            record = {
                                "study": study["study"],
                                "experiment": "queue_branch_collection",
                                "state_id": state_id,
                                "group_id": settings["group_id"],
                                "source_case_id": source_case_id,
                                "suite": suite_name,
                                "task_id": task_id,
                                "task_name": task.name,
                                "instruction": task.language,
                                "env_seed": settings["env_seed"],
                                "init_state_index": init_state_index,
                                "base_noise_seed": settings["base_noise_seed"],
                                "execution_horizon": settings["execution_horizon"],
                                "freeze_step": freeze_step,
                                "action_budget": settings["action_budget"],
                                "remaining_action_budget": (
                                    settings["action_budget"] - freeze_step
                                ),
                                "source_executed_steps": source_steps,
                                "source_stop_reason": source_stop_reason,
                            }

                            frozen_state = frozen_by_step.get(freeze_step)
                            if frozen_state is None:
                                record["status"] = "source_not_branchable"
                            else:
                                queue_state = frozen_state["queue_state"]
                                state_file = f"{state_id}.pt"
                                torch.save(
                                    {
                                        "env_state": frozen_state["env_state"],
                                        "queue_state": queue_state,
                                    },
                                    state_dir / state_file,
                                )
                                record.update(
                                    {
                                        "status": "ready",
                                        "state_file": state_file,
                                        "source_queue_offset": queue_state["offset"],
                                        "source_queue_length": len(
                                            queue_state["actions"]
                                        ),
                                        "source_next_call_index": queue_state[
                                            "next_call_index"
                                        ],
                                        "source_policy_sample_trace": queue_state[
                                            "sample_trace"
                                        ],
                                    }
                                )

                            write_jsonl_line(index_file, record)
                            print(f"collected {state_id}: {record['status']}")
                finally:
                    env.close()

    return matched_case_ids


def _load_state_records(index_path: Path) -> list[dict]:
    with index_path.open("r", encoding="utf-8") as index_file:
        return [json.loads(line) for line in index_file if line.strip()]


def _validate_cached_state_settings(record, settings) -> None:
    """Allow K changes, but reject source-protocol changes under one group ID."""
    for field in (
        "suite",
        "env_seed",
        "base_noise_seed",
        "execution_horizon",
        "action_budget",
    ):
        if record[field] != settings[field]:
            raise ValueError(
                f"{record['state_id']}: cached {field}={record[field]!r} "
                f"does not match current group {settings['group_id']!r}"
            )

    if record["freeze_step"] not in settings["freeze_steps"]:
        raise ValueError(
            f"{record['state_id']}: freeze step is absent from current group "
            f"{settings['group_id']!r}"
        )


def evaluate_states(
    settings_by_id,
    runtime,
    state_dir,
    output_path,
    requested_case_ids,
) -> set[str]:
    """Restore saved states and evaluate continue, refresh, and Sample-K branches."""
    state_records = _load_state_records(_state_index_path(state_dir))
    matched_case_ids = set()

    with output_path.open("x", encoding="utf-8") as output_file:
        for state_record in state_records:
            state_id = state_record["state_id"]
            if requested_case_ids and state_id not in requested_case_ids:
                continue
            matched_case_ids.add(state_id)

            result_record = dict(state_record)
            result_record["experiment"] = "queue_branch"

            if state_record["status"] != "ready":
                write_jsonl_line(output_file, result_record)
                print(f"evaluated {state_id}: {result_record['status']}")
                continue

            group_id = state_record["group_id"]
            if group_id not in settings_by_id:
                raise ValueError(
                    f"{state_id}: no current queue-branch group named {group_id!r}"
                )
            settings = settings_by_id[group_id]
            _validate_cached_state_settings(state_record, settings)

            suite = benchmark.get_benchmark_dict()[state_record["suite"]]()
            task = suite.get_task(state_record["task_id"])
            env, _init_states = make_env(task)
            try:
                env.reset(
                    seed=state_record["env_seed"],
                    init_state_index=state_record["init_state_index"],
                )
                queue = make_queue(
                    runtime,
                    state_record["instruction"],
                    state_record["base_noise_seed"],
                    state_record["execution_horizon"],
                )
                payload = torch.load(
                    state_dir / state_record["state_file"],
                    weights_only=False,
                )
                bank = evaluate_candidate_bank(
                    env=env,
                    queue=queue,
                    env_state=payload["env_state"],
                    queue_state=payload["queue_state"],
                    max_steps=state_record["remaining_action_budget"],
                    candidate_count=settings["candidate_count"],
                )
            finally:
                env.close()

            fresh_candidates = [
                _summarize_branch(result) for result in bank["fresh_candidates"]
            ]
            successful_candidate_indices = [
                result["candidate_index"]
                for result in fresh_candidates
                if result["success"]
            ]
            result_record.update(
                {
                    "status": "evaluated",
                    "candidate_count": settings["candidate_count"],
                    "continue": _summarize_branch(bank["continue"]),
                    "refresh": fresh_candidates[0],
                    "fresh_candidates": fresh_candidates,
                    "sample_k_oracle": {
                        "success": bool(successful_candidate_indices),
                        "successful_candidate_indices": successful_candidate_indices,
                    },
                }
            )
            write_jsonl_line(output_file, result_record)
            print(
                f"evaluated {state_id}: "
                f"continue={result_record['continue']['success']}, "
                f"refresh={result_record['refresh']['success']}, "
                f"oracle={result_record['sample_k_oracle']['success']}"
            )

    return matched_case_ids


def main() -> None:
    args = _parse_args()
    study, queue_branches = _load_study(args.config)
    settings_by_id = _settings_by_id(study, queue_branches)

    if args.phase in {"collect", "all"}:
        _prepare_collection_dir(args.state_dir)
    else:
        _state_index_path(args.state_dir)

    if args.phase in {"evaluate", "all"}:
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

    if args.phase in {"collect", "all"}:
        collected_case_ids = collect_states(
            study,
            settings_by_id,
            runtime,
            args.state_dir,
            requested_case_ids,
        )
        _assert_requested_ids_found(requested_case_ids, collected_case_ids)

    if args.phase in {"evaluate", "all"}:
        evaluated_case_ids = evaluate_states(
            settings_by_id,
            runtime,
            args.state_dir,
            args.output,
            requested_case_ids,
        )
        _assert_requested_ids_found(requested_case_ids, evaluated_case_ids)


if __name__ == "__main__":
    main()
