# PI0.5 Intervention Audit

## Research question

Under matched execution budgets, which test-time intervention families show
a measurable repair capability, and what failure modes delimit that capability?

The longer-term goal is an online intervention selector. This release builds
the controlled comparisons needed before one can be learned, separating the
effects of replanning, policy-supported branching, and corrective motion on a
failure trajectory.

In particular, we ask:

- Does changing the query-and-execution horizon alter outcomes?
- Does the policy's own local action support contain a better continuation?
- When it does not, is there still a physically feasible corrective motion?

The [mathematical notes](docs/MATHEMATICAL_NOTES.md) formalize this audit and
derive reward-guided steering as a proposed, unimplemented extension.
A short [research path](docs/RESEARCH_PATH.md) explains how the earlier
experiments led to that question.

## Motivation and prior work

Action chunks can reduce policy queries and keep motion smooth, but they also
require a decision about when to observe and query again.
[OpenVLA-OFT](https://arxiv.org/abs/2502.19645) motivates action chunking.
[PACE](https://arxiv.org/abs/2606.00537) gives a more specific rule: replan
near slow points in a predicted chunk, and keep longer prefixes during smooth
motion.

A policy can also produce several plausible next chunks.
[VGAS](https://arxiv.org/abs/2602.07399) and
[ELASTIC](https://arxiv.org/abs/2606.31132) use extra test-time samples, while
[FailSafe](https://arxiv.org/abs/2510.01642) studies explicit recovery when
ordinary rollout is not enough.

Our immediate motivation came from an earlier LIBERO-PRO audit. After a stable
grasp, PI0.5 sometimes carried the correct object toward an old or wrong
destination after a position shift. This concrete grounding failure motivates
the reward-guided direction now in progress.

[VLS](https://arxiv.org/abs/2602.03973),
[DreamVLA](https://arxiv.org/abs/2507.04447), and
[VLA-Corrector](https://arxiv.org/abs/2607.01804) suggest reward- or
prediction-guided correction. For the frozen PI0.5/LIBERO setup, we first
compare simpler interventions at the same state and action budget.

## Intervention ladder

The first three families below are implemented. Reward-guided steering is in
progress. All implemented experiments use deterministic chunk noise, simulator
state restoration, and paired action budgets.

| Family                               | What changes                                           | Information used                                                      |
| ------------------------------------ | ------------------------------------------------------ | --------------------------------------------------------------------- |
| Fixed horizon                        | How many actions run before the next policy query      | Observation and queue state                                           |
| Queue branch / Sample-K              | Keep the queue or replace it with fresh policy samples | Observation and policy samples                                        |
| GT pre-grasp primitive               | Insert a Cartesian servo motion toward the object      | Privileged simulator object position                                  |
| Reward-guided steering (in progress) | Bias policy sampling with a reward direction           | Intended to use visible signals; not yet part of the released runtime |

## Main empirical findings

These small, controlled studies guide the next experiments and describe
selected failure modes rather than a benchmark-wide ranking.

The released `configs/study.yaml` is a minimal standard-LIBERO demonstration.
The headline findings below come from the full LIBERO-PRO audit; its selected
case configurations are not included in this release.

- **Horizon changes results.** On a selected 40-case PRO set, H10 and H5 both
  succeeded on 28 cases, but H10 used 17.1 policy calls on average versus 32.5
  for H5. Choosing the best outcome after the fact from H5, H10, H25, and H50
  reached 35/40. A broader exploratory sweep still found 27/40 cases that
  failed at every tested horizon.

- **One-shot resampling did not repair the tested post-grasp failures.** We froze six
  wrong-destination states: two each from LIBERO-Goal task 2, LIBERO-10 task
  4, and LIBERO-Goal task 9. Three banks of 20 fresh chunks per state gave 360
  one-chunk candidates; none made positive progress toward the new target. In
  two matched Task-6 success states, all 120 candidates moved toward the
  correct goal. The result is consistent with an OOD grounding error;
  repeated closed-loop Sample-K remains open.

- **Some failures have a physical targeting gap.** In six fixed init0
  LIBERO-PRO position-shift cases with five paired seeds each, baseline PI0.5
  succeeded in 1/30 episodes and a GT-object-position pre-grasp primitive in
  11/30. There were 11 rescues, 1 harm, and 18 failures in both conditions.
  This is a privileged upper bound on a selected sample.

## Repository map

| Path                                | Purpose                                                                                                          |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `core/`                             | Shared environment, PI0.5 loading, deterministic action queue, state snapshots, JSONL helpers, and GT primitive. |
| `configs/study.yaml`                | Cases, seeds, action budgets, horizons, branch points, and primitive settings.                                   |
| `experiments/run_horizons.py`       | Paired H5/H10/H25/H50 sweep.                                                                                     |
| `experiments/run_queue_branches.py` | Frozen-state branches for continue, refresh, and Sample-K.                                                       |
| `experiments/run_gt_pregrasp.py`    | Paired baseline versus GT pre-grasp upper bound.                                                                 |
| `experiments/verify_runtime.py`     | Optional machine check for the real PI0.5/LIBERO bridge and exact restore.                                       |

## Reproduction status

The repository does not include the PI0.5 checkpoint, PaliGemma tokenizer, or
LIBERO assets. It needs CUDA plus compatible LeRobot and LIBERO installations.
Install a CUDA-compatible PyTorch build first, then install the direct Python
dependencies:

```bash
pip install -r requirements.txt
```

Set the local model paths before running an experiment:

```bash
export PI05_CHECKPOINT=/path/to/pi05_checkpoint
export PI05_TOKENIZER=/path/to/paligemma_tokenizer
export PI05_DEVICE=cuda
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

Renderer identity is part of the experimental condition, so keep it fixed
within a paired comparison. The results reported in this README were collected
with the OSMesa renderer (`MUJOCO_GL=osmesa`), not EGL.

Before using a new machine or environment, run this recommended sanity check.
It loads the real checkpoint, executes one action, and checks exact simulator
and queue restoration.

```bash
python -m experiments.verify_runtime \
  --suite libero_spatial \
  --task-id 0 \
  --init-state-index 0 \
  --env-seed 0 \
  --noise-seed 42 \
  --execution-horizon 10
```

The three experiment scripts read the same YAML and write new JSONL files:

```bash
python -m experiments.run_horizons \
  configs/study.yaml \
  --output outputs/horizons.jsonl

python -m experiments.run_queue_branches \
  configs/study.yaml \
  --phase all \
  --state-dir outputs/queue_states \
  --output outputs/queue_branches.jsonl

python -m experiments.run_gt_pregrasp \
  configs/study.yaml \
  --output outputs/gt_pregrasp.jsonl
```
