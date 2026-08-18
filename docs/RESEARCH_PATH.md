# Research path

The project began with a practical question: once PI0.5 has produced an action
chunk, what is worth changing at test time? This page follows the few results
that made that question more concrete.

## Start with the action queue

The first variable was the execution horizon: how many actions should run
before the next observation and policy query? The horizon sweeps showed that
this choice changes both success and policy-query cost. Several failures
remained under every tested horizon.

That made the action queue a controller decision rather than a fixed setting of
the policy. It also offered a practical baseline for the later branch tests:
the question was no longer simply whether to query more often, but what a new
query could actually fix.

See [`run_horizons.py`](../experiments/run_horizons.py) and the horizon result
summary in the [README](../README.md).

## Ask whether the policy can repair itself

Next, we froze the same runtime state and compared continuing the current queue
with replacing it by fresh policy samples. The local tests focused on
post-grasp, wrong-destination behavior after a position shift.

A fresh chunk was not automatically a correction. In the tested
wrong-destination states, one-shot fresh samples did not make positive progress
toward the new target, even though matched success states produced samples in
the correct direction. This pointed to a grounding or target-selection problem
in the local policy samples.

This was a one-shot local test; repeated closed-loop Sample-K remains open.

See [`run_queue_branches.py`](../experiments/run_queue_branches.py).

## Separate repairability from deployability

The next question was whether these failures were already physically
unrecoverable. To test that, we inserted a short pre-grasp servo motion using
the simulator's object position, then returned control to PI0.5.

The primitive rescued some paired failures. That was useful for diagnosis: a
targeting correction can matter even when changing the horizon or drawing a new
chunk is not enough. Because it uses privileged simulator state, it serves as
an upper bound on what a future visible correction mechanism might recover.

See [`run_gt_pregrasp.py`](../experiments/run_gt_pregrasp.py).

## The current question

These tests left a gap between two unsatisfying choices: resample from a policy
that may not represent the needed correction or inject a strong privileged
primitive.

The current direction is local reward-guided steering. The idea is to bias a
policy-adjacent action proposal toward a task reward while measuring how far
that proposal moves from the local action cloud. The mathematical note derives
this proposal through reward tilting and the covariance-aware direction
`Sigma g`.

VLS is the next implementation target. This release contains the horizon,
queue-branch and GT-primitive studies.

For the derivation and its assumptions, see
[Mathematical Notes](MATHEMATICAL_NOTES.md).
