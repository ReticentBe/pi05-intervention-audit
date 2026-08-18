# From Intervention Audit to Local Reward-Guided Steering

> **Scope.** Sections 1–2 describe the controlled intervention audit released
> here. Sections 3–5 develop a proposed reward-guided extension.

## 1. Decision map: what the audit compares

The common unit of comparison is a **runtime controller**, rather than the
frozen PI0.5 policy alone. A controller decides when to execute queued
actions, when to ask the policy for a new chunk and whether to insert an
intervention.

For a simulator branch, the complete reproducible runtime state is

$$
x_t = (s_t, Q_t, c_t),
$$

where $s_t$ is the physical simulator state, $Q_t$ is the unexecuted action
queue and $c_t$ is the controlled sampling state, including the next policy
call index and its deterministic noise stream. Saving $s_t$ alone is not
enough to compare `continue` with `refresh`: the former needs the same queue,
while the latter needs a reproducible new policy sample.

At deployment time, a controller does not observe the complete simulator
state. Its available information is instead

$$
z_t = (o_t, Q_t, c_t, \ell),
\qquad
o_t = \Omega(s_t),
$$

where $o_t$ contains images and proprioception and $\ell$ is the language
instruction. PI0.5 generates an action chunk of length $L$ according to

$$
A_t \sim p_\pi(A \mid o_t, \ell),
\qquad
A_t \in \mathbb{R}^{L \times d_a}.
$$

Let $\kappa$ denote a controller built around this frozen policy, and let
$S \in \{0,1\}$ be final task success. Its continuation value from a complete
runtime state is

$$
V_\kappa(x)
=
\mathbb{E}_{\omega}
\left[
S\bigl(\operatorname{Rollout}(\kappa; x, \omega)\bigr)
\right],
$$

where $\omega$ contains policy sampling and any remaining environment
randomness. A single seeded rollout is one Monte-Carlo observation of this
quantity, not the quantity itself. Given a baseline controller $\kappa_0$ and
an intervention controller $\kappa_i$, the effect of interest is

$$
\Delta V_i(x)
=
V_{\kappa_i}(x)-V_{\kappa_0}(x).
$$

This notation gives the intervention families a shared outcome while preserving
their different mechanisms.

| Family | What the controller changes | Capability being audited |
| --- | --- | --- |
| Fixed horizon | Number of actions executed before the next policy query | Can temporal replanning change an outcome? |
| Queue branch / Sample-K | Keep the queue or replace it with fresh policy samples | Does the local policy support contain a better continuation? |
| GT pre-grasp primitive | Insert a Cartesian servo prefix using simulator object position | Is there a physically feasible targeting correction? |
| Reward-guided steering (proposed) | Bias policy sampling toward a local reward direction | Can guidance fill the gap between resampling and a hard primitive? |

The first family is an episode-level controller: it changes the execution
horizon throughout a rollout. The next two are branch interventions from a
frozen runtime state.

## 2. Capability audit before selection

An online rule for choosing among these families is the longer-term goal. This
release first asks a prerequisite question: under controlled branches and
matched execution budgets, is there evidence that a family can make a distinct
repair at all?

The current experiments therefore separate three questions:

- Does changing the query-and-execution horizon alter an outcome?
- Does a fresh policy draw or an oracle choice among fresh draws, offer a
  better continuation at the branch point?
- If policy-supported alternatives are insufficient, can a privileged
  corrective motion still restore a successful continuation?

This is deliberately weaker than a general selector. A future selector would
need to estimate the downstream gain, cost, and risk of each available action:

$$
i_t^*
=
\arg\max_{i \in \mathcal{U}_t}
\left[
\mathbb{E}\left(G_t \mid \mathcal{I}_t, i\right)-C_i
\right],
$$

where $\mathcal{I}_t$ is information available at decision time, $G_t$ is a
downstream task objective and $C_i$ represents the cost or risk of
intervention $i$. Estimating this objective and calibrating its thresholds are
future work. The GT primitive uses privileged simulator information and serves
as an upper bound.

The audit results matter because they narrow the remaining problem. If timing
alone is insufficient, local resampling does not supply a repair candidate in
a given failure mode and a privileged correction can nevertheless help, then
it becomes meaningful to ask whether reward-guided steering can provide a
policy-aware middle ground.

## 3. A local policy cloud

Consider one decision point and flatten the free coordinates of an executable
action prefix into $a \in \mathbb{R}^d$. Repeated controlled policy samples
give

$$
a^{(1)},\ldots,a^{(K)} \sim p_\pi(a \mid z).
$$

Their empirical mean and covariance are

$$
\widehat{\mu}
=
\frac{1}{K}\sum_{k=1}^{K} a^{(k)},
$$

$$
\widehat{\Sigma}_{\mathrm{emp}}
=
\frac{1}{K-1}
\sum_{k=1}^{K}
\left(a^{(k)}-\widehat{\mu}\right)
\left(a^{(k)}-\widehat{\mu}\right)^\top.
$$

We describe local action geometry by its empirical mean and covariance. This
is a second-order, mode-local approximation used only at the current decision
point. In practice, $K$ can be smaller than $d$, so a future implementation
would need a fixed regularized covariance estimator, such as a shrinkage
estimator, whenever an inverse is required.

The approximation is meaningful only within a coherent local mode. If samples
exhibit clearly separate modes, their global mean may lie between modes and
should not be used as an action proposal. A mode-aware version would estimate
moments within the mode of the selected base sample; an ambiguous cloud should
cause the method to abstain rather than average incompatible behaviors.

## 4. Local reward-guided steering

Let $R(a;z)$ be a scalar reward that can be evaluated for a candidate action
prefix at the current decision point. Treat the frozen policy as a prior and
define the reward-tilted distribution

$$
q_\lambda(a \mid z)
=
\frac{
p_\pi(a \mid z)\exp\!\left(\lambda R(a;z)\right)
}{
Z_\lambda(z)
},
$$

with normalizer

$$
Z_\lambda(z)
=
\int p_\pi(a \mid z)
\exp\!\left(\lambda R(a;z)\right)\,da.
$$

Equivalently, $q_\lambda$ solves the KL-regularized objective

$$
q_\lambda
=
\arg\max_q
\left[
\lambda\,\mathbb{E}_q[R]
-D_{\mathrm{KL}}\left(q\Vert p_\pi\right)
\right].
$$

Without the KL term, maximizing expected reward can collapse all probability
onto a reward-model optimum that is far outside the frozen policy's behavior.
The KL term makes the proposal explicitly policy-preserving.

The tilted mean obeys the first-order identity:

$$
\frac{d}{d\lambda}
\mathbb{E}_{q_\lambda}[a]
=
\operatorname{Cov}_{q_\lambda}(a,R).
$$

At $\lambda=0$, $q_0=p_\pi$, so

$$
\left.
\frac{d}{d\lambda}
\mathbb{E}_{q_\lambda}[a]
\right|_{\lambda=0}
=
\operatorname{Cov}_{p_\pi}(a,R).
$$

Thus the initial mean shift points toward action changes that co-vary with
larger reward under the original policy cloud.

When the reward is locally linear near the policy mean,

$$
R(a;z)
\approx
R(\mu;z)+g^\top(a-\mu),
\qquad
g=\nabla_a R(\mu;z),
$$

the covariance identity becomes

$$
\operatorname{Cov}_{p_\pi}(a,R)
\approx
\Sigma g.
$$

The bare gradient $g$ says how reward would increase if actions could move
freely. The preconditioned direction $\Sigma g$ instead favors correlated
action changes that the policy already varies along.

For a simple trajectory reward, write the translation part of a prefix as
$a=(u_1,\ldots,u_H)$ and use the local proxy

$$
x_\ell
=
x_0+\sum_{\tau=1}^{\ell} B u_\tau,
$$

where $B$ maps an action delta to Cartesian motion. If
$R(a)=R_{\mathrm{traj}}(x_1,\ldots,x_H)$, then the chain rule gives

$$
\frac{\partial R}{\partial u_t}
=
B^\top
\sum_{\ell=t}^{H}
\frac{\partial R}{\partial x_\ell}.
$$

This is a local proxy: contacts, slipping, re-grasping, and handoff back to
the backbone can invalidate it. A practical VLS system would need a reward,
trajectory proxy, and sampler corresponding to this calculation.

## 5. Geometry, budget, and validity

Under the local linear model, the proposed mean shift is

$$
m_\lambda
=
\lambda\Sigma g.
$$

Define the local reward-support efficiency

$$
J
=
g^\top\Sigma g.
$$

$J$ measures local reward-support efficiency: how much policy variation lies
in the reward direction. Task success and cross-family choice require
downstream evaluation.

For a proposed displacement $\delta$, define its policy-relative geometric
distance as

$$
D^2(\delta)
=
\delta^\top\Sigma^{-1}\delta.
$$

This is policy-relative rather than Cartesian distance: it measures how
unusual a displacement is relative to the local action cloud. If
$\delta=m_\lambda$ and $\Sigma$ is invertible, then

$$
D^2(m_\lambda)
=
\lambda^2 J.
$$

Therefore a chosen geometric mean-shift budget $b$ gives

$$
\lambda(b)
=
\sqrt{\frac{b}{J}},
\qquad
m_b
=
\sqrt{\frac{b}{J}}\Sigma g,
$$

provided $J>0$. This is the geometric calibration of the proposed mean shift.

For small $\lambda$, the tilted distribution has the KL expansion

$$
D_{\mathrm{KL}}\left(q_\lambda\Vert p_\pi\right)
=
\frac{\lambda^2}{2}\operatorname{Var}_{p_\pi}(R)
+O(\lambda^3).
$$

Under the same local linear reward model,

$$
\operatorname{Var}_{p_\pi}(R)
\approx
g^\top\Sigma g
=
J.
$$

Hence $b$ also provides a small-shift KL calibration:

$$
D_{\mathrm{KL}}\left(q_\lambda\Vert p_\pi\right)
\approx
\frac{b}{2}.
$$

This calibration is exact in the Gaussian-linear special case.

A future VLS implementation could use $J$ and $D^2$ as **local gates**:
small $J$ signals little usable policy variation in the reward direction, while
an excessive $D^2$ signals that the proposed shift is leaving the observed
local cloud. They are VLS-specific diagnostics; choosing a primitive or a
horizon additionally requires observations, cost models, and empirical
calibration.

The proposal is consequently conditional on all of the following:

- a reward and action-to-trajectory approximation that remain meaningful near
  the sampled cloud;
- enough policy samples and regularization for stable local geometry;
- a single usable local mode or a correct mode-conditioned estimate;
- a physically valid intervention stage and a successful handoff back to the
  frozen backbone.

The current audit motivates this mechanism. A VLS evaluation would validate
these conditions, set thresholds, and measure final task success.
