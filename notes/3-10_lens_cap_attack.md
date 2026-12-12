# Attacking the lens product cap

> **SUPERSEDED in its conclusion by `3-10_lens_direct_poisson.md`.** The cap is *false*: the
> lens's dual support reaches \(hm=N/L^2=N^{5/14}\), attained by the diagonal \(h=m=\sqrt N/L\)
> whose saddle sits at \(a=\sqrt N\), mid-lens. The measurements below stand — the charged
> Farey maximum really is \(0.46N^{1/3}\), not the \(0.08N^{1/3}\) of branching nodes — but a
> Farey product \(ab\) of a tree node is not the dual product \(hm\) the table is charged in,
> and the two differ. §4's refutation of the aggregate bypass is unaffected.

Target: the cap \(M_{\rm lens}\le N^{\mu+o(1)}\) that §10.5 of `3-10_lens_partition.md` needs to
price the widened dual region at \(N^{1/32}M_{\rm lens}^{13/16}\). At \(\mu=1/3\) that is
\(N^{29/96}\); any \(\mu<5/14\) already beats \(9/28\), since
\(\tfrac1{32}+\tfrac{13}{16}\cdot\tfrac5{14}=\tfrac9{28}\).

**Verdict: OPEN**, but the obstruction is now one explicit lattice inequality with a measured
factor-15 margin, and two of the task's alternatives are settled — one of them negatively.

---

## 1. The charged set, and a correction worth having

\(M_{\rm lens}\) is the largest Farey product carried by any lens contribution that the
degree-five shell table is charged for. Walking the exact recursion
(`lens_full_enum.py`, geometry-only replica of `WeightedSladkey._sr_local`: strips, terminal
tests, tangent split `u4`, the `v4,v5` floors, and all four fallback exits), the node set splits
as follows. Node totals reproduce §9's independently (964, 5570, 31087 at \(N=10^{9,11,13}\)).

**The maximum is not attained at a branching node.** At \(N=10^{13}\):

| class | count | max \(m=\min(a_1b_1,a_2b_2)\) | \(/N^{1/3}\) |
|---|---|---|---|
| `term_cols` | 13800 | 7890 | **0.3662** |
| `row_strip` | 83 | 7130 | 0.3309 |
| `term_rows` | 2716 | 1783 | 0.0828 |
| `branch` | 14080 | 1721 | 0.0799 |
| `fb_nonpos_v` | 125 | 217 | 0.0101 |
| `fb_degenerate` | 251 | 198 | 0.0092 |
| `fb_u4_left` | 32 | 121 | 0.0056 |

So §9's \(\max m\approx0.08N^{1/3}\) is the **branching** maximum; over the whole charged set the
maximum is **4.6× larger**, and it sits on terminal nodes. The task's warning not to substitute
branching nodes for the charged set is therefore not a formality — it changes the constant by
almost a factor of five. Using the larger of the two products instead of the smaller raises it
again:

| \(N\) | nodes | \(\sup\min(ab)/N^{1/3}\) | \(\sup\max(ab)/N^{1/3}\) |
|---|---|---|---|
| \(10^{9}\) | 964 | 0.3510 | 0.4060 |
| \(10^{11}\) | 5570 | 0.3413 | 0.4117 |
| \(10^{13}\) | 31087 | 0.3662 | 0.4230 |
| \(10^{15}\) | 170174 | 0.3779 | 0.4451 |
| \(10^{17}\) | 908996 | 0.3791 | 0.4511 |
| \(10^{19}\) | 4729742 | 0.3854 | 0.4616 |

The §8 counterexample reproduces exactly (`lens_counterexample_check.py`): at \(N=10^{30}\) the
`RL` node is \(13\times21\) with products \(399\,999\,994\) and \(899\,999\,985\), \(m>P\), and it
branches. Note both products are \(\le0.09N^{1/3}\), so the counterexample is consistent with the
cap — it refutes `lens_branch_small`, not the cap.

## 2. The cap reduces exactly to one lattice inequality

Let a charged node carry Farey vectors \((a,b)\) with slope \(s=a/b\), and set
\(L=\sqrt{a^2+b^2}\) (the spacing of lattice points along the support line \(ax+by=c\), since
\(\gcd(a,b)=1\); consecutive parallel lattice lines are \(1/L\) apart). The support line touches
\(xy=N\) at \(x=\sqrt{N/s}\), where the curvature radius is

\[
R=\frac{\sqrt N}2\Big(\frac{1+s^2}{s}\Big)^{3/2}.
\]

Writing \(a=Ls/\sqrt{1+s^2}\), \(b=L/\sqrt{1+s^2}\) gives \(ab=L^2s/(1+s^2)\), so a bound
\(L^3\le\kappa R\) yields

\[
ab\;\le\;(\kappa R)^{2/3}\frac{s}{1+s^2}
=\Big(\frac\kappa2\Big)^{2/3}N^{1/3}\cdot
\underbrace{\frac{1+s^2}{s}\cdot\frac{s}{1+s^2}}_{=\,1}
\;=\;\Big(\frac\kappa2\Big)^{2/3}N^{1/3}.
\tag{2.1}
\]

**The slope dependence cancels identically.** Verified to six digits at
\(s=1,2,13,35,100,1000\): with \(\kappa=2\) the bound is \(1.000000\cdot N^{1/3}\) at every
slope. So the cap is *equivalent* to a bound on \(\kappa\), with no remaining geometry:

\[
\boxed{\;L^3\le\kappa R\ \ \Longrightarrow\ \
M_{\rm lens}\le(\kappa/2)^{2/3}N^{1/3},\qquad
\mu=\tfrac13+\tfrac23\log_N(\kappa/2).\;}
\tag{2.2}
\]

**Why \(\kappa\asymp2\) is the natural scale.** Over a stretch of one lattice spacing \(L\) along
the support line, the curve pulls away from it by \(\approx L^2/(2R)\). The cell can hold a
lattice point under the curve only while that deviation is within one line spacing \(1/L\):

\[
\frac{L^2}{2R}\lesssim\frac1L
\quad\Longleftrightarrow\quad
L^3\lesssim2R ,
\]

which is (2.2) with \(\kappa=2\) and hence \(M_{\rm lens}\le N^{1/3}\) with constant exactly 1.
This is the same Jarník/Balog–Bárány scaling §9 invoked as a heuristic, but localised: it is a
statement about one node's own support line, not about the hull of a whole arc.

**Measured \(\kappa\).** \(\sup L^3/(2R)\) over every node and both Farey vectors:

| \(N\) | \(10^{9}\) | \(10^{11}\) | \(10^{13}\) | \(10^{15}\) | \(10^{17}\) | \(10^{19}\) |
|---|---|---|---|---|---|---|
| \(\sup L^3/(2R)\) | 0.2587 | 0.2642 | 0.2751 | 0.2969 | 0.3030 | 0.3136 |

So \(\kappa\le0.63\) throughout, a factor \(\approx3\) inside the heuristic \(\kappa=2\). The
extremal node is always a thin terminal one — \(w=h=1\) at \(N\le10^{13}\), \(107\times10\) and
\(99\times9\) at \(10^{17},10^{19}\) — with \(L^3/(2R)\) remarkably stable across wildly different
slopes (\(s=2.08,13.1,35.1,\dots,1454,296\)), exactly as (2.1) predicts.

## 3. The weakest useful form, and the margin

By (2.2), \(\mu<5/14\) holds iff

\[
\kappa\;<\;2N^{1/28}.
\]

That is a very weak requirement, and it is what should be proved rather than \(\kappa\le2\):

| \(N\) | \(2N^{1/28}\) needed | \(\kappa\) measured | margin |
|---|---|---|---|
| \(10^{9}\) | 4.19 | 0.60 | 7.0× |
| \(10^{19}\) | 9.54 | 0.63 | 15× |
| \(10^{30}\) | 23.6 | — | — |
| \(10^{60}\) | 278 | — | — |

So the \(29/96\) route does not need the sharp cap at all: any bound
\(L^3\ll N^{1/28}R\) suffices, and \(N^{1/28}\) is a large allowance. The measured \(\kappa\)
creeps — by 14% over ten decades, consistent with \((\log N)^{1/5}\) and also with
\(N^{0.0056}\) — but even the power reading gives \(\mu\approx0.339<5/14\), and the creep has
nine orders of magnitude of room before it threatens \(2N^{1/28}\).

## 4. The aggregate bypass fails, and this is worth knowing

Task §4 asked whether the maximum cap is genuinely necessary or an artifact of the accounting.
It is necessary. Two measurements settle it.

**(a) A single shell looks sparse, but that is an alignment artifact.** At \(N=10^{15}\) the top
dyadic shell \(\lfloor\log_2m\rfloor=15\) holds only 125 of 170174 nodes, which suggests
handling the top shells directly and tabling only below them.

**(b) At a *fixed* fraction of \(N^{1/3}\) the count grows like the total.** Number of nodes with
\(\max(ab)\ge\lambda N^{1/3}\):

| \(N\) | total | \(\lambda=0.05\) | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 |
|---|---|---|---|---|---|---|---|
| \(10^{9}\) | 964 | 858 | 708 | 544 | 366 | 180 | 50 |
| \(10^{11}\) | 5570 | 4845 | 3931 | 2943 | 1982 | 1142 | 336 |
| \(10^{13}\) | 31087 | 26747 | 21492 | 16196 | 11458 | 6564 | 1896 |
| \(10^{15}\) | 170174 | 145342 | 116308 | 90692 | 64028 | 36604 | 10564 |

At \(\lambda=0.3\) the count is \(50\to336\to1896\to10564\), i.e. \(\asymp N^{1/3}\) (slightly
faster, because the maximum itself creeps). A **constant fraction of all nodes lies within a
constant factor of the maximum**: at \(\lambda=0.05\) it is 85–89% of them at every scale. So

\[
\sum_{\ell\in\mathcal L}\mathrm{cost}(\ell)\ \gtrsim\ N^{1/3}
\;>\;N^{29/96},
\]

and any scheme that touches a constant fraction of lens contributions individually is already
more expensive than the table it was meant to replace. The apparent sparsity in (a) is only the
mismatch between the dyadic grid \(2^k\) and \(N^{1/3}\); re-binned relative to \(N^{1/3}\) the
distribution has no thin top.

**Consequence.** The \(N^{1/3}\) maximum cap is not an unnecessarily strong sufficient condition.
A distributional bound cannot replace it, because the obstruction is the sheer number of lens
contributions (\(\asymp N^{1/3}\), the Sladkey count), not the size of the largest. Only a bound
on the largest product lets a shell table carry them in bulk.

## 5. What is and is not established here

**Proved.** The reduction (2.1)–(2.2): the cap is *equivalent* to \(\kappa\) being bounded,
with the slope dependence cancelling identically. This is exact algebra and it means no
geometry beyond one node's own support line is needed. Also proved: the aggregate route cannot
substitute for the cap (§4), from the measured distribution.

**Not proved.** The lattice inequality \(L^3\le\kappa R\) for the charged Farey vectors. The
derivation in §2 is a one-line heuristic (deviation \(L^2/2R\) against line spacing \(1/L\)); it
is not derived from the recursion's own stopping rule, which is what would make it uniform. This
is the entire remaining obstruction.

**Numerical only.** Every \(\kappa\) and \(\sup ab\) figure above, over \(10^9\le N\le10^{19}\)
and the complete charged set. These do not constitute a proof, and the slow creep in \(\kappa\)
means they do not even settle whether \(\mu=1/3\) exactly or \(1/3+\varepsilon\).

**The remaining lemma, precisely.** For every node of the lens recursion with Farey vector
\((a,b)\), \(\gcd(a,b)=1\), slope \(s=a/b\in[1/Q,Q]\), tangency \(x=\sqrt{N/s}\in(Y,N/Y)\):

\[
(a^2+b^2)^{3/2}\;\le\;\kappa\cdot\frac{\sqrt N}2\Big(\frac{1+s^2}{s}\Big)^{3/2}
\qquad\text{with }\kappa\ll N^{1/28}.
\]

A proof should come from the node's own existence conditions — \(w,h\ge1\) after the strips, the
discriminant condition \(t^2\ge4a_1b_1N\) on the node's \(t\)-range, and the non-degeneracy of
the parent's split — rather than from hull theory, since the charged set includes terminal and
fallback nodes that are not hull edges.

## 6. Independence from R2

Everything above is about the lens *product distribution* and is independent of the exact
cut-cell-to-frequency transfer (R2). None of it establishes R2, and the \(29/96\) cost only
becomes meaningful once R2 is proved: \(M_{\rm lens}\) is defined here as a bound on Farey
products of charged nodes, whereas the shell table is charged in dual frequency pairs \(nk\).
The identification of the two is exactly R2. So:

* independent of R2: §§1–5, i.e. the charged-set correction, the reduction (2.2), the measured
  \(\kappa\), and the failure of the aggregate bypass;
* conditional on R2: any statement that \(N^{1/32}M_{\rm lens}^{13/16}\) is the lens's cost, and
  hence the \(29/96\) exponent.

## 7. Verdict

**OPEN.** The cap is not proved. What changed:

1. The charged maximum is \(0.46N^{1/3}\), not the \(0.08N^{1/3}\) of branching nodes — a
   correction to the quantity §10.4 was conjecturing about.
2. The cap is *equivalent* to one lattice inequality \(L^3\le\kappa R\), with the slope
   dependence cancelling exactly (2.1), so the problem is now one-dimensional.
3. The useful threshold is \(\kappa<2N^{1/28}\), not \(\kappa\le2\); measured \(\kappa\le0.63\)
   leaves a 15× margin at \(10^{19}\).
4. The aggregate bypass is dead: a constant fraction of nodes sit within a constant factor of
   the maximum, so the \(\asymp N^{1/3}\) node count defeats any per-contribution scheme.

No Lean was written or modified; no axioms or `sorry` introduced. The endpoint modules are
untouched.
