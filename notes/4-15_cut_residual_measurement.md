# How big is the cut residual? Measuring the one piece that has no method

> **Revision 2026-12-11b — three audits, one flipped conclusion.** §§8–10 added.
>
> 1. **The `(c1,c2)` node key is injective.** Audited with the full identity
>    `(c1,c2,a1,b1,a2,b2)`: **0 collisions** out of 51 364 cut nodes at \(N=10^{15}\), and at
>    \(10^{10},10^{12},10^{14}\). The §2–3 counts stand. §8.
> 2. **The exact hybrid identity exists, and it costs \(N^{1/3}\).** A single common tree
>    (§7.1 of the cutoff note) makes the cut family weight-independent, so the high residual
>    *is* band-supported and §§2–3 measure the right object for that route. But its low side
>    then needs the band part of every retained polygon, and the aggregate is measured at
>    \(N^{0.36}\to N^{1/3}\) — confirming §7.4's prediction that this method "exceeds the
>    target". **So Theorem 3.2 is un-retired as the correct polygon-band evaluator, and the
>    two architectures are a dichotomy rather than joinable.** §9.
> 3. **The per-node Weyl proposal of §6 is structurally dead.** Every node's form has
>    discriminant \(K^2-4pq=1\) exactly (`Farey.K_sq_int`), so it is unimodularly equivalent
>    to \(xy\) and any reciprocity on it is the involution the repo already hit globally.
>    Any gain must come from the offsets \((c_1,c_2)\), not from the quadratic form. §10.
>
> Also corrected: §2's "\(\Theta(N^{2/5}/\operatorname{polylog})\)" has the logarithm the
> wrong way up. The band itself is \(\asymp\Delta\log N=N^{2/5}\log N\) and the cut fraction
> *rises*, so the right statement is \(N^{2/5+o(1)}\), with \(\Theta(N^{2/5})\) as the
> empirical hypothesis. Nothing downstream changes.

**Verdict.** The deeper cut cells — verdict bullet 4 of
[4-15_cellwise_cutoff_transfer.md](4-15_cellwise_cutoff_transfer.md), the "high-\(m(F)\)
correction residual / Unknown" row of the ledger — carry
\(\Theta(N^{2/5}/\operatorname{polylog})\) band lattice points. That is a factor
\(N^{2/15+o(1)}\) above the \(N^{4/15}\) budget: **847×** at \(N=10^{17}\), measured.
So the residual cannot be enumerated, and the mediant/thin-slice evaluator of
[3-10_and_4-15_correction_region_cost.md](3-10_and_4-15_correction_region_cost.md) §3.3
compresses it by only ~5× (a polylog factor), leaving it 58× over budget at \(N=10^{15}\).
This is a numerical confirmation of §7.6's "refinement and reordering alone cannot supply
it", and it rules out my own Theorem 3.2 as a route to the high side.

The useful part: the overrun factor and the per-cut-node point count are the *same*
quantity, \(N^{2/15}\). So the global cut-to-dual identity reduces to a sharply posed
**local** problem — evaluate the band sum inside one unrefined Farey node in polylog time
— and the measurement says exactly how much compression is needed. §6.

Nothing here was proved; it is all measurement. No Lean was written and no build was run.

---

## 1. Method and validation

C program [`correction_region_scripts/band.c`](correction_region_scripts/band.c),
`__int128` throughout, mirroring `Sladkey/Recursion.lean` (`floorLinSqrt`, `Node.H`,
`Vfloor`, `u4Raw`, `strip1`, `strip2`, `stepCore`, `child1`, `child2`) and the root loop of
`cuberoot/weighted_sladkey.py::weighted_half_region`. It reproduces the Python
transcription of
[correction_region_scripts/](correction_region_scripts/) digit for digit on every count at
\(N=10^7,10^8,10^9\), and that transcription was validated against brute force (the branch
partition exactly tiles the sublevel set at every root).

Scales: \(H=\lfloor N^{2/5}\rfloor\), \(n_0=N-H\), \(n_1=N+H+1\),
\(\Delta=n_1-n_0\), \(P=\lceil N/H^2\rceil\). The truncated run is built at threshold
\(n_1\) with the frontier \(m(F)=\min(F.p,F.q)\le P\) of `lowProductPath`. Every lattice
point of the band \(n_0<xy\le n_1\) in the root half \(x\le\sqrt{n_1}\) is located by
descending that run, and classified as

- **cone** — \(x\le x_{\min}=\lfloor(2n_1)^{1/3}\rfloor\), outside the root family: the head
  columns of Theorem B, which are an elementary closed form in \(H_A\) plus a term with
  \(|\mathcal S_{\Phi,A}|\le(s+1)h^2(A/\pi h)^{s+1}\). **Not an enumeration cost.**
- **low** — lands in a retained node's branch polygon, boundary strip, or terminal/fallback
  leaf. Evaluated by moments, at \(O(\operatorname{poly}(d))\) per node and never per point.
- **cut** — lands inside a child with \(m>P\). This is the residual with no method.

---

## 2. The cut residual's support

| \(N\) | \(P\) | band (root half) | cone | low | **cut** | cut/\(N^{4/15}\) | cut share of forest |
|---|---|---|---|---|---|---|---|
| \(10^{7}\)  | 26   | 10 801      | 9 184       | 1 607      | **10**        | 0.14  | 0.6 % |
| \(10^{8}\)  | 40   | 30 975      | 25 848      | 5 011      | **116**       | 0.85  | 2.3 % |
| \(10^{9}\)  | 64   | 86 939      | 71 182      | 15 042     | **715**       | 2.85  | 4.5 % |
| \(10^{10}\) | 100  | 241 568     | 195 244     | 42 270     | **4 054**     | 8.73  | 8.8 % |
| \(10^{11}\) | 159  | 665 042     | 531 090     | 114 914    | **19 038**    | 22.2  | 14.2 % |
| \(10^{12}\) | 252  | 1 815 983   | 1 435 461   | 305 250    | **75 272**    | 47.5  | 19.8 % |
| \(10^{13}\) | 399  | 4 927 933   | 3 860 220   | 790 659    | **277 054**   | 94.6  | 26.0 % |
| \(10^{14}\) | 631  | 13 295 622  | 10 337 859  | 2 016 598  | **941 165**   | 173.9 | 31.8 % |
| \(10^{15}\) | 1000 | 35 693 133  | 27 572 958  | 5 061 792  | **3 058 383** | 305.8 | 37.7 % |
| \(10^{16}\) | 1585 | 95 445 375  | 73 319 658  | 12 570 520 | **9 555 197** | 517.1 | 43.2 % |
| \(10^{17}\) | 2512 | 254 265 120 | 194 320 490 | 31 009 511 | **28 935 119**| 847.4 | 48.3 % |

Per-decade growth exponent of the cut count: 1.064, 0.790, 0.753, 0.673, 0.597, 0.566,
0.531, 0.511, 0.495, 0.481 — descending towards the band's own exponent (0.458 … 0.425,
i.e. \(2/5\) plus the logarithm). The cut share of the forest region rises monotonically
from 0.6 % to 48 % and shows no sign of stopping, so asymptotically the residual is a
constant fraction of the non-cone band:
\[
\#\{\text{band}\cap\text{cut cells}\}=\Theta\!\left(N^{2/5}/\operatorname{polylog}N\right),
\qquad
\frac{\#\text{cut}}{N^{4/15}}=N^{2/15+o(1)}.
\]

**Consequence.** Any evaluator that touches each supported point is over budget by
\(N^{2/15+o(1)}\). At \(N=10^{17}\) that is already a factor 847. Enumeration of the cut
residual is dead, and this is the quantitative content of verdict bullet 4.

Two calibrations worth keeping in mind.

- The **low** column is just as large (31 million points at \(N=10^{17}\)) yet costs
  \(\approx N^{4/15}\approx34\,000\) operations, a compression of ~900×. The low side
  achieves that by never looking at the band: in the four-threshold formulation it computes
  cumulative sums \(\mathcal W_P(r)\) with a global polynomial, and the band appears only in
  the differences. The cut cells need a comparable compression from somewhere else.
- The **cone** is the largest column throughout (85 % falling to 76 %) but is free: Theorem B
  gives it in closed form. It is not where the difficulty is, which is worth saying because
  the raw point counts make it look like it is.

## 3. The mediant/thin-slice evaluator does not close it

Theorem 3.2 of the companion note slices the band by a single integer functional and sums
each slice by Faulhaber moments. On the retained branch polygons it is excellent — the
sliver is \(O(1+\Delta\sqrt{D/N})\) lines. On the cut cells, measured over all three chart
directions of each cut node's own Farey data (fixed \(t\), fixed \(s\), fixed mediant
\(r=a_3x+b_3y\)), taking the best:

| \(N\) | cut pts | cut nodes | best slices | slices/\(N^{4/15}\) | pts per slice |
|---|---|---|---|---|---|
| \(10^{10}\) | 4 054     | 623    | 1 897 (\(s\))   | 4.09  | 2.14 |
| \(10^{12}\) | 75 272    | 4 094  | 24 131 (\(s\))  | 15.2  | 3.12 |
| \(10^{14}\) | 941 165   | 20 869 | 208 585 (\(r\)) | 38.5  | 4.51 |
| \(10^{15}\) | 3 058 383 | 45 076 | 580 366 (\(r\)) | 58.0  | 5.27 |

The compression is real but tiny: 2.1 → 5.3, growing like \((\log N)^{2.2}\) on this range.
So the slice count is \(N^{2/5}/\operatorname{polylog}\), still \(N^{2/15+o(1)}\) over
budget. **Slicing is refinement and reordering, and §7.6 said that cannot work; now there
is a number on it.** I proposed Theorem 3.2 two rounds ago as a possible band evaluator —
it is not a route to the high side, and the companion note's §3.0 should be read with this
table.

The structural reason: on a retained polygon the band sliver sits exactly at the mediant
tangency, where the hyperbola is tangent to the mediant lines, so one line picks up many
points. A cut node has \(D>P\), so its arc is long and the hyperbola crosses the chart
directions transversally — a few points per line, no matter which direction.

## 4. The price of the frontier rules

Last round I argued (from the dual index correspondence, and from band thinness) for
restating the frontier on \(D\) rather than \(\min(p,q)\). Here is what that costs, same
band, same \(P\):

| \(N\) | frontier \(\min(p,q)\le P\) | frontier \(D\le P\) | frontier \(\max(p,q)\le P\) |
|---|---|---|---|
| \(10^{10}\) | low 42 270 / cut **4 054**  | low 9 322 / cut **37 002**  | low 13 241 / cut **33 083** |
| \(10^{11}\) | low 114 914 / cut **19 038**| low 23 825 / cut **110 127**| low 32 761 / cut **101 191** |
| \(10^{12}\) | low 305 250 / cut **75 272**| low 57 839 / cut **322 683**| low 77 913 / cut **302 609** |

A \(D\)-frontier makes the index sets match the dual modes, but it enlarges the residual by
**4.3×** (and \(\max(p,q)\) by 4.0×). That is the measured price of index matching, and it
should be weighed against the benefit rather than assumed away. Note that all three are
over budget by the same exponent; the frontier choice changes the constant, not the
obstruction.

## 5. The cut-node count is not the problem

Distinct cut nodes: 623, 4 094, 20 869, 45 076 at \(N=10^{10},10^{12},10^{14},10^{15}\),
with per-decade exponent descending 0.409, 0.354, 0.334 — consistent with
\(N^{4/15}\operatorname{polylog}\), i.e. with the spine charge \(N^{1/6}\sqrt P\). So
**visiting every cut node once is affordable.** The obstruction is entirely about what
happens inside one cut node.

## 6. The reduction: a local problem with a stated compression target

Dividing the two measurements: band points per cut node is
\(3\,058\,383/45\,076=67.8\) at \(N=10^{15}\), and \(N^{2/15}=100\) there. These are the same
quantity. So:

> **The global cut-to-dual identity reduces to a local problem.** Given a single Farey node
> (its rectangle, chart and Farey pair, with \(D>P\)) and the band \(n_0<H_F\le n_1\),
> evaluate \(\sum c_{s,L}(H_F(u,v))\) over the band points of that node in
> \(\operatorname{polylog}N\) time. The band there contains \(\Theta(N^{2/15})\) points, so
> the required compression is \(N^{2/15+o(1)}\) — about 100× at \(N=10^{15}\), 1000× at
> \(N=10^{22}\). Summing such an evaluator over the \(N^{4/15}\operatorname{polylog}\) cut
> nodes of §5 closes the high side.

This is a better-posed target than "prove a global identity with correct multiplicities and
boundary terms", for three reasons: it is local, so no multiplicities or cut-set
compatibility arise (§60's "their cut sets differ between thresholds" does not bite on a
single node); it has a stated numerical compression requirement, so a candidate method can
be judged before being formalised; and it is immune to §7.2, which is a statement about
transforms of a *family* \(\mathcal H\) kept together — a per-node evaluator is applied to
each cell separately and is not a refinement or reordering of the family.

The obvious candidate is the reciprocal/Weyl step applied **per cut node** rather than
globally. Inside one node \(H_F\) is an explicit quadratic in \((u,v)\), so the band sum is a
lattice-point sum near a conic arc in a known chart, which is what a Weyl/Poisson step is
for. [4-15_initial_strip_reciprocal_weyl.md](4-15_initial_strip_reciprocal_weyl.md) and
[4-15_joint_reciprocal_weyl_window_cost.md](4-15_joint_reciprocal_weyl_window_cost.md) both
set up the reciprocal structure globally (at \(Y\asymp N^{2/5}(\log N)^{-2}\)), not per
node. **I have not analysed the per-node cost**, and the honest caveat is that a per-node
Weyl step costs at least the number of dual terms it produces, which for an arc of
\(\Theta(N^{2/15})\) lattice points need not be polylog. This is a suggestion for where to
look next, not a claim that it works.

## 7. What this does not show

- Everything here is measurement, at \(N\le10^{17}\). The exponents are read off descending
  finite-difference slopes and are consistent with \(2/5\), not proved to equal it. The
  claim "\(\Theta(N^{2/5}/\operatorname{polylog})\)" rests on the cut share of the forest
  region rising monotonically through 48 % with no inflection, which is evidence, not a
  theorem.
- It measures the band-supported residual of the correction \(\mathcal C\) itself. In the
  four-threshold formulation each cumulative sum \(\mathcal W_P(r)\) is *not* band-supported,
  and its cut part covers most of each cut node's sublevel set. The band-supported count is
  therefore a **lower bound** on the work for any method that does not take the four
  differences first.
- It says nothing about the kink circularity of §8.5 or §7.3, which survives every frontier
  choice and every evaluator discussed here.
- The per-node reduction in §6 assumes the cut nodes can be enumerated with their chart data
  in \(O(\operatorname{polylog})\) each, which §5 supports numerically but which is the
  spine charge, i.e. conditional on the existing survival/fallback hypotheses.

---

## 8. Audit: is the `(c1,c2)` node key injective?

`slices.c` grouped cut nodes by `(c1,c2)` alone, but a node's identity also includes its
basis \((a_1,b_1,a_2,b_2)\), and the slice directions depend on the basis. If two distinct
nodes shared a `(c1,c2)` pair they would have been merged and the slice counts understated.

Audited in [`correction_region_scripts/keyaudit.c`](correction_region_scripts/keyaudit.c)
by traversing the truncated run and recording the **full** identity
`(c1,c2,a1,b1,a2,b2)` of every cut node, then counting pairs that carry more than one
identity:

| \(N\) | retained branch nodes | cut nodes (full id) | distinct `(c1,c2)` | collisions |
|---|---|---|---|---|
| \(10^{10}\) | 911    | 720    | 720    | **0** |
| \(10^{12}\) | 4 879  | 4 617  | 4 617  | **0** |
| \(10^{14}\) | 23 098 | 23 773 | 23 773 | **0** |
| \(10^{15}\) | 48 495 | 51 364 | 51 364 | **0** |

So the reduced key is injective on every forest tested and the §2–3 figures need no
revision. A plausible reason: \(c_1+c_2\) is strictly increasing down the tree (the left
child has \(c_1+c_2\mapsto 2c_1+c_2+v_6\), the right \(\mapsto c_1+2c_2+u_7\)), so the pairs
are stratified by level. **This is verified, not proved**; `keyaudit.c` uses the full key, and
any future measurement should too.

(The counts here differ slightly from §3's "cut nodes" because §3 counts only cut nodes that
contain at least one band point: 45 076 of the 51 364 at \(N=10^{15}\).)

## 9. Audit: the exact hybrid identity, and what it costs

**The gap.** §§2–3 classify points of the band of \(\mathcal C\). The four-threshold
construction computes \(\mathcal W_P(r)=\sum_{xy\le r}P(xy)\), which is not band-supported,
and builds a *separate* tree at each threshold \(r\) — so the cut sets differ between
thresholds (§60 bullet 5) and the differences do not telescope into a band sum. The two
constructions were not joined.

**The identity.** §7.1 of [4-15_cellwise_cutoff_transfer.md](4-15_cellwise_cutoff_transfer.md)
supplies the missing piece: `truncRun_snd_indep` says the cut list depends on \((n,C,P)\)
and the roots but **not on the weight**. So build one tree at the top threshold \(b_+\) and
use it for all four weights. With a common cut family \(\mathcal H\), linearity gives
\[
\sum_{F\in\mathcal H}\Big[P_-\!\cdot\!\mathbf 1_{a_-<H\le m_0}+P_+\!\cdot\!\mathbf 1_{m_0<H\le b_+}\Big](H_F)
=\sum_{F\in\mathcal H}\ \sum_{\substack{(u,v)\in F\\ a_-<H_F\le b_+}} c_{\rm approx}(H_F),
\]
which **is** band-supported. So §§2–3 measure exactly the right object for the common-tree
route, and the architectures are joined by using one tree, not four.

**The price, which is the whole point.** §7.1 flags it: "strips and polygons cross the
transition band, so moment formulas do not apply there". Each retained node's polygon must
now have its band part evaluated — which is exactly Theorem 3.2's mediant strip. Measured
in [`correction_region_scripts/common.c`](correction_region_scripts/common.c), summing the
Theorem 3.2 bound \(\lfloor\sqrt{4Dn_1}\rfloor-\lfloor\sqrt{4Dn_0}\rfloor+4\) over the
retained forest:

| \(N\) | retained | max slices in one node | \(\sum\) bound | \(\sum\)/\(N^{4/15}\) | \(\sum\sqrt{D}\) | \(\max D/(0.62N^{1/3})\) |
|---|---|---|---|---|---|---|
| \(10^{10}\) | 911    | 10 | 7 070     | 15.2 | 1.69e4 | 0.68 |
| \(10^{12}\) | 4 879  | 12 | 42 863    | 27.0 | 1.85e5 | 0.67 |
| \(10^{14}\) | 23 098 | 15 | 237 001   | 43.8 | 1.82e6 | 0.72 |
| \(10^{16}\) | 99 976 | 20 | 1 217 684 | 65.9 | 1.63e7 | 0.73 |

Per-decade exponent of \(\sum\) bound: 0.39, 0.37, 0.36 — descending towards **\(1/3\)**, not
\(4/15=0.267\). The algebra agrees: \(\sum\) bound \(=(\Delta/\sqrt N)\sum\sqrt D+4\cdot\)retained,
and with \(D_k\approx k^2m\) on a spine of length \(\approx n^{1/6}/\sqrt m\),
\[
\sum_{\rm retained}\sqrt{D}\approx\tfrac12 n^{1/3}\sum_{\rm heads}m^{-1/2}
= N^{1/3}\sqrt P\cdot\operatorname{polylog}=N^{13/30+o(1)},
\]
using \(\sum_{\rm heads}m^{-1/2}=\sqrt P\operatorname{polylog}\) from the existing branch
count \(N^{1/6}\sqrt P\). Then \((\Delta/\sqrt N)N^{13/30}=N^{1/3}\). Measured
\(\sum\sqrt D=1.63\times10^7\) at \(N=10^{16}\) against the formula's \(4.3\times10^6\) — a
polylog factor, consistent.

**This is §7.4 of the cutoff note, confirmed numerically.** That section estimated the
one-tree route at \(n^{1/3}\sqrt{P/P_h}\), i.e. \(n^{1/3}\) at \(P=P_h\), and said "it
exceeds the target". It does.

**Conclusion — a dichotomy, not a join.**

| route | low side | high residual |
|---|---|---|
| four independent trees (§7 of the spine note) | \(N^{4/15+o(1)}\) ✓ | not band-supported; cut sets differ between thresholds (§60) |
| one common tree (§7.1) | \(N^{1/3+o(1)}\) ✗ | band-supported; §§2–3 apply, \(N^{2/5+o(1)}\) points |

Neither side is within budget end to end. **Theorem 3.2 is therefore un-retired** — it is
the correct and only evaluator for the one-tree route's polygon band parts, with worst-case
per-node count \(\Theta(N^{1/15})\) (max 20 at \(N=10^{16}\), against the proved bound
\(1.57N^{1/15}+4\approx22\), so the worst node nearly saturates it; \(\max D\) sits at
\(0.7\times\) the survival bound \(0.62N^{1/3}\) throughout). The average per node is 8–12,
but as the review notes, the average does not give a uniform bound and here the worst case
is genuinely \(N^{1/15}\).

What would make the one-tree route viable is a sharper aggregate: the cost is
\((\Delta/\sqrt N)\sum_{\rm retained}\sqrt{D}\), so any improvement must reduce
\(\sum\sqrt D\) below \(N^{11/30}\), i.e. by \(N^{1/15}\). Since \(\sum\sqrt D\) is dominated
by the deep end of each spine where \(D_k\approx k^2m\) is largest, truncating spines earlier
would do it — which is the \(D\)-frontier again, at the 4.3× residual price measured in §4.

## 10. Audit: the per-node Weyl proposal is structurally dead

§6 suggested applying a reciprocal/Weyl step per cut node, since \(H_F\) is an explicit
quadratic there. The review asked for the per-node dual length. The answer is that the
proposal fails before that calculation, for a reason internal to the Farey data.

The node's form is \(H_F(t,s)=Kts-qt^2-ps^2\), a binary quadratic form with
\[
\operatorname{disc}=K^2-4pq=1\qquad\text{exactly, for every node, at every depth,}
\]
which is `Farey.K_sq_int` in `Sladkey/Basic.lean`. Discriminant 1 is a perfect square, so the
form splits into two integral linear factors — which is precisely
`Node.H_eq_weightedX_mul_weightedY`, \(H_F=XY\) — and the class number of discriminant-1
binary forms is 1, so **every node's form is unimodularly equivalent to \(xy\)**. The
unimodular map is the chart itself.

Consequently a reciprocity / theta / Weyl transformation of the per-node form is a
transformation of \(xy\): the dual form is the same form, and the step is an involution. This
is the same phenomenon already recorded for the global attempt — "the bespoke B-process on
the balanced dual turned out to return the primal lens sum; it was essentially an involution,
not a speedup" ([3-10_lens_bespoke_audit.md](3-10_lens_bespoke_audit.md)) — and it is not
repaired by localising, because the invariant that would have to differ between nodes is
constant.

**What survives.** The per-node problem is the form *plus* a rectangle and a band, so the
data that varies between nodes is the offset pair \((c_1,c_2)\) relative to the Farey basis,
not the form. Any per-node gain must come from the arithmetic of \((c_1,c_2)\) — which is
exactly what §7.6 of the cutoff note asks for when it says an evaluation must "use arithmetic
structure of \(\mathcal H\)". So §6's reduction to a local problem stands; the suggested
*method* for it does not, and should not be attempted as stated.

---

## 11. The \(D\)-frontier common tree, audited end to end

The proposal: keep the common tree of §9 but truncate at \(D(F)\le P\) instead of
\(\min(p,q)\le P\). All three claims hold, and the first two are provable with explicit
constants. Measured in
[`correction_region_scripts/dfront.c`](correction_region_scripts/dfront.c), with the top
loop stopped after \(P\) root steps — which this architecture requires, since the full root
family is already \(\Theta(N^{1/3})\) and would dominate any \(N^{1/5}\) claim.

| \(N\) | \(P\) | roots | roots cut at once | retained branch nodes | \(P\log P\) | ratio | \(\max L_F\) | avg \(L_F\) | terminal | fallback | cut nodes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 100  | 100  | 76    | 80    | 461    | 0.17 | **7** | 5.58 | **0** | **0** | 180   |
| \(10^{12}\) | 252  | 252  | 190   | 272   | 1 393  | 0.20 | **6** | 5.45 | **0** | **0** | 524   |
| \(10^{14}\) | 631  | 631  | 474   | 857   | 4 068  | 0.21 | **6** | 5.44 | **0** | **0** | 1 488 |
| \(10^{16}\) | 1585 | 1585 | 1 190 | 2 590 | 11 679 | 0.22 | **6** | 5.45 | **0** | **0** | 4 175 |

**Claim 1, retained-node count — proved.** Node \(\mapsto\) mediant is injective onto
coprime pairs (Stern–Brocot; §2 of the correspondence note, verified there), and the
retained set is exactly \(\{F:D(F)=a_3b_3\le P\}\), so
\[
\#\{\text{retained}\}\le\#\{(a,b)\text{ coprime}:ab\le P\}=\tfrac{6}{\pi^2}P\ln P+O(P)
=O(N^{1/5}\log N).
\]
Measured ratio to \(P\log P\) is 0.17–0.22 and flat, so the bound is tight up to the
constant.

**Claim 2, \(L_F=O(1)\) — proved, with constant 6.** By (2.3) of the drift note
\(\max(A,B)\le2\sqrt{Dn_1}+2\), and \(\lfloor\sqrt{4Dn_0}\rfloor\ge2\sqrt{Dn_0}-1\), so
\[
L_F\le 2\sqrt D(\sqrt{n_1}-\sqrt{n_0})+4
=\frac{2\sqrt D\,\Delta}{\sqrt{n_1}+\sqrt{n_0}}+4
\le\frac{\sqrt{N}}{H}\cdot\frac{2H+1}{\sqrt N}+4=6+O(1/H),
\]
using \(D\le P=\lceil N/H^2\rceil\) and \(\Delta=2H+1\). No survival bound, no \(N^{1/15}\),
no curvature estimate beyond the one already in (2.3). Observed \(\max L_F=6\) for
\(N\ge10^{12}\) and 7 at \(10^{10}\) — the bound is attained. Compare §9's min-frontier,
where \(\max L_F\) grows as \(\Theta(N^{1/15})\) (20 at \(N=10^{16}\)).

**Claim 3, terminal and fallback work — zero at every scale tested.** There is **no**
terminal or fallback leaf at any scale tested, and every leaf of the retained tree is a
frontier cut.

> **Corrected 2026-12-11c.** This paragraph originally called that *structural*, on the
> ground that \(D\) strictly increases down every child edge so "the frontier fires before a
> node can degenerate". **That argument is invalid**: monotonicity of \(D\) shows the frontier
> eventually fires, but says nothing about whether a node with \(D\le P\) returns `.branch`.
> §1 of [4-15_Dfront_cut_cell_slicing.md](4-15_Dfront_cut_cell_slicing.md) redoes the audit
> properly: all eight `stepCore` tests do pass, with every margin \(\ge0.26P\), and the
> derivation goes through the node-size law \(w,h\ge c_0\sqrt n/D^{3/2}\) with
> \(c_0\approx1.687\) — which is measured, not proved. So zero leaves is an empirical
> result plus a conditional derivation, not a theorem. So the retained side's entire cost is
\(O(P\log P)\) branch nodes \(\times\;O(1)\) slices \(\times\;\operatorname{poly}(d)\):
\[
\boxed{T_{\rm retained},\ D\text{-frontier}=O\!\left(N^{1/5}\operatorname{polylog}N\right).}
\]

**And now the problem.** The same run measures where the band's points actually go
([`dband.c`](correction_region_scripts/dband.c)):

| \(N\) | band | cone | low (retained) | cut | cut/\(N^{4/15}\) | cut/\(N^{2/5}\) |
|---|---|---|---|---|---|---|
| \(10^{10}\) | 241 568    | 81.4 % | **1.241 %** | 17.4 % | 90.6  | 4.20 |
| \(10^{12}\) | 1 815 983  | 81.0 % | **0.889 %** | 18.1 % | 207.4 | 5.21 |
| \(10^{14}\) | 13 295 622 | 80.8 % | **0.611 %** | 18.6 % | 456.8 | 6.21 |
| \(10^{16}\) | 95 445 375 | 80.7 % | **0.421 %** | 18.9 % | 976.5 | 7.18 |

The retained side is cheap because it handles **0.42 % of the band and falling**; 1 190 of
1 585 roots are cut before a single branch. The residual is \(\Theta(N^{2/5}\operatorname{polylog})\),
the same exponent as under every other frontier, and 977× over budget at \(N=10^{16}\).

## 12. The invariant that settles the frontier question

Required compression is **\(N^{2/15}\), independent of the frontier.** The residual has
\(\Theta(N^{2/5+o(1)})\) supported points under every rule measured (§2 min, §4 max and \(D\),
§11 \(D\) with the top loop stopped), and the budget is \(N^{4/15}\); the quotient is
\(N^{2/5-4/15}=N^{2/15}\). A frontier only decides how that factor is split between the
number of cells and the compression demanded of each:

| frontier | cut cells | band points per cell | per-cell budget | compression needed per cell |
|---|---|---|---|---|
| \(\min(p,q)\le P\) | \(N^{4/15+o(1)}\) | \(N^{2/15+o(1)}\) | \(\operatorname{polylog}\) | \(N^{2/15}\) |
| \(D\le P\)         | \(N^{1/5+o(1)}\) | \(N^{1/5+o(1)}\)  | \(N^{1/15+o(1)}\) | \(N^{2/15}\) |

(Measured at \(N=10^{16}\): \(18\,043\,412/4\,175=4\,322\) band points per cut node, against
a per-node budget of \(N^{4/15}/N^{1/5}=N^{1/15}=11.7\).) So **no frontier choice can change
the cost**, and the frontier debate — which I have now argued three ways across three
rounds — is settled: it is about alignment and bookkeeping, not complexity.

What the \(D\)-frontier does buy, and it is worth having:

- **Cardinality alignment.** Cut nodes number \(\Theta(P\log P)\), which is the dual mode
  count \(N^{1/5}\operatorname{polylog}\) of (8.13). Under the min-frontier the cut cells
  outnumber the dual modes \(N^{4/15}\) to \(N^{1/5}\), so no term-by-term identity was
  possible even in principle; now one is. Combined with §2 of the correspondence note
  (node \(\leftrightarrow\) coprime mediant \(\leftrightarrow\) dual pair \((j,k)=(b_3,a_3)\),
  \(D=jk\)), the two decompositions are now indexed by the *same* finite set with the *same*
  cardinality and the *same* cutoff.
- **Nothing hidden on the retained side**: \(O(1)\) slices per node with an explicit
  constant, no terminal work, no fallback work, no survival hypothesis, no \(N^{1/15}\).
  Every unproved thing is now in one place.
- **A single well-posed target.** Evaluate, for each of \(\Theta(P\log P)\) cut nodes,
  \[
  \sum_{(x,y)\in\mathcal P_F,\ n_0<xy\le n_1}c_{s,L}(xy),
  \qquad
  \mathcal P_F=\{c_1<a_1x+b_1y\le c_1+w,\ c_2<a_2x+b_2y\le c_2+h\},
  \]
  in \(N^{1/15+o(1)}\) time. By §10 the quadratic form is the same \(xy\) in every cell, so
  the leverage must come from \(\mathcal P_F\) — the Farey basis and the offsets
  \((c_1,c_2)\) — exactly as §7.6 of the cutoff note demands.

## 13. Two qualifications I accept from the review

- **§9's table sums Theorem 3.2 upper bounds.** It is the cost of the common-tree *plus
  mediant-slicing* evaluator, not a lower bound against every possible common-tree
  algorithm. The \(N^{1/3}\) figure should be read as "this evaluator costs \(N^{1/3}\)",
  which is also how §7.4 of the cutoff note phrases its own version.
- **§10 kills the form-based proposal, not every per-node transform.** The discriminant
  argument shows there is no new *quadratic-form* structure; the incomplete translated
  parallelogram and its offsets still vary between nodes, and that is where a nontrivial
  method would have to find leverage. §10's closing paragraph says this, and §12's target
  states it as the object.
