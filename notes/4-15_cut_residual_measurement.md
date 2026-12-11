# How big is the cut residual? Measuring the one piece that has no method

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
