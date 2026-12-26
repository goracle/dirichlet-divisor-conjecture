# Three-direction evaluation of the \(D\)-frontier cut cells

**Verdict.** The experiment fails, and the reason is a conflict rather than a missing idea.

\[
\boxed{S_D(N)=N^{2/5+o(1)}\ne N^{4/15+o(1)}.}
\]
Three-direction slicing compresses the \(D\)-frontier cut residual by a factor of
**3.85, constant in \(N\)** — not by a power. Measured: \(S_D=4\,636\,916\) against a budget of
\(18\,478\) at \(N=10^{16}\), i.e. 251× over and growing as \(N^{2/5-4/15}=N^{2/15}\). The
worst cell needs 15 990 lines against \(N^{1/15}=11.7\).

The cause is exact: the compression a line-slicing evaluator can achieve **is** the band's
thickness \(\Delta\sqrt{D/n}\), and the \(D\)-frontier's defining property \(D\le4P\) forces
that thickness to be \(O(1)\). The property that makes the retained polygons cost \(O(1)\)
slices each (§11 of [the measurement note](4-15_cut_residual_measurement.md)) is the same
property that makes slicing useless on the cut cells. §3 derives
\(S_D=\Theta(P^2\log P)=\Theta(N^{2/5}\log N)\) and shows slicing would need \(D\approx
N^{7/15}\), a factor \(N^{4/15}\) beyond the frontier.

Recursing to completion inside each cut cell instead costs
\(\Theta(N^{1/3+o(1)})\) — measured \(947\,536\) at \(N=10^{16}\), \(4.40\times N^{1/3}\) — i.e.
the architecture with its best available local evaluator reproduces **exactly the classical
exponent** and no better. §4.

The resulting obstruction is specific and, I think, decisive against this route: the per-cell
demand is an evaluator running in \((\text{arc length})^{1/3}\), whereas the global target
\(N^{4/15}\) is \((\text{arc length})^{8/15}\) at the global scale. Since \(1/3<8/15\), **the
\(D\)-frontier reduction demands a strictly better relative exponent than the theorem it is
meant to prove.** §5.

Nothing here was proved in Lean and no build was run. Code:
[`correction_region_scripts/partA.c`](correction_region_scripts/partA.c),
[`partB.c`](correction_region_scripts/partB.c); the model is the validated transcription
of `Sladkey/Recursion.lean` used throughout this series.

---

## 1. Part A — the branch audit, and a correction

**The previous claim was wrong as an argument.** §11 of the measurement note said the absence
of terminal and fallback leaves is structural "because \(D\) strictly increases down the tree,
so the frontier fires before a node can degenerate". Monotonicity of \(D\) shows the frontier
eventually fires; it says nothing about whether a given node with \(D\le P\) returns `.branch`.
The implication does not hold as stated and the note should not have called it structural.

**What is true.** Over every retained node at \(N=10^{10},10^{12},10^{14},10^{16}\) (80, 272,
857, 2590 nodes), all eight tests of `stepCore` pass with large margin, and the margins scale:

| \(N\) | \(P\) | \(\min w\) | \(\min h\) | \(\min u_4\) | \(\min(w-u_4)\) | \(\min v_4\) | \(\min v_5\) | \(\min(h-v_6)\) | \(\min(w-u_7)\) |
|---|---|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 100  | 179   | 178   | 32  | 73  | 34  | 33  | 36  | 39  |
| \(10^{12}\) | 252  | 430   | 436   | 70  | 157 | 73  | 72  | 76  | 84  |
| \(10^{14}\) | 631  | 1 075 | 1 071 | 178 | 345 | 167 | 166 | 183 | 178 |
| \(10^{16}\) | 1585 | 2 685 | 2 691 | 417 | 860 | 419 | 418 | 425 | 441 |

Every column is \(\ge0.26P\), and \(\min(w,h)/P=1.78,1.71,1.70,1.69\) — flat.

**The scaling law behind it.** Measuring \(wD^{3/2}/\sqrt n\) and \(hD^{3/2}/\sqrt n\) over all
retained nodes gives a lower endpoint of **1.684, 1.686, 1.687, 1.687** — stable to three
figures across four scales:
\[
\boxed{w(F),\,h(F)\ \ge\ c_0\,\frac{\sqrt n}{D(F)^{3/2}},\qquad c_0\approx1.687 .}
\tag{1.1}
\]
At the target scales \(D\le P=\lceil N/H^2\rceil\) with \(H=\lfloor N^{2/5}\rfloor\) gives
\(\sqrt n/P^{3/2}=N^{1/2}/N^{3/10}=N^{1/5}=P\), so (1.1) yields \(w,h\ge c_0P\), matching the
measured 1.69.

**Sufficient inequalities for `.branch`.** Given (1.1) and \(D_L,D_R\le 4D\) (§2), each test
reduces to a size bound on the node or on one of its two children, because the child widths
*are* the branch data:
\[
u_4=w_L,\qquad w-u_7=w_R,\qquad h-v_6=h_L,\qquad v_5=h_R,
\]
and \(v_4\ge v_5\) by `weightedVfloor_step_mono_of_OffInv_BoxAt`, \(w-u_4\ge w-u_7\). Hence
with \(D\le P\):
\[
w,h\ \ge\ c_0P,\qquad
u_4,\;v_4,\;v_5,\;h-v_6,\;w-u_7,\;w-u_4\ \ge\ \frac{c_0\sqrt n}{(4P)^{3/2}}=\frac{c_0}{8}P,
\]
so **all eight tests pass as soon as \((c_0/8)P>C\), i.e. \(P>8C/c_0\approx47.4\)**, i.e.
\(N/H^2>48\). Measured \(\min\) over all eight columns is \(0.26P\) against the predicted
\(c_0/8=0.21P\) — the derivation is tight.

**Status.** This is a derivation *conditional on (1.1)*, which is measured, not proved, and
which I could not find in the repository in this form. So: **zero terminal and fallback leaves
is an empirical result plus a conditional derivation, not a structural theorem.** The
measurement note's §11 wording is corrected accordingly. The missing lemma is (1.1) — "a Farey
node's dimensions are \(\asymp\sqrt n/D^{3/2}\)" — stated for the Farey pair and threshold
rather than for the recursion, so that the derivation above is not circular. Note that the
*upper* endpoints of \(wD^{3/2}/\sqrt n\) grow (25, 64, 156, 400), so (1.1) is a one-sided
bound; only the lower side is needed and only the lower side appears flat.

## 2. \(D\) along a child edge

With mediant \((a_3,b_3)=(a_1+a_2,b_1+b_2)\), the left child is \(((a_1,b_1),(a_3,b_3))\), so
\(p_L=p\), \(q_L=D\), \(K_L=a_1b_3+a_3b_1=2p+K\), and
\[
D_L=p_L+q_L+K_L=3p+D+K=4p+2K+q,\qquad D_R=p+2K+4q,
\]
using \(D=p+q+K\). Both are \(\le4D\), and \(D_L>D\), \(D_R>D\) since
\(D_L-D=3p+K>0\). A cut child of a retained node therefore satisfies
\[
\boxed{P<D(F)\le4P.}
\tag{2.1}
\]
Combined with (1.1), cut cells have \(w,h\in[c_0P/8,\;O(P)]\): **the cut cells are small, of
linear size \(\asymp P=N^{1/5}\)**, which is what makes the exact experiment below cheap.

## 3. Part B — the experiment, and Part C — why it fails

**Method.** Exact integer arithmetic, full node identity (basis and offsets), the \(D\)-frontier
construction of `dfront.c` including the top-loop truncation at \(P\). For each cut cell the
band in local coordinates is
\[
\mathcal V_u=\{v:\ \mathrm{Vfloor}(n_0,u)<v\le \mathrm{Vfloor}(n_1,u)\}\cap[1,h],
\qquad u=1,\dots,w,
\]
which is exactly the recursion's own sublevel test at the two thresholds. Occupied lines are
counted in the three directions of
[4-15_three_direction_thin_slices.md](4-15_three_direction_thin_slices.md): fixed \(t\) (i.e.
fixed \(u\)), fixed \(s\) (fixed \(v\)), and fixed mediant \(r=c_1+c_2+u+v\) (fixed \(u+v\)).
Per cell the best of the three is taken.

| \(N\) | cut cells | band pts | \(\sum L^{(t)}\) | \(\sum L^{(s)}\) | \(\sum L^{(r)}\) | \(S_D\) (best/cell) | \(S_D/N^{4/15}\) | max best/cell | \(N^{1/15}\) | pts/line |
|---|---|---|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 180   | 39 242     | 18 045    | 17 420    | 14 925    | **10 320**    | 22.2  | 270    | 4.6  | 3.80 |
| \(10^{12}\) | 524   | 317 293    | 143 948   | 140 722   | 122 799   | **81 826**    | 51.6  | 1 033  | 6.3  | 3.88 |
| \(10^{14}\) | 1 488 | 2 427 403  | 1 094 865 | 1 083 939 | 968 933   | **626 890**   | 115.8 | 4 148  | 8.6  | 3.87 |
| \(10^{16}\) | 4 175 | 17 863 686 | 8 068 842 | 8 016 383 | 7 295 942 | **4 636 916** | 250.9 | 15 990 | 11.7 | 3.85 |

Per-decade growth of \(S_D\): 0.450, 0.442, 0.435 — descending toward \(2/5\). So
\(S_D=N^{2/5+o(1)}\), the same exponent as the raw band-point count, and the **compression is
the constant 3.85**. The mediant direction is best on aggregate but by only 10 % over fixed
\(t\); choosing the best direction per cell gains a further 36 %. Both are constants. The
worst-cell count exceeds \(N^{1/15}\) by 1 370× at \(N=10^{16}\) and grows as \(N^{2/5}\), so
this is not an averaging artefact.

**Why — the thickness identity.** At a mediant tangent point \(\partial H/\partial v=\sqrt{n/D}\)
(§7.4 of [the cutoff note](4-15_cellwise_cutoff_transfer.md)), so the band
\(n_0<H\le n_1\) is
\[
\tau=\frac{\Delta}{|\partial H/\partial v|}=\Delta\sqrt{\frac Dn}
\quad\text{lattice rows thick},\qquad \Delta=2H+1 .
\tag{3.1}
\]
With (2.1), \(\tau\le 2H\sqrt{4P/N}=4\) — the band is \(O(1)\) thick, and measured
pts/line \(=3.85\) is exactly \(\tau\). A line-slicing evaluator replaces points by lines, so
its compression factor **is** \(\tau\):
\[
\boxed{\text{compression of any single-direction line evaluator}=\tau=\Delta\sqrt{D/n}=O(1)\ \text{under }D\le4P.}
\]
**This is the conflict.** The retained polygons cost \(O(1)\) slices each precisely because
\(D\le P\) makes \(L_F\le6\) (§11 of the measurement note); the cut cells gain nothing from
slicing for precisely the same reason. The two requirements pull on \(D\) in opposite
directions. To get the needed compression \(N^{2/15}\) out of slicing one would need
\[
\Delta\sqrt{D/N}\ \ge\ N^{2/15}
\iff
D\ \ge\ N^{2/15}\cdot\frac{N}{\Delta^2}\asymp N^{7/15},
\]
against \(D\le4P\asymp N^{1/5}=N^{3/15}\) — short by \(N^{4/15}\). (Numerically at
\(N=10^{16}\): needed \(D\approx7.2\times10^6\), available \(\le6340\).) A \(D\) that large is
no truncation at all.

**The aggregate, derived.** Combining (1.1), (2.1) and (3.1): each cut cell has
\(w\asymp\sqrt n/D^{3/2}\asymp P\) columns, the band crosses the cell (its arc spans the
cell's width, since the mediant tangency is interior — §2 of
[the correspondence note](4-15_cut_to_dual_index_correspondence.md)), so
\(L^{(t)}_F\asymp w\asymp P\); and there are \(\Theta(P\log P)\) cut cells. Hence
\[
\boxed{S_D\asymp P\cdot P\log P=P^2\log P=\Theta\!\left(N^{2/5}\log N\right),}
\]
and band points \(\asymp\tau S_D\). Measured \(S_D/(P^2\log P)\): 0.224, 0.234, 0.244, 0.249 —
flat, confirming the law and its constant.

## 4. What local recursion costs instead

The cut cells are ordinary Farey nodes; nothing stops the recursion except the frontier. Run
it to completion inside each cut cell (branch nodes plus terminal/fallback column work):

| \(N\) | branch | terminal cols | total | \(/N^{1/3}\) | avg per cell | \(P^{2/3}\) | \(P^{1/3}\) (= budget/cell) |
|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 790     | 5 073   | 5 863   | 2.72 | 32.6  | 21.5  | 4.6  |
| \(10^{12}\) | 4 822   | 27 892  | 32 714  | 3.27 | 62.4  | 39.9  | 6.3  |
| \(10^{14}\) | 27 632  | 150 052 | 177 684 | 3.83 | 119.4 | 73.6  | 8.6  |
| \(10^{16}\) | 149 450 | 798 086 | 947 536 | 4.40 | 227.0 | 135.9 | 11.7 |

Two readings:

- **Total \(=\Theta(N^{1/3+o(1)})\).** The \(D\)-frontier architecture with its best available
  local evaluator reproduces exactly the classical cube-root exponent. It is 5× better than
  slicing at \(N=10^{16}\) (947 536 vs 4 636 916) and still \(N^{1/15}\) over budget.
- **Per cell \(\approx1.6\,P^{2/3}\)** (ratios 1.52, 1.56, 1.62, 1.67) — the cube-root law on an
  arc of length \(P\), as expected, against a per-cell budget of \(P^{1/3}\).

## 5. The obstruction, stated specifically

Everything above collapses to one inequality between exponents. Write \(\ell\) for the arc
length a sum runs over.

- **Globally**, the target is \(N^{4/15}\) on \(\ell=\sqrt N\), i.e. exponent
  \(\tfrac{4/15}{1/2}=\tfrac8{15}\approx0.533\).
- **Per cut cell**, the budget is \(N^{4/15}/\Theta(P\log P)=N^{1/15}/\log N\) on \(\ell=P\),
  i.e. exponent \(\tfrac{1/15}{1/5}=\tfrac13\approx0.333\).

\[
\boxed{\tfrac13<\tfrac8{15}.}
\]
The \(D\)-frontier reduction therefore replaces a problem that needs relative exponent
\(8/15\) by \(\Theta(P\log P)\) problems each needing relative exponent \(1/3\) — a **strictly
harder** demand. The known local method achieves \(2/3\) (§4), the slicing method achieves
\(1\) up to the constant \(\tau\) (§3), and the target is \(1/3\).

The sharp form: the per-cell task is a weighted lattice-point sum along a conic arc of length
\(P\) in a known integral chart — the same class of object as the global task, scaled. If it is
a faithful scaled instance, then a local evaluator at \(\ell^{1/3}\) applied at the global
scale would give \(N^{1/6}\), far beyond \(4/15\). So one of the following must hold, and the
route needs whichever it is to be identified before more effort goes into it:

1. the per-cell problem is strictly easier than its global analogue — which requires an
   argument from the data that distinguishes them, namely the \(O(1)\) band thickness and the
   offsets \((c_1,c_2)\), not from the quadratic form (which is the same \(xy\) in every cell,
   §10 of the measurement note); or
2. the \(D\)-frontier reduction demands more than it delivers and should be abandoned as a
   route to \(4/15\), retaining only its bookkeeping value (cardinality alignment with the dual
   index, \(O(1)\) retained-polygon slices, no terminal work).

I could not find a candidate for (1). The one place the cells genuinely differ from the global
problem is that \(\tau=O(1)\): each cell's band is a *thin* arc, so its band sum is a sum over
\(\approx\tau\) lattice points per column rather than a full sublevel region. That is a
one-dimensional sum of length \(P\) along a conic, and the question "can
\(\sum_{u\le P}f(\lfloor g(u)\rfloor)\) with \(g\) a conic branch be evaluated in \(P^{1/3}\)"
is, as far as I know, open and would itself be a cube-root-barrier result.

## 6. What this does not show

- The slicing figures are counts of occupied lines, i.e. the cost of the *three-direction
  Faulhaber evaluator*. They are not a lower bound against every per-cell method; §5 states
  what a different method would have to achieve.
- \(S_D=N^{2/5+o(1)}\) and local recursion \(=N^{1/3+o(1)}\) are read off descending
  finite-difference slopes at \(N\le10^{16}\), consistent with the derived laws
  \(P^2\log P\) and \(N^{1/3}\) (whose measured constants are flat to three figures and to
  within 1.6 respectively), not proved.
- (1.1) is measured, not proved, and §1's derivation of `.branch` depends on it.
- Nothing here touches the kink circularity of §8.5 of the polynomial-weight note, which
  survives every frontier and every evaluator discussed.
- Polynomial-moment bit costs were not needed: the experiment failed on line counts alone, so
  the \(\operatorname{poly}(d)\) factor and the \(O((\log N)^3)\) cancellation requirement of
  §3.0 of the measurement note never became the binding constraint.
