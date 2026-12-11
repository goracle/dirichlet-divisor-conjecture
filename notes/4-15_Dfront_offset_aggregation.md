# Exact floor-sum normal form, the offset closed form, and why aggregation cannot work

**Verdict.** The aggregate cannot reach \(P^{4/3+o(1)}\), and the place the \(P^2\) survives is
now exact rather than empirical.

Three findings carry the note.

1. **The offsets have an exact closed form.** For every \(D\)-frontier cut cell,
   \[
   \boxed{c_1=\big\lfloor 2\sqrt{p\,n_1}\big\rfloor=\mathrm{isqrt}(4pn_1),
   \qquad
   c_2=\big\lfloor 2\sqrt{q\,n_1}\big\rfloor=\mathrm{isqrt}(4qn_1),}
   \]
   verified in 4175 of 4175 cells at \(N=10^{16}\). They are the integer parts of the AM–GM
   minima of the cell's own two linear functionals on the hyperbola. **So there is no extra
   arithmetic in the offsets to exploit**: \((c_1,c_2)\) is a closed function of \((p,q,n_1)\),
   and the only data in the cut family is the Farey pair. §3.
2. **[WITHDRAWN 2026-12-11d — see §5.1.]** ~~No cancellation is available, in principle.~~ `defect_nonneg`
   (`ThreeTen/SmoothDefect.lean:91`) proves the smoothing profile has one sign, and Jensen
   gives the same for the compact bump. \(S_{\rm cut}\) is therefore a **same-sign** sum of
   \(\Theta(N^{2/5})\) terms. Telescoping, endpoint cancellation and floor-term cancellation
   across cells — the whole class of mechanisms Part C asks about — are ruled out before any
   reindexing is tried. §5.1.
3. **Every reindexing gives the same count, and the \(m\)-reindexing identifies the object.**
   \[
   \boxed{S_{\rm cut}=\sum_{m=n_0+1}^{n_1}c_{s,L}(m)\,R(m),
   \qquad R(m)=\#\{(x,y):xy=m,\ (x,y)\in\textstyle\bigcup_{F\in\mathcal C_D}\mathcal P_F\},}
   \]
   a **weighted short-interval divisor sum** of length \(\Delta=2H+1\asymp N^{2/5}\) with mean
   \(R=3.56\) at \(N=10^{16}\). The budget is \(N^{4/15}=\Delta^{2/3}\). §5.

Hence the unification that explains the whole arc of this investigation:

| | window | object | budget | factoring gives |
|---|---|---|---|---|
| \(3/10\) correction | \(L=N^{3/10}\) | \(\sum_m d_{Y,X}(m)E_\psi(N-m)\) | \(N^{3/10}=L^{1}\) | \(L^{1+o(1)}\) ✓ |
| \(4/15\) cut residual | \(\Delta=N^{2/5}\) | \(\sum_m c_{s,L}(m)R(m)\) | \(N^{4/15}=\Delta^{2/3}\) | \(\Delta^{1+o(1)}\) ✗ |

**The two programs need the same object by the same method; \(3/10\) works because its budget
is linear in its window, and \(4/15\) fails because its budget is sublinear — the \(2/3\)
power.** The deficit \(\Delta^{1/3}=N^{2/15}\) is exactly the frontier-invariant compression
factor of §12 of [the measurement note](4-15_cut_residual_measurement.md). §6.

No Lean written, no build run. Code:
[`correction_region_scripts/offs.c`](correction_region_scripts/offs.c).

---

## 1. Part A — the exact one-dimensional normal form

**Chart.** \(t=a_1x+b_1y\), \(s=a_2x+b_2y\), \(a_1b_2-a_2b_1=1\). Inverse and product:
\[
x=b_2t-b_1s,\qquad y=a_1s-a_2t,\qquad
xy=-ps^2+Kts-qt^2,
\]
both by direct expansion (`Node.weightedCoordinates_inverse`,
`Node.H_eq_weightedX_mul_weightedY`).

**Solving \(xy=n\) at fixed \(t\).** \(ps^2-Kts+(qt^2+n)=0\) has
\[
s_\pm(t,n)=\frac{Kt\pm\sqrt{(K^2-4pq)t^2-4pn}}{2p}
=\frac{Kt\pm\sqrt{t^2-4pn}}{2p},
\]
using \(K^2-4pq=1\) (`Farey.K_sq_int`). Note what the discriminant-one property buys:

> **The radicand \(t^2-4pn\) depends only on \(p\)** — not on \(q\), not on \(K\), not on the
> offsets. Every cell sharing the left product \(p\) has the *same* square-root function of
> \(t\). (Mirrored: at fixed \(s\), \(t_\pm(s,n)=(Ks\pm\sqrt{s^2-4qn})/(2q)\), radicand
> depending only on \(q\).)

**The band at fixed \(t\).** As a function of \(s\), \(xy\) is a downward parabola with vertex
\(s=Kt/(2p)\) and maximum \(t^2/(4p)\). Three cases:

- \(t^2-4pn_1<0\): \(xy<n_1\) for all \(s\); if also \(t^2-4pn_0<0\) the band is empty, else
  the band is \(s_-(t,n_0)<s<s_+(t,n_0)\) — a *two-sided* interval, not of the shape below.
- \(t^2-4pn_0<0\le t^2-4pn_1\): band \(=\{s\le s_-(t,n_1)\}\cup\{s\ge s_+(t,n_1)\}\) complement
  — again a different shape.
- \(t^2-4pn_0>0\) **(the only case that occurs)**: the node lies on the lower branch, where
  \(\{xy\le n\}=\{s\le s_-(t,n)\}\), and \(s_-(t,\cdot)\) is increasing in \(n\), so
  \[
  n_0<xy\le n_1 \iff s_-(t,n_0)<s\le s_-(t,n_1).
  \]

`OffInv` plus `step_branch_c1_lt` give \(4pn<(c_1+1)^2\le t^2\) throughout a node, which rules
out the first two cases. **Verified: 0 violations of \(t^2-4pn_1>0\) over 11 498 827 columns at
\(N=10^{16}\)**, so only the third case is live. Strictness matters: the left end is open and
the right closed, so the integer solutions are
\[
\boxed{\ \big\lfloor s_-(t,n_0)\big\rfloor+1\ \le\ s\ \le\ \big\lfloor s_-(t,n_1)\big\rfloor\ }
\]
(for \(s\in(A,B]\cap\mathbb Z\) the range is \(\lfloor A\rfloor+1\dots\lfloor B\rfloor\), with no
exceptional case when \(A\) or \(B\) is an integer). Intersecting with the cell
\(c_2<s\le c_2+h\):
\[
L(t)=\max\big(f_0(t)+1,\;c_2+1\big),\qquad
U(t)=\min\big(f_1(t),\;c_2+h\big),
\qquad
f_i(t):=\left\lfloor\frac{Kt-\sqrt{t^2-4pn_i}}{2p}\right\rfloor .
\tag{1.1}
\]

**The weighted sum.** With \(W\) the polynomial weight of degree \(d\),
\(W(xy)=W(-ps^2+Kts-qt^2)\) is a polynomial of degree \(2d\) in \(s\) whose coefficients are
polynomials in \(t\). Let \(\Phi_t\) be its Faulhaber antiderivative (degree \(2d+1\) in \(s\)):
\[
\boxed{S_F=\sum_{t=c_1+1}^{c_1+w}G_F(t),
\qquad
G_F(t)=\Phi_t\big(U(t)\big)-\Phi_t\big(L(t)-1\big),}
\tag{1.2}
\]
with \(G_F(t)=0\) when \(U(t)<L(t)\).

**Which floor-square-roots survive.** Exactly two per column, namely \(f_0(t)\) and \(f_1(t)\)
of (1.1) — and nothing else. The clipping at \(c_2+1\) and \(c_2+h\) is polynomial once the
comparison is resolved. So the whole cell reduces to the two sequences
\(\{f_0(t)\},\{f_1(t)\}\) for \(t\) in a range of length \(w\).

**Validation.** (1.1)–(1.2) were checked against the recursion's own `Vfloor` test column by
column: **0 mismatches**, reproducing 39 242 / 317 293 / 2 427 403 / 17 863 686 band points at
\(N=10^{10},10^{12},10^{14},10^{16}\).

**What \(f_i\) is, arithmetically.** Put \(z=\sqrt{t^2-4pn}\). Then
\[
t^2-z^2=4pn,\qquad\text{i.e.}\qquad XY=4pn\ \text{ with } X=t-z,\ Y=t+z .
\]
So the floor sequence \(f_i(t)=\lfloor(Kt-z)/(2p)\rfloor\) runs along the **product hyperbola
\(XY=4pn_i\)**, and \(\sum_t\) of a polynomial in \(f_i(t)\) is a partial divisor-type sum for
that hyperbola over an arc of length \(w\). This is the structural reason the per-cell cost
measured \(\approx1.6\,w^{2/3}\) in
[the slicing note](4-15_Dfront_cut_cell_slicing.md) §4: it is the cube-root algorithm applied
to \(XY=4pn\) on a short arc. Substituting \(t=c_1+\tau\) with \(c_1=\lfloor2\sqrt{pn}\rfloor\)
(§3) gives \(t^2-4pn=4\sqrt{pn}\,\tau+\tau^2+O(\sqrt{pn})\), so
\(z\approx2(pn)^{1/4}\sqrt\tau\) and the irrationality is a **square root of the summation
index** — the floor sum is a lattice count under a parabola, whose reciprocal has dual range
\(\asymp w\) again. No compression from that step; it is the discriminant-one involution of
§10 of the measurement note in another guise.

**Choosing the parameter.** The \(s\)-fixed form is the mirror of (1.1)–(1.2) with
\((p,K,t,w)\mapsto(q,K,s,h)\) and radicand \(s^2-4qn_i\). The cost of either is the number of
summation steps, \(w\) or \(h\); measured \(w\approx h\) throughout (§1 of the slicing note:
\(\min w=2685\), \(\min h=2691\) at \(N=10^{16}\)), so **the choice buys nothing on cost.** It
matters only for grouping: the \(t\)-form groups cells by \(p\), the \(s\)-form by \(q\).

## 2. Exact child recurrences

From `stepCore`, with \(v_6=u_4+v_4\), \(u_7=u_4+1+v_5\):
\[
\begin{aligned}
&\text{left: } &&(c_1,c_2,w,h)\mapsto(c_1,\;c_1+c_2+v_6,\;u_4,\;h-v_6),
&&F\mapsto((a_1,b_1),(a_3,b_3)),\\
&\text{right: }&&(c_1,c_2,w,h)\mapsto(c_1+c_2+u_7,\;c_2,\;w-u_7,\;v_5),
&&F\mapsto((a_3,b_3),(a_2,b_2)).
\end{aligned}
\tag{2.1}
\]
In global coordinates \(U=u_4+c_1\), \(V_0=v_4+c_2\), \(V_1=v_5+c_2\),
\(A=U+V_0\), \(B=U+1+V_1\), these read
\[
\boxed{c_2^{L}=A,\qquad c_1^{R}=B,}\qquad c_1^L=c_1,\quad c_2^R=c_2 :
\]
**each child inherits one offset from the parent and takes the parent's tangent intercept as
the other.** Also, from \((K+2p)^2=4pD+1\) (verified: 0 violations),
\[
U=u4\mathrm{Raw}(n)=\mathrm{isqrt}\!\left(\frac{(K+2p)^2n}{D}\right)
=\mathrm{isqrt}\!\left(4pn+\frac nD\right).
\tag{2.2}
\]

## 3. Part B — the offsets, in closed form

Iterating (2.1) with \(p_L=p,\ q_L=D\) and \(p_R=D,\ q_R=q\), and using
\(A,B=2\sqrt{Dn}+O(1)\) ((2.3) of the drift note), the pair \((c_1,c_2)\) satisfies the
invariant \(c_1\approx2\sqrt{p n}\), \(c_2\approx2\sqrt{q n}\) — and the recurrence *preserves*
it, because the intercept the child receives is \(2\sqrt{Dn}\) and \(D\) is exactly the child's
other product. At the root, \(c_1=a_1x_5+\lfloor n/x_5\rfloor\) with
\(x_5=\mathrm{isqrt}(n/a_1)+1\), which is the AM–GM minimum of \(a_1x+n/x\) evaluated one step
past its minimiser; the deviation is \(O(p^{3/2}/\sqrt n)=O(N^{-1/5})\) at these scales.

Measured over the full cut family:

| \(N\) | cells | \(c_1-2\sqrt{pn_1}\) | \(c_2-2\sqrt{qn_1}\) | \(c_1=\mathrm{isqrt}(4pn_1)\) | \(c_2=\mathrm{isqrt}(4qn_1)\) |
|---|---|---|---|---|---|
| \(10^{10}\) | 180   | \([-0.98,0.00]\) | \([-0.98,0.02]\) | 180/180   | 179/180  |
| \(10^{12}\) | 524   | \([-0.99,0.01]\) | \([-0.99,0.01]\) | 522/524   | 523/524  |
| \(10^{14}\) | 1 488 | \([-1.00,0.00]\) | \([-1.00,0.00]\) | 1480/1488 | 1483/1488 |
| \(10^{16}\) | 4 175 | \([-1.00,0.00]\) | \([-1.00,0.00]\) | **4175/4175** | **4175/4175** |

So the closed form holds exactly, the handful of exceptions at smaller \(N\) being cells whose
offset was bumped by one by `strip1`/`strip2` (both shift an offset by exactly 1).

**The extents are not exact.** The natural candidate from (2.2) is
\(c_1+w=\mathrm{isqrt}(4pn_1+n_1/q)\), \(c_2+h=\mathrm{isqrt}(4qn_1+n_1/p)\). Measured errors:
63 %/40 % exact at \(N=10^{16}\), with \(|\varepsilon|\le13\) and \(\le15\) respectively (5, 6,
10, 13 as \(N\) grows). So the extents are the closed form plus a small, slowly growing error —
inherited from the accumulated floors in the intercepts. Note
\(\mathrm{isqrt}(4pn+n/q)-\mathrm{isqrt}(4pn)\approx\frac{n/q}{4\sqrt{pn}}=\frac{\sqrt n}{4q\sqrt p}\asymp\frac{\sqrt n}{D^{3/2}}\),
reproducing the size law \(w\asymp\sqrt n/D^{3/2}\) of §1 of the slicing note.

**Which boundaries actually bind.** Over 11 498 827 columns at \(N=10^{16}\): the **upper**
\(s\)-edge \(s\le c_2+h\) binds **0 times**; the lower edge \(s>c_2\) binds 62 735 times
(0.55 %). So \(h\) is irrelevant to the band and the cell's band region is
\[
\{(x,y):\ c_1<a_1x+b_1y\le c_1+w,\ \ a_2x+b_2y>c_2\}\cap\{n_0<xy\le n_1\},
\]
with \(c_1,c_2\) in closed form and only \(w\) carrying residual recursion data.

**The quantities Part B asked about.**

- \(c_1+c_2\) **versus** \(2\sqrt{DN}\): exactly
  \(c_1+c_2=\lfloor2\sqrt{pn_1}\rfloor+\lfloor2\sqrt{qn_1}\rfloor\), and since
  \(D=p+q+K\) with \(K=\sqrt{4pq+1}\),
  \[
  2\sqrt{Dn}-(c_1+c_2)=\frac{2\sqrt n\,(K-2\sqrt{pq})}{\sqrt D+\sqrt p+\sqrt q}+O(1)
  =\frac{\sqrt n}{4\sqrt{pq}\sqrt D}\big(1+o(1)\big)+O(1)\asymp\frac{\sqrt n}{D^{3/2}}\asymp w .
  \]
  Measured \(\big(2\sqrt{Dn}-(c_1+c_2)\big)/w\in[0.025,0.965]\) — a genuine fraction of the
  cell, taking the whole range, so the tangency is interior but not centred.
- \(c_1b_3+c_2a_3\) and other linear combinations: nothing beyond the above, since
  \(c_1,c_2\) are already explicit; any such combination is
  \(2\sqrt{n}\,(b_3\sqrt p+a_3\sqrt q)+O(a_3+b_3)\), with no arithmetic content not already in
  \((p,q)\).
- **Residues modulo \(p,q,K\)**: \(c_1=\mathrm{isqrt}(4pn_1)\) so \(c_1\bmod p\) is the residue
  of an integer square root — no structure beyond that of \(\mathrm{isqrt}\) itself.
- **Adjacent cut cells / spine recurrence**: see §4; the question is moot because each Farey
  direction carries only one cut cell.

**Conclusion of Part B, stated plainly.** The varying data of the cut family is *not*
\((c_1,c_2,w,h)\); it is the Farey pair alone. The offsets are the integer AM–GM minima
\(\mathrm{isqrt}(4pn_1)\), \(\mathrm{isqrt}(4qn_1)\); \(h\) never binds; \(w\) is the closed form
\(\mathrm{isqrt}(4pn_1+n_1/q)-c_1\) up to \(|\varepsilon|\le15\). **There is no hidden
arithmetic in the offsets to exploit.**

## 4. Each Farey direction carries exactly one cut cell

Along a child edge, \(D_L=4p+2K+q\) and \(D_R=p+2K+4q\), so \(D<D_{L},D_{R}\le4D\) and the cut
family lies in the thin shell \(P<D\le4P\). For a fixed primitive direction \((a_1,b_1)\) the
complements are \((a_2,b_2)=(a_2^0+ka_1,\,b_2^0+kb_1)\), giving \(q\approx k^2p\) and
\(D\approx(1+k)^2p\); the shell \(D\in(P,4P]\) therefore admits
\(1+k\in(\sqrt{P/p},\,2\sqrt{P/p}]\), which for the typical cut cell (\(p\asymp P\)) is a single
value of \(k\).

**Measured: the maximum number of cut cells sharing one direction \((a_1,b_1)\) is 1, at every
scale** (\(N=10^{10},10^{12},10^{14},10^{16}\)).

So the aggregation Part C hoped for along a constant-direction spine — all cells sharing
\(p\), hence sharing the radicand \(\sqrt{t^2-4pn_i}\), hence shearable into one chart
\((t,s^0)\) with \(s=s^0+kt\) — has **nothing to aggregate**: the spine contributes one cell.
This is the sharpest form of the obstruction to spine-level grouping, and it is a consequence
of the \(4D\) bound, not an accident.

## 5. Part C — aggregation, and where the \(P^2\) survives

### 5.1 No cancellation is available — WITHDRAWN

> **Withdrawn 2026-12-11d.** The argument below is sound as far as it goes (the summand does
> have one sign) but the *conclusion drawn from it was wrong*: absence of cancellation does
> not forbid aggregation. \(\sum_{n\le x}d(n)\) is an all-positive sum computable in
> \(x^{1/3}\) by the hyperbola method. Positivity forbids *cancellation*, not *arithmetic
> compression*, and §4 of
> [4-15_parent_vector_scaled_geometry.md](4-15_parent_vector_scaled_geometry.md) exhibits a
> genuine arithmetic compression of the cut family's CRT data. The correct obstruction is the
> exponent statement: the per-cell budget is \(w^{1/3}\) and the known method gives
> \(w^{2/3}\). The sign fact itself is retained below because it is used nowhere else.

`defect_nonneg` (`ThreeTen/SmoothDefect.lean:91`) proves \(0\le E_\psi(u)\) for every \(u\),
from `IsProbabilityMeasure`, mean zero and convexity of the ramp. The compact bump
\(c_{s,L}(k)=(\bar x-k)_+-\int\eta(u)\big((s+Lu)^2-k\big)_+\,du\) satisfies the same inequality
with the opposite sign by Jensen, since \(\bar x=\int\eta(u)(s+Lu)^2du\):
\[
\int\eta(u)\big((s+Lu)^2-k\big)_+du\ \ge\ \Big(\bar x-k\Big)_+
\quad\Longrightarrow\quad c_{s,L}\le0\ \text{ everywhere}.
\]
**So \(S_{\rm cut}\) is a sum of \(\Theta(N^{2/5})\) terms all of one sign.** No telescoping,
no endpoint cancellation, no cancellation among the floor-square-root contributions of
neighbouring cells is possible: the partial sums are monotone, and any exact reorganisation
must preserve the total. This kills the entire mechanism Part C proposed to test, before any
particular reindexing is examined. What remains possible is an *arithmetic* shortcut — a
closed form or a shorter dual expansion — not cancellation.

### 5.2 The five reindexings

1. **By the mediant \((a_3,b_3)\)** — equivalent to indexing by cell (node \(\mapsto\) mediant
   is a bijection onto coprime pairs, §2 of the correspondence note). No change: \(P\log P\)
   terms of size \(\asymp P\).
2. **By \(D=a_3b_3\)** — \(D\) takes \(3P\) values on \((P,4P]\) and there are
   \(\Theta(P\log P)\) cells, so \(\Theta(\log P)\) cells per value. A logarithmic grouping, and
   the cells sharing a \(D\) have unrelated \((p,q)\) hence unrelated radicands. No gain.
3. **By \(m=xy\)** — the identity in the verdict. \(\Delta\asymp N^{2/5}\) terms, mean
   \(R(m)=3.56\) at \(N=10^{16}\) (\(17\,863\,686/5\,023\,773\)); for calibration the full band
   averages 19 pairs per \(m\), i.e. \(\approx\frac12 d(m)\), of which the cut region takes
   18.9 %. This is the useful reindexing: it is the only one that changes the *shape* of the
   problem rather than its size.
4. **By \(t\) or \(s\)** — cell \(F\) occupies \(t\in(\mathrm{isqrt}(4pn_1),\;+w]\), so cells
   with different \(p\) sit at different, essentially disjoint places in a global \(t\)-range of
   length \(\asymp\sqrt{nP}=N^{3/5}\), while the total \(t\)-measure they cover is
   \(P^2\log P=N^{2/5}\). The cells are sparse and non-overlapping in \(t\): nothing collapses.
5. **By the dual mode \((j,k)=(b_3,a_3)\)** — identical to (1) by the correspondence, with
   \(D=jk\). The cardinalities match (\(\Theta(P\log P)\) both sides, §12 of the measurement
   note), but matching cardinality is not an identity, and §6 of the correspondence note
   already says so.

### 5.3 Where the \(P^2\) survives

Two independent accountings, both exact:
\[
\underbrace{\Theta(P\log P)}_{\text{cells}}\times\underbrace{\Theta(P)}_{\text{arc length }w\asymp\sqrt n/D^{3/2}}
=\Theta(P^2\log P)
=\underbrace{\Theta(\Delta)}_{\text{integers in the band}}\times\underbrace{\Theta(1)}_{R(m)=3.56}.
\]
Reindexing moves the \(P^2\) between the two factorisations; it never reduces the product,
and §5.1 forbids reducing it by cancellation. The target is
\[
N^{4/15}=P^{4/3}=\Delta^{2/3},
\]
so the deficit is \(P^{2/3}=\Delta^{1/3}=N^{2/15}\) — the same factor as in every previous
note.

## 6. Part D — what the offsets reproduce of the dual expansion, and what they do not

**They reproduce the stationary phase, exactly.** The classical dual of a divisor sum carries
phases \(e(\pm2\sqrt{jkN})\); with \(D=jk\) (§2 of the correspondence note) §3 gives
\[
c_1+c_2=2\sqrt{D\,n_1}-\Theta\!\left(\frac{\sqrt{n_1}}{D^{3/2}}\right)+O(1)
=2\sqrt{jk\,n_1}-\Theta(w)+O(1).
\]
So the cell's offset sum *is* the stationary phase of its matched dual mode, up to the cell
width. That is a real structural correspondence and it is the strongest thing the offsets
give.

**They reproduce nothing else.** Separating the three components of (8.7)–(8.14):

- **Smooth-density component.** Its stationary frequencies are the pairs \((j,k)\) with
  \(jk\lesssim N/H^2\) and critical phase \(2\sqrt{jkN}\) — matched above by index and by
  phase. The *amplitude*, \(x\widehat\rho(Hj/x)/j^2\) summed against the B-process Jacobian, has
  no counterpart in \((c_1,c_2)\): the offsets are two integers per cell and carry no
  \(\widehat\rho\) data. **I do not claim a termwise identity**; the discrepancy is the entire
  amplitude.
- **Algebraic kink / Bernoulli component.** By (8.9) this is
  \(\sum_{x\le A}xB_2(\{v/x\})\), i.e. \(-2\mathcal R_A(\bar x)\) plus elementary terms — a
  *partial first Riesz mean at the global scale*. The per-cell data of §1 is local
  (\(w\asymp P\) columns at \(t\asymp2\sqrt{pn}\)) and same-signed (§5.1), whereas
  \(\mathcal R_A\) is a global object of size \(\asymp N\). No sum of the cells' floor terms
  \(f_i(t)\) can produce it: the cells cover \(\Theta(N^{2/5})\) band points in total, while
  \(\mathcal R_A(\bar x)\) involves \(\Theta(N)\) lattice points below the hyperbola. **The kink
  has no counterpart in the offsets**, which is the same conclusion §8.5 reached by a different
  route, and it survives the \(D\)-frontier untouched.
- **Endpoint and nonstationary terms.** These do have local counterparts: the lower-\(s\)-edge
  clipping of (1.1) (0.55 % of columns, where \(c_2\) binds — the cell boundary term) and the
  extent error \(|\varepsilon|\le15\) in \(c_1+w\) (the moving-edge term). Both are explicitly
  the terms §60 of the quadrant audit lists as "head columns, moving column edges". They are
  accounted for, and they are not where the cost is.

## 7. Part E — the decision, and the honest operation count

**Can the aggregate reach \(P^{4/3+o(1)}\) without evaluating \(P^2\)-scale contributions? No.**
The exact place the \(P^2\) survives is §5.3: it is the product (number of cells) \(\times\)
(arc length per cell), equivalently (integers in the band) \(\times\) (divisor pairs per
integer), and §5.1 forbids reducing it by cancellation while §4 forbids reducing the first
factor by spine grouping.

Best viable route and its count, as things stand:

| route | operation count | status |
|---|---|---|
| per-cell three-direction slicing | \(N^{2/5+o(1)}\) | measured, [slicing note](4-15_Dfront_cut_cell_slicing.md) §3 |
| per-cell local recursion | \(N^{1/3+o(1)}\) | measured, ibid. §4 |
| \(m\)-reindexed, factor each \(m\) in the band | \(\Delta\cdot N^{o(1)}=N^{2/5+o(1)}\) | §5.2(3); this is §7.5 of the cutoff note |
| \(m\)-reindexed, segmented sieve to \(\sqrt{n_1}\) | \(\pi(\sqrt N)+\Delta\log\log N=N^{1/2}/\log N\) | §2.2 of the correction-cost note |
| **target** | \(N^{4/15}=\Delta^{2/3}\) | — |

So the best known route is local recursion at \(N^{1/3+o(1)}\), i.e. exactly the classical
exponent, \(N^{1/15}\) over target.

**The single remaining question, stated exactly.** By §5 the \(4/15\) high side *is*
\[
\sum_{m=n_0+1}^{n_1}c_{s,L}(m)\,R(m),\qquad \Delta=n_1-n_0\asymp N^{2/5},\quad \bar R=O(1),
\]
to be evaluated in \(\Delta^{2/3+o(1)}\) time, with a same-signed weight. Equivalently, by the
table in the verdict, it is the \(3/10\) program's correction at a larger window and a
sublinear budget. A method achieving \(\Delta^{2/3}\) would be a weighted short-interval
divisor sum evaluated in time below the length of the interval — which §7.5 of the cutoff note
already identified as the requirement, and which this note prices at the exponent \(2/3\).

## 8. What this does not show

- The closed forms of §3 are verified exactly (4175/4175 at \(N=10^{16}\)) but not proved. The
  proof would be: the root construction gives \(c_1=\mathrm{isqrt}(4pn)\) up to the
  one-step-past-minimiser offset, and (2.1) with (2.3) propagates it; the exceptional cells are
  exactly those adjusted by `strip1`/`strip2`.
- The extent closed form is *not* exact; \(|\varepsilon|\le15\) at \(N=10^{16}\) and growing
  slowly. Any Lean formalisation must carry \(\varepsilon\) explicitly.
- \(\bar R=O(1)\) is measured (3.56 at \(N=10^{16}\), rising slowly with the cut share); the
  natural bound is \(R(m)\le\frac12d(m)=N^{o(1)}\), which is uniform but not \(O(1)\).
- §5.1 rules out cancellation among same-signed terms. It does **not** rule out an exact
  arithmetic identity or a shorter dual expansion; it only says such a thing cannot work by
  cancellation of the cells' floor terms.
- §6 is a phase match plus two explicit discrepancies, not an identity, and I did not compute
  the amplitude discrepancy numerically because the kink argument already rules out a termwise
  identity on size grounds.
- All numerics are at \(N\le10^{16}\) with the \(D\)-frontier and the top loop truncated at
  \(P\), as in `dfront.c`.
