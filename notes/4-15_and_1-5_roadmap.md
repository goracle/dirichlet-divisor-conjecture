# Roadmap: from the proved \(1/3\) and \(9/28\) methods to \(4/15\) and \(1/5\)

## 0. Scope and status

This note is a research roadmap for the next complexity improvements. It is **not** a claim that either new exponent has been proved.

A companion [proof ledger](4-15_proof_ledger.md) records the exact compact-bump smoothing identity, the dual-index cutoff for the *smoothed Riesz term*, and a conditional fallback-cost theorem. Further notes isolate the [low-side branch-spine charge](4-15_spine_length_charge.md), the [polynomial-weight and paired-rectangle machinery](4-15_polynomial_weight_extension.md), and the newer [positive-quadrant higher-Riesz cone audit](4-15_positive_quadrant_riesz_cone_audit.md). The cone audit now records exact positive-quadrant integration-by-parts, Bessel, zero-axis, and spatial-square identities. Section 13 identifies the unsmoothed spatial high square exactly as (2(S_2+S_3-B_X)-D_X), with (B_X,D_X) closed-form rectangles; Section 14 allocates the compact-Riesz transition band by the same short factorizations used in the finite-difference correction. Sections 15–17 give the central-strip recurrence, corrected compressed-edge cost, and exact zero-axis / boundary-row formulas; the central far-strip endpoint cost is conditionally below 4/15. Section 18 gives the precise Lean theorem package for the spatial high-square identity. Sections 19 and 24 derive the radial recurrence and close the fixed-order Bessel asymptotic remainder. Sections 20–22 give explicit finite shifted-denominator sums and certified polylogarithmic evaluators for digamma/Hurwitz-zeta values and the incomplete-Fresnel profile. Section 23 gives an exact quadratic coordinate and a uniform fixed-order remainder estimate for the incomplete angular integral, with a refined \(N^{12/95+o(1)}\) Fresnel-band count.

Sections 25–26 and proof-ledger §§10.28–10.29 show that the complete-saddle part of the product-cutoff point-kink tail returns exactly the partial Riesz primitive \(\operatorname{weightedS1}(N-1,A+1)\), plus elementary terms. Thus this B-process self-reproduces the original initial-strip problem; no matching cancellation with the smoothed main term has been identified. Balancing the *conjectural* \(M^{6/7}\) finite table against modewise evaluation of the returned block gives an architecture-specific \(6/19\) barrier, not a general lower bound.

The finite \(X^{6/7}\) restricted Li table is not yet proved. Section 27 shows that direct use of Hiary's cubic exponential-sum theorem imposes the raw-coefficient condition \(c\le K^{-2}\), which forces shorter blocks than the claimed \(K=X^{1/7}\). A custom restricted-query interpolation scheme may still do better, but its precomputation grid, modulo-one coefficient wrapping, query cost, and bit complexity have not been established. The remaining global tasks are therefore (i) a genuinely faster partial-Riesz evaluator or a new aggregate algorithm for the complementary reciprocal cone, (ii) a proved finite Li-table construction, and (iii) the combined end-to-end error ledger. No \(4/15\) or \(1/5\) algorithm is claimed.

The existing results are the baseline:

- The weighted Sladkey evaluator has an exact connection to the first-Riesz/divisor-pair target and a proved \(\Theta(N^{1/3}\log N)\) operation count.
- The Li-style smoothed/dual method gives the already-established \(N^{9/28+o(1)}\) route.
- The current formalization contains substantial infrastructure for weighted Sladkey recursion, Farey geometry, smoothing, Fourier transforms, Chebyshev approximation, quadrature, dual truncation, and cost ledgers.
- The Gaussian/first-Riesz bridge remains an independent analytic check. The primary hybrid interface is the compact-bump identity in §7 of the [proof ledger](4-15_proof_ledger.md), which is already the interface used by Window.lean and the Li-style dual development.

The new targets are:

1. **First target: \(N^{4/15+o(1)}\).** Keep the conservative Sladkey fallback estimate on the low-product side, but use a paired/Fourier dual method on the high-product side.
2. **Stronger target: \(N^{1/5+o(1)}\).** Replace the conservative low-side fallback estimate by an exact paired-frontier/column algorithm whose cost is essentially the number of relevant product indices.

The two targets share the same high-side problem. The \(1/5\) target additionally depends on the paired-frontier theorem.

Throughout, let \(N\) denote the large integer parameter (usually the shifted input \(n+1\)). Use a new symbol \(J\) for the paired-window width, to avoid colliding with the \(L\) used in the existing Li smoothing notes. Integer endpoints are obtained by the appropriate floors/ceilings; the real-power choices below describe their scales.

---

## 1. The exponent balance that sets the roadmap

Choose
\[
J=N^{2/5},\qquad P_*=\frac{N}{J^2}=N^{1/5},
\]
and define the paired endpoints
\[
n_0=N-J,\qquad n_1=N+J+1,\qquad
\Delta n=n_1-n_0=2J+1.
\]

There are three principal cost terms, plus shared traversal and correction work:
\[
T(N)=T_{\rm shared}+T_{\rm low}+T_{\rm high}+T_{\rm corr}.
\]

### 1.1 Conservative low-product/fallback cost

The proved conditional fallback estimate is Theorem 7.2 of the [proof ledger](4-15_proof_ledger.md): if the active local fallback nodes satisfy the existing SL/DL hypotheses, form a prefix-antichain, and obey \(m(F)\leq P_*=\lceil N/J^2\rceil\), then
\[
T_{\rm low}
\leq \frac{4.8}{c}N^{1/6}\sqrt{P_*}
\left(1+\frac12\log P_*\right).
\]
At \(J=N^{2/5}\), this is \(O(N^{4/15}\log N)\). The spine-index injection and divisor-pair summation are proved; the actual correction-frontier cutoff and full branch/terminal traversal cost are not.

### 1.2 Candidate high-product/dual cost

The compact-bump dual analysis proves the retained-index cutoff
\[
M_H=\left\lceil1024\,\frac{N}{H^2}(\log N)^4\right\rceil.
\]
At \(H=J=N^{2/5}\), this is \(O(N^{1/5}\log^4N)\), with explicit tail \(O(N^{-141/20}\log^4N)\); see §7.2 of the proof ledger. The remaining high-side issue is the implementation cost of each quadrature/phase oracle call, not the number of retained dual indices.

### 1.3 Stronger low-side target from paired-frontier compression

If the low-product paired frontier can be evaluated in
\[
T_{\rm low}^{\rm pair}
 \ll P_*\operatorname{polylog}N,
\]
then
\[
\boxed{T_{\rm low}^{\rm pair}
       \ll N^{1/5}\operatorname{polylog}N.}
\]
The high and low sides then balance at \(N^{1/5+o(1)}\).

The count
\[
\sum_{a\le P_*}\left\lfloor\frac{P_*}{a}\right\rfloor
 =O(P_*\log(2P_*))
\]
is the right cardinality scale. It is not yet the algorithmic bound: one must prove that the paired terminal nodes inject into this product-pair set, that the frontier is an antichain of the required kind, and that each resulting column is evaluated without enumerating its lattice points.

### 1.4 What the exponent arithmetic does and does not establish

| Component | Desired estimate | At \(J=N^{2/5}\) | Status |
|---|---:|---:|---|
| Local fallback leaves | \(N^{1/6}\sqrt{N/H^2}\operatorname{polylog}N\) | \(N^{4/15}\operatorname{polylog}N\) | Proved conditionally on prefix-antichain and \(m(F)\leq N/H^2\) |
| Paired-frontier low side | \((N/H^2)\operatorname{polylog}N\) | \(N^{1/5}\operatorname{polylog}N\) | Stronger conjectural improvement |
| High-side retained dual indices | \((N/H^2)\operatorname{polylog}N\) | \(N^{1/5}\operatorname{polylog}N\) | Cutoff and analytic tail proved; per-index bit cost remains |
| Shared recursion traversal | At most the target total cost | Must be proved separately | Critical accounting obligation |
| Corrections, preprocessing, precision | At most the target total cost | Must be proved separately | Critical end-to-end obligation |

In particular, a cost estimate for the leaves is not a total complexity theorem. If constructing or traversing the paired recursion tree still costs \(N^{1/3}\), neither target follows. The shared traversal must be compressed and charged explicitly.

---

## 2. Work package A: exact reciprocal transformation of a complete Farey sector

This is the first algebraic target because it removes the square-root floor functions from the complete-sector paired-boundary count.

Use Farey data satisfying
\[
a_1b_2-a_2b_1=1,\qquad
p=a_1b_1,\quad q=a_2b_2,\quad
K=a_1b_2+a_2b_1.
\]
The determinant-one identity gives
\[
K+1=2a_1b_2,\qquad K-1=2a_2b_1,
\qquad K^2-4pq=1.
\]

For the upper quadratic boundary define
\[
U_n(t)=\frac{Kt+\sqrt{t^2-4pn}}{2p},\qquad
R_n(t)=\frac{t-\sqrt{t^2-4pn}}{2p}.
\]
Then
\[
U_n(t)=\frac{(K+1)t}{2p}-R_n(t).
\]
On a residue class \(t=r+2pj\), the first term is
\[
\frac{(K+1)t}{2p}
 =\frac{b_2r}{b_1}+(K+1)j.
\]
The \(j\)-term is integral, so it disappears inside the fractional part. The upper-boundary floor difference reduces to
\[
E_t^+
=\left\lfloor\frac{b_2r}{b_1}-R_{n_0}(t)\right\rfloor
 -\left\lfloor\frac{b_2r}{b_1}-R_{n_1}(t)\right\rfloor.
\]

For an integer threshold \(m\), put
\[
z=b_2r-b_1m.
\]
Then \(b_2r/b_1-m=z/b_1\). The inverse relation for \(R_n\) is exact:
\[
R_n(t)=c
\quad\Longleftrightarrow\quad
t=pc+\frac nc.
\]
Substituting \(c=z/b_1\) gives
\[
\boxed{T_n^+(z)=a_1z+\frac{b_1n}{z}.}
\]
Moreover, the determinant relation implies
\[
r\equiv a_1z\pmod{b_1}.
\]
Thus the square-root boundary crossing is converted into a reciprocal threshold.

Summing over the complete set of residue classes uses
\[
\sum_{j=0}^{m-1}
 \left\lceil x-\frac jm\right\rceil
 =\lceil mx\rceil.
\]
The proposed exact complete-sector identity is
\[
\boxed{
\sum_{\text{upper-arm }t}E_t^+
=
\sum_{\substack{z\ge1\\a_1z^2\le b_1n_0}}
\left(
\left\lceil\frac{n_1}{z}\right\rceil
-\left\lceil\frac{n_0}{z}\right\rceil
\right).
}
\]
The lower arm is expected to have the symmetric form
\[
\boxed{
\sum_{\text{lower-arm }t}E_t^-
=
\sum_{\substack{z\ge1\\b_1z^2\le a_1n_0}}
\left(
\left\lceil\frac{n_1}{z}\right\rceil
-\left\lceil\frac{n_0}{z}\right\rceil
\right).
}
\]

**Endpoint warning.** The boxed complete-sector formulas above are provisional, not proved identities. On the common real-root domain (t\geq\lceil2\sqrt{pn_1}\rceil), the displayed upper-arm formula omits a lower discriminant/domain cutoff and is false in general. The exact corrected count on that domain is Theorem 3.1 of the [proof ledger](4-15_proof_ledger.md). A simpler formula may still hold for a different precisely defined sector interval, but that interval and its endpoint conventions must be stated and proved. The lower-arm formula also needs its own derivation.

### Proof obligations for A

1. Write down the exact admissible \(t\)-range and residue system for a complete positive Farey sector.
2. Prove the root identity and the residue-class reduction with the chosen endpoint conventions.
3. Prove the threshold-crossing correspondence \(R_n(t)=z/b_1\) including positivity and discriminant restrictions.
4. Prove the residue permutation \(r\equiv a_1z\pmod{b_1}\) is bijective.
5. Apply the ceiling-sum identity with the exact residue interval; account for any incomplete first or last residue class.
6. Derive the displayed \(z\)-cutoff, and verify whether equality at the endpoint contributes zero, one, or requires a half-open convention.
7. Prove the lower-arm identity by the explicit transposition, not merely by saying it is symmetric.

**Deliverable A:** a theorem giving the paired upper- and lower-arm counts as finite reciprocal divisor-strip sums, with all endpoint conventions explicit. This result is an exact identity and should be proved independently of any asymptotic approximation.

---

## 3. Work package B: exact finite-node reciprocity by a unimodular map

The complete-sector formula does not directly solve the finite rectangles emitted by the actual Sladkey recursion. For a finite node, use the determinant-one coordinate transformation
\[
x=b_2t-b_1s,\qquad y=a_1s-a_2t.
\]
Its matrix has determinant
\[
\det\begin{pmatrix}b_2&-b_1\\-a_2&a_1\end{pmatrix}
=a_1b_2-a_2b_1=1.
\]
It is therefore a bijection of \(\mathbb Z^2\), with inverse
\[
\boxed{t=a_1x+b_1y,\qquad s=a_2x+b_2y.}
\]
The relevant product/boundary form becomes \(xy\) in the new coordinates:
\[
xy=(b_2t-b_1s)(a_1s-a_2t)=:Q(t,s).
\]

Suppose the original node is the integer rectangle
\[
t_0\le t\le t_1,\qquad s_0\le s\le s_1,
\]
and the paired product window is
\[
N-J\le xy\le N+J.
\]
For a fixed positive integer \(x\), all admissible \(y\) lie in one integer interval. Its endpoints are
\[
L(x)=\max\left\{
 \left\lceil\frac{N-J}{x}\right\rceil,
 \left\lceil\frac{t_0-a_1x}{b_1}\right\rceil,
 \left\lceil\frac{s_0-a_2x}{b_2}\right\rceil
\right\},
\]
\[
U(x)=\min\left\{
 \left\lfloor\frac{N+J}{x}\right\rfloor,
 \left\lfloor\frac{t_1-a_1x}{b_1}\right\rfloor,
 \left\lfloor\frac{s_1-a_2x}{b_2}\right\rfloor
\right\}.
\]
Thus the exact finite-node count is
\[
\boxed{C=\sum_{\substack{x>0\\x\text{ in the feasible projection}}}
       \max(0,U(x)-L(x)+1).}
\]
The feasible \(x\)-range must be derived from the transformed node inequalities; it must not be replaced by an unproved infinite or rectangular range.

### 3.1 Exact weighted column evaluation

The first-Riesz weight on the product-pair target is \(N+1-xy\). For a fixed \(x\), its sum over the whole \(y\)-column is
\[
\boxed{
\sum_{y=L}^{U}(N+1-xy)
=(U-L+1)(N+1)
 -x\frac{(L+U)(U-L+1)}2.
}
\]
No lattice-point enumeration is needed.

For polynomial moments of the local variable \(N-xy\),
\[
\sum_{y=L}^{U}(N-xy)^r
=\sum_{j=0}^{r}\binom rj N^{r-j}(-x)^j
       \sum_{y=L}^{U}y^j.
\]
Each inner sum is a Faulhaber polynomial in \(L,U\). The shift from \(N-xy\) to the target's \(N+1-xy\) is handled exactly by binomial expansion.

### Proof obligations for B

1. Formalize the \(\mathrm{SL}_2(\mathbb Z)\) bijection and the inverse formulas.
2. Prove \(xy=Q(t,s)\), with the exact quadratic form used by the paired recursion.
3. Derive the \(L(x),U(x)\) clipping formulas, with all denominator-sign assumptions recorded.
4. Prove the feasible \(x\)-projection is an explicit finite interval or a controlled finite union of intervals.
5. Prove exact unweighted and first-Riesz weighted column formulas.
6. Prove the Faulhaber moment evaluator for arbitrary fixed degree \(r\); then specialize to the degree needed by the kernel approximation.
7. Give an arithmetic-operation and bit-cost bound for evaluating a column. A claim of “polylogarithmic column cost” requires bounds on polynomial degree, coefficient size, and precision.

**Deliverable B:** a finite-node theorem that replaces the two square-root boundary floors by exact one-dimensional floor/ceiling clipping and evaluates polynomially weighted columns without enumerating \(y\).

---

## 4. Work package C: paired split displacement and shared recursion

The finite-node reciprocity becomes algorithmically useful only if the two nearby recursions share almost all of their structure on the low-product region.

Set
\[
D=p+q+K.
\]
Since \(K^2-4pq=1\),
\[
(K+2p)^2=4pD+1.
\]
The existing exact split quantity can therefore be written
\[
\boxed{
u_4^{\rm raw}(n)
 =\operatorname{isqrt}\left(4pn+\left\lfloor\frac nD\right\rfloor\right).
}
\]
This is the preferred starting point for the displacement estimate: it avoids manipulating the square-root expression and the floor independently.

For \(n_0=N-J\), \(n_1=N+J+1\), and \(\Delta n=2J+1\), the target estimate is
\[
\boxed{
u_4^{\rm raw}(n_1)-u_4^{\rm raw}(n_0)
\le
1+\Delta n\sqrt{\frac p{n_0}}
+\frac{\Delta n/D+1}{4\sqrt{pn_0}}.
}
\]
The \(1\) accounts for the integer-square-root/floor discrepancy. The two remaining terms come from the difference-of-square-roots identity applied to the exact radicands.

If \(n_0\ge N/2\), \(D\ge p\ge1\), and
\[
p\le P_*=\frac{N}{J^2},
\]
then the right side is \(O(1)\), uniformly in the node, for \(J=N^{2/5}\). The transposed argument should give the same result with \(q\) in place of \(p\).

### 4.1 Strip transitions

The \`postStrip\` state can change its offsets when one of the strip tests changes truth value between \(n_0\) and \(n_1\). Those tests are monotone in the threshold \(n\), so each individual test can toggle at most once across the interval. This suggests only a bounded number of strip-transition cases per paired node.

That observation is not yet a shared-recursion theorem. The proof must show that after a strip transition:

- the paired child states still correspond under the determinant-one map;
- no descendant is silently counted twice or dropped;
- the number of exceptional child/terminal regions is bounded by the displacement and strip-toggle counts;
- the common part of the recursion is traversed once, not once for each endpoint.

### 4.2 The decisive frontier statement

For the \(1/5\) target, prove that the paired terminal nodes form the required prefix-antichain and that the relevant spine/Farey index map injects the frontier into
\[
\{(a,b)\in\mathbb N^2:ab\le P_*\}.
\]
The corresponding cardinality is
\[
O(P_*\log(2P_*)).
\]
The existing spine-index injection is a likely ingredient, but its hypotheses must be checked against the *paired terminal frontier*; an injection for a single recursion or a different prefix set is not automatically sufficient.

For the \(4/15\) target, the stronger antichain compression is not required if one can rigorously bound the localized fallback work by the weighted sum in §1.1. The shared traversal is still required.

### Proof obligations for C

1. Prove the exact radicand identity from \(K^2-4pq=1\).
2. Prove the displayed displacement inequality with integer-square-root errors included.
3. Specialize it uniformly to \(p\le P_*\) and, separately, \(q\le P_*\).
4. Enumerate and prove the strip-toggle cases.
5. Define the paired recursion state and paired children explicitly.
6. Prove a shared-traversal invariant and charge each common node once.
7. Prove the conservative low-side weighted fallback sum for \(4/15\).
8. Prove the prefix-antichain and product-index injection for \(1/5\).
9. Include root enumeration, terminal handling, and all node-construction work in the cost ledger.

**Deliverable C:** two complexity lemmas: a conservative localized fallback bound sufficient for \(4/15\), and a stronger paired-frontier bound sufficient for \(1/5\), both including shared traversal.

---

## 5. Work package D: paired compact-correction traversal and dual evaluation

The exact smoothing identity from Theorem 7.1 of the [proof ledger](4-15_proof_ledger.md) is
\[
R(\bar x)=S_{\rm smooth}+\mathcal C,\qquad
S_{\rm smooth}=\int_{-1}^1\eta(u)R((s+Lu)^2)\,du,
\]
with
\[
\mathcal C=\sum_{(s-L)^2<k<(s+L)^2}d(k)c_{s,L}(k).
\]
The correction coefficient vanishes identically outside this interval. The two terms are separate exact summands and must not be conflated.

### 5.1 Voronoï cutoff for the smoothed Riesz term

On \(x(u)=(s+Lu)^2\), the Bessel main-term phase is exactly linear in \(u\):
\[
4\pi\sqrt m(s+Lu)-\frac{5\pi}{4}
=\left(4\pi s\sqrt m-\frac{5\pi}{4}\right)+2\pi(2L\sqrt m)u.
\]
The existing DualFourier.lean estimate and tail argument give
\[
M_H=\left\lceil1024\,\frac{N}{H^2}(\log N)^4\right\rceil
\]
retained dual indices, with tail
\[
2^{34}(\log N)^4N^{-25/4}H^{-2}.
\]
At \(H=N^{2/5}\), the retained length is \(O(N^{1/5}\log^4N)\) and the tail is \(O(N^{-141/20}\log^4N)\). The Hankel/K2 remainder and quadrature error budgets are developed in VoronoiSplit.lean and DualQuad.lean.

**Scope warning:** this cutoff is for the Voronoï expansion of \(S_{\rm smooth}\). It does not, by itself, evaluate the high-\(m(F)\) part of the separate correction \(\mathcal C\). The dual index \(m\) in the Voronoï sum and the smaller Farey product \(m(F)=\min(F.p,F.q)\) are different indices; no identity between their omitted tails is presently known.

### 5.2 Exact Fourier split of the local correction

The [polynomial-weight note](4-15_polynomial_weight_extension.md), §8, derives
\[
c''=\delta_{\bar x}-f_X,\qquad
\widehat c(\xi)=
\frac{e(-\xi N)\widehat\rho(H\xi)-e(-\xi\bar x)}{4\pi^2\xi^2}
\quad(\xi\ne0),
\]
with the removable zero mode \(\widehat c(0)=-\tfrac12\operatorname{Var}(X)\). Complete-line Poisson summation gives an exact decomposition of \(\mathcal C\) into:
- an explicit variance/harmonic term;
- a smooth-density Fourier sum involving \(\widehat\rho(Hj/x)\);
- an algebraic kink term \(-\frac{x}{2}B_2(\{\bar x/x\})\).

The smooth term has a promising **stationary-frequency count**
\[
N^{1/5}\operatorname{polylog}N
\]
after root-half reflection and dyadic decomposition. This is a count of candidate stationary modes, not yet a B-process operation/bit-cost theorem. Endpoint terms, nonstationary integrals, amplitude evaluation, and certified quadrature remain.

The algebraic kink term is exactly a partial first Riesz mean plus elementary harmonic/polynomial terms. The combined identity in §8.5 of the polynomial-weight note makes this explicit. Therefore the smooth-mode count does not alone compute \(\mathcal C\), and it must not be called the high-\(m(F)\) correction algorithm without a separate theorem.

### 5.3 Low-side correction and the \(4/15\) branch-spine charge

Let
\[
P_H=\left\lceil\frac{N}{H^2}\right\rceil.
\]
The [branch-spine note](4-15_spine_length_charge.md) proves that, conditional on the low traversal being a pruned subforest of the original source tree with the existing head certificates and cutoff \(m(F)\le P_H\), both branch nodes and fallback work cost
\[
O\!\left(N^{1/6}\sqrt{P_H}\log(2P_H)\right).
\]
At \(H=N^{2/5}\), this is \(O(N^{4/15}\log N)\). The small-\(m\) root/head scale conditions are reduced to the existing RootData/LeftHeadG/RightHeadG context machinery. The remaining transfer is the exact paired correction traversal and its high-side complement.

### 5.4 Polynomial weight and paired-rectangle primitives

The [polynomial-weight note](4-15_polynomial_weight_extension.md) proves an exact moment evaluator for polynomial weights \(P(H)\), with degree \(O((\log N)^2)\) sufficient for the piecewise Gevrey approximation to \(c_{s,L}\). This gives only a polylogarithmic overhead **after a cell or column has been isolated**; it does not itself prune the cumulative recursion.

The same note proves an exact paired-rectangle identity for two cumulative states with the same Farey chart. Their difference is the product band in the common rectangle plus at most eight rectangle strips. If both states branch, the two middle-polygon contributions and the two same-Farey-pair child differences satisfy an exact additive recurrence. This supplies a concrete shared-work primitive for paired states. The new [root-pair stability note](4-15_root_pair_stability.md) proves that all four root-rectangle edges move by at most \(13\) over the paired window for low roots \(a\le P_H\). It further proves that, whenever both root states branch, the first split parameters move by absolute constants: \(|\Delta u_4|\le24\) and \(|\Delta v_4|,|\Delta v_5|\le175\). Hence root boundary strips and both root branch-polygon moment evaluations cost \(O(P_H\operatorname{polylog}N)\) in total. Preserve the two original root Nodes as a paired state; do not construct an artificial clipped RootData node. The remaining root-level issue is the one-sided branch/leaf mismatch and propagation of the paired geometry down the trees.

### 5.5 Remaining obligations

The low side has a simpler route than a full paired recursion. The compact correction is split at its kink and each one-sided piece is approximated by a polynomial. With
\[
a_-=\lfloor x_-\rfloor,\qquad
m_0=\lfloor\bar x\rfloor,\qquad
b_+=\lceil x_+\rceil-1,
\]
the correction is a sum of two exact band expressions:
\[
\mathcal W_{P_-}(m_0)-\mathcal W_{P_-}(a_-)
+\mathcal W_{P_+}(b_+)-\mathcal W_{P_+}(m_0).
\]
Thus at most four cumulative polynomial-weighted evaluations are needed.

1. For each of these fixed thresholds independently, prove the \(m(F)\le P_H\) truncation is a pruned subforest of the original source recursion. The [branch-spine note](4-15_spine_length_charge.md), §7, shows that each such low forest has cost \(N^{4/15+o(1)}\); the fixed number of thresholds only changes the constant. This avoids requiring paired branch/leaf geometry for the low-side exponent.
2. Identify an exact evaluation or bound for the high-\(m(F)\) residual of each cumulative evaluation, or directly for their two band differences. The smoothed-Riesz Voronoï tail is not this residual. The compact-correction Fourier split is promising, but its algebraic part is a root-half first Riesz mean and the map from high-\(m(F)\) cells to the smooth dual sum is open.
3. Complete the B-process/nonstationary/endpoint analysis and prove polylogarithmic bit cost for the smooth dual modes and polynomial coefficients.
4. Combine the smoothing-centre displacement, Hankel/K2 remainder, local-weight approximation, smooth dual error, high-\(m(F)\) residual, and final rounding error into one strict \(<1/2\) ledger.

The paired-rectangle and root-pair stability results remain useful for sharing work and controlling transition terms, but they are not prerequisites for the conservative low-side \(4/15\) charge.

**Deliverable D:** a finite-threshold low/high decomposition in which each low part is independently charged at \(N^{4/15+o(1)}\), and the high-\(m(F)\) residual is evaluated separately at \(N^{1/5+o(1)}\) or better. Then strengthen the low side to \(N^{1/5+o(1)}\operatorname{polylog}N\) for the ambitious target.


## 6. Work package E: polynomial moments, kernel approximation, and exact rounding

The exact column formula in B is useful if the localized kernel can be approximated by polynomials of manageable degree on each clipped column range.

For a fixed column, compute
\[
\sum_{y=L}^{U} P(N-xy)
\]
exactly for a polynomial \(P\), using its monomial expansion and Faulhaber sums. The actual correction generally has two one-sided profiles,
\[
\Psi_J(s),\qquad \Psi_J(-s),\qquad s\ge0,
\]
so the approximation should be built separately on the two sides unless a proved symmetry permits a single representation.

The intended division of labor is:

- **Exact geometry:** the determinant-one map and floor/ceiling clipping determine the integer points.
- **Exact polynomial summation:** Faulhaber formulas evaluate whole columns.
- **Approximate smooth analysis:** Chebyshev or another certified polynomial approximation handles the kernel/amplitude.
- **Certified arithmetic:** quadrature, phase evaluation, and coefficient errors are summed globally.

The existing Bernstein/Chebyshev, panel-ellipse, Gevrey, composite quadrature, and perturbation modules are likely reusable. They do not automatically prove the approximation degree or total bit cost for the new \(\Psi_J\)-weighted columns.

### Error ledger

The final approximation must carry separate terms for:

1. polynomial approximation of each one-sided kernel;
2. finite-node endpoint clipping and incomplete columns;
3. high-side Poisson/B-process truncation and stationary-phase remainders;
4. low-side frontier or fallback truncation;
5. phase and Fourier-transform evaluation;
6. coefficient rounding and finite-precision arithmetic;
7. any omitted tail beyond the product cutoff.

The sum of all errors must be strictly below \(1/2\) in the natural integer-valued target normalization (or below the exact margin required by the chosen rounding map). A formal statement with an oracle whose error is merely assumed small is not the final algorithmic result: the oracle's implementation and total work must be included.

### Cost model

For each stage, record both:

- arithmetic operation count;
- bit complexity, including the precision required to certify the final rounding.

Polylogarithmic factors may be absorbed into \(N^{o(1)}\), but only after polynomial degree, coefficient height, precision, and number of calls have been bounded.

**Deliverable E:** a single error ledger and a single operation/bit-cost ledger for the actual paired algorithm.

---

## 7. Final theorem packages

### 7.1 The \(4/15\) theorem

Set \(H=\lfloor N^{2/5}\rfloor\) and \(P_H=\lceil N/H^2\rceil\asymp N^{1/5}\). The desired theorem is
\[
\boxed{T(N)\ll_\varepsilon N^{4/15+\varepsilon}
       \quad\text{for every }\varepsilon>0.}
\]
For the two one-sided polynomial approximants to the compact correction, write each band as a difference of cumulative weighted sums at its two integer endpoints. This produces at most four cumulative evaluations. The [branch-spine note](4-15_spine_length_charge.md), §7, shows that the low-\(m(F)\) forest for each threshold can be truncated and charged independently:
\[
T_{\rm low,total}\ll N^{1/6}\sqrt{P_H}\operatorname{polylog}N
=N^{4/15+o(1)}.
\]
No paired recursion is required for this low-side exponent.

The remaining theorem is an exact high-\(m(F)\) evaluator for the local-correction residual, with cost \(N^{1/5+o(1)}\), plus certified bit-cost and error bounds. The smoothed-Riesz Voronoï cutoff alone does not supply this residual. The compact-correction smooth Fourier component has an \(N^{1/5}\operatorname{polylog}N\) stationary-frequency count, but its algebraic kink component is a root-half Riesz mean and still needs an exact matching argument.


### 7.2 The \(1/5\) theorem

Under the same \(H,P_H\), the stronger target is
\[
\boxed{T(N)\ll_\varepsilon N^{1/5+\varepsilon}
       \quad\text{for every }\varepsilon>0.}
\]
In addition to the exact high-\(m(F)\) correction residual and its bit-cost proof, strengthen each independent low-threshold forest from the branch-spine envelope to a paired-frontier/column bound
\[
T_{\rm low,total}\ll P_H\operatorname{polylog}N
=N^{1/5+o(1)}.
\]
The stronger low-side statement requires the paired terminal frontier to be a prefix-antichain, inject into pairs \(ab\le P_H\), and be evaluable with polylogarithmic cost per column. Shared traversal may improve constants, but the \(1/5\) theorem does require this stronger low-side frontier compression.


## 8. Recommended order of attack

1. Use the exact polynomial-weight approximation to write the correction as at most four cumulative weighted evaluations with integer cutoffs.
2. Prove that, for each threshold independently, the \(m(F)\le P_H\) truncation is the source-tree pruned forest covered by the branch-spine theorem. This should close the conditional \(N^{4/15+o(1)}\) low-side cost without any paired-tree mismatch argument.
3. Attack the exact high-\(m(F)\) correction residual. Keep separate the smoothed-Riesz Voronoï tail, the smooth compact-correction Fourier modes, and the algebraic root-half Riesz term; do not identify their indices without an exact theorem.
4. Complete the smooth dual B-process, nonstationary, endpoint, bit-cost, and rounding ledgers.
5. Use the paired-rectangle and root-pair stability notes as optional mechanisms for reducing repeated work or proving transition estimates.
6. Only after the \(4/15\) theorem is closed, strengthen the low-side frontier to \(O(P_H\operatorname{polylog}N)\) for \(1/5\).


## 9. Immediate next mathematical questions

The most leveraged questions are now:

1. For each cumulative polynomial-weighted evaluation, formalize the \(m(F)\le P_H\) truncated source forest and discharge its RootData/LeftHeadG/RightHeadG hypotheses uniformly for the four nearby thresholds.
2. Give an exact partition of the omitted \(m(F)>P_H\) subtrees into a high-\(m(F)\) residual, with no gaps or multiplicity.
3. Relate that high-\(m(F)\) residual to the smooth Fourier modes in §8 of the polynomial-weight note, or derive a separate direct evaluator.
4. Prove the B-process and endpoint terms for the compact-correction Fourier sum, including the low-frequency/zero-mode aggregate and bit complexity.
5. For the stronger \(1/5\) target, determine whether the independent low-tree fallback frontier can be compressed to \(O(P_H\operatorname{polylog}N)\), or whether a genuinely paired terminal frontier is needed.

The strategic distinction is now clear: \(4/15\) does not require paired low trees; its central unresolved part is the exact high-\(m(F)\) residual. The \(1/5\) target additionally needs a stronger low-side frontier compression.


**Stationary-phase remainder audit (2026-12-07).** The exact quadratic Morse coordinate in §23 is retained, but §23.2's original one-regime amplitude derivative bound was too strong for \(|u|\gg\sqrt\Lambda\). The corrected two-regime recurrence splits at \(\sqrt\Lambda\), giving remainder
\[
O_K\!\left(\Lambda^{-1/2}R^{1-2K}+\Lambda^{-K}\right).
\]
After the existing mode weights and \(\|G\|_1\) bound, the two contributions are \(N^{73/95-K/5+o(1)}\) and \(N^{92/95-3K/5+o(1)}\), respectively, so fixed \(K=K(B)\) still gives \(O(N^{-B})\). The \(e(+u^2)\) versus \(e(-u^2)\) Fresnel convention is also made explicit by conjugation. This repairs the displayed tail estimate. Section 29 of the cone audit now closes the *inner* endpoint algebra: an all-order rational recurrence in the original angular coordinate reduces each finite b-sum to the existing S_v/T_v digamma-Hurwitz families. Section 29.1 also gives a candidate (N^{8/95+o(1)}) outer aggregation for the retained upper-endpoint symbols, with a power-saving Taylor remainder. What remains there is certified interval/rounding implementation; the restricted Li-table construction and complementary reciprocal-cone evaluation remain the major global obstructions.


**Rational endpoint-symbol update (2026-12-07).** The new §29 of the
[positive-quadrant cone audit](4-15_positive_quadrant_riesz_cone_audit.md)
derives
\[
F_0(y)=y^{-1},\qquad
F_{k+1}=-\left(\frac{F_k}{\phi'(y)}\right)',
\qquad \phi'(y)=b-\frac{ar}{y^2}, and proves that the endpoint symbols are rational
functions of \(bX^2-ar\) at every fixed order. The shifted polynomial
recurrence \(Q_{k+1}=((3k+1)z+k+1)Q_k-2z(z-1)Q_k'\) controls all orders.
Since \(X\) is integral, the endpoint phases are independent of \(b\), and
the weighted finite b-sums reduce exactly to the existing \(S_v/T_v\)
families. This removes the suspected radical obstruction from the inner
endpoint aggregation; it does **not** yet prove the outer \(a,r\) summation
or the end-to-end complexity.


**Upper-endpoint aggregation update (2026-12-07).** Section 29.1 now
recasts the \(b=Qa+d\) sum as \(S_v(Qa,\tau;D_a)\) with
\(\tau=a(Q-r/X^2)\). Its derivatives satisfy the exact shift rule
\(\partial_\tau^\ell S_v=(-1)^\ell(v)_\ell S_{v+\ell}\). For the only
explicitly retained upper-endpoint orders \(n\le2\), the remaining
\(a\)-weights are \(a^{j-4}\), \(j\le2\), hence summable. A fourth-order
Taylor expansion in the scaled parameter has worst aggregate remainder
\(N^{-98/95+o(1)}\), and the candidate endpoint cost is
\(N^{8/95+o(1)}\), conditional on certified special-function and
polynomial-exponential interval evaluation. This closes the algebraic
endpoint aggregation at the operation-count level; it does not close the
global high-cone Li table or reciprocal-cone problem.


**Coupled reciprocal-cone transform (2026-12-07).** Section 30 of the cone
audit computes the full two-dimensional stationary map for the complementary
reciprocal cone. For dual variables \(u<0<v\), the saddle is
\(k=N/v,\ j=-uN/v^2\); after \(h=-u\), the transformed kernel is again
\(v h^{-2}e(-Nh/v)\). Its support is
\(N/K_q<v<N/K_0,\ h>v/K_0\), and the map is an involution on the denominator
interval. Therefore a coupled interior stationary transform does not shorten
the reciprocal cone either. Nonstationary dual modes and all boundary terms
remain essential; the next gain must be arithmetic or cancellation-based.


**GCD/Möbius audit (2026-12-07).** Section 31 of the cone audit checks the
other obvious arithmetic compression of the complementary reciprocal cone.
After writing \(j=ga,k=gb\) and applying Möbius inversion, the harmonic
dilation sum collapses by \(\sum_{d\mid n}\mu(d)=1_{n=1}\), leaving the
original reciprocal cone exactly. Thus neither the coupled two-dimensional
stationary map (§30) nor this gcd/Möbius reindexing shortens the interior
region. Both point to the same requirement: exploit endpoint terms or a
cancellation with a separate smoothing component.


**CRT-root description of the low Farey frontier (2026-12-07).** Section 34
of the cone audit proves a bijection
\[
F\longleftrightarrow (m,u),\qquad
u\ge2m+1,\quad m\mid u(u-1),\quad
D(F)=\frac{u(u-1)}m,
\]
where \(m=m(F)\) is the smaller parent product. For fixed \(m\), the
admissible \(u\)'s lie in exactly \(2^{\nu(m)}\) residue classes modulo
\(m\), the CRT roots of \(u(u-1)\equiv0\pmod m\). Writing \(u=r+km\)
makes the mediant height the exact quadratic
\[
D_{m,r}(k)=mk^2+(2r-1)k+\frac{r(r-1)}m.
\]
This gives a new progression-sum formulation of the low-side stationary
modes. The number of progressions up to \(P\) is
\(P\log P/\zeta(2)+O(P)\), but each progression still has an infinite
quadratic-root exponential tail; no complexity improvement is claimed
until that tail is evaluated uniformly, including near resonances.


The CRT progression audit has one further qualification: the stationary lower-endpoint condition depends on the root representative. In the common (4/9) portion of the stationary frequency interval the complete CRT product applies; the remaining (5/9) is a partial-idempotent fringe (§38 of the cone audit). This fringe is still only (m^{o(1)}) roots per mode, but it must not be silently replaced by the complete product. The modewise near-square enumeration remains (N^{2/5+o(1)}) at (P=N^{1/5}) for fixed dilation, so an aggregate evaluator is still necessary.


### 9.1 Exact divisor regrouping of the finite central saddle

The new §39 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) proves that, for the finite positive-ℓ block (R=g^2bc\le M=N^{7/19+o(1)}), the localized first-Poisson saddle lies on the constant plateau of ω_A exactly when (c>b). The localized integral is then a function of (R) alone, and the complete multiplicity is ((\tau(R)-\mathbf1_{R\text{ square}})/2). This bypasses the CRT partial-root fringe of §38 for the central saddle germ, but not for the nonstationary cutoff-edge complement. The resulting one-dimensional τ-weighted oscillatory sum and that edge complement are now the two explicit finite-block obligations.


### 9.2 Gcd/harmonic cancellation in the divisor-weighted saddle

Section 40 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) now gives a direct hyperbola/B-process derivation of the incomplete reciprocal cone from the grouped τ-weighted saddle. After reducing the dual frequency and divisor by their gcd, the dilation contributes (H_{\lfloor\sqrt{N-1}/u\rfloor}). Möbius inversion removes coprimality, and the exact identity
\[
\sum_{d\le B}\frac{\mu(d)}d H_{\lfloor B/d\rfloor}=1
\]
cancels the harmonic factor. This yields the unrestricted rational cone (40.9). It avoids factoring the resonant integers, but it does not evaluate the cone faster: summing either coordinate returns truncated dilogarithms or reciprocal Weyl sums. The next algorithmic problem is therefore the aggregate evaluation of that cone, not the original τ-weighted sum.


### 9.3 Exact stationary self-duality of the Möbius cone

Section 41 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) applies Poisson in the numerator of (40.9). For (P_0\le bn\le M_0), the saddle is (x=\sqrt{Nb/n}); it lies on the cutoff plateau exactly for (b<n), and is uniformly separated from the cutoff edge by \(\gg\sqrt{N/M_0}\). The stationary amplitude is \(N^{3/4}/(\sqrt2(bn)^{5/4})\). After the external \(2\sqrt2\), the number of pairs \(b<n\) with product (R) gives \(\tau(R)-\mathbf1_{R\text{ square}}\); the original hyperbola square diagonal restores the full \(\tau(R)\). Thus the second stationary B-process returns the original shell exactly at main-term level. It is a self-duality obstruction, not a complexity improvement. The last numerator row costs only \(O(\sqrt{M_0})\); cutoff-diagonal and nonstationary remainders remain separate.


### 9.4 Primitive-fraction form and the small-numerator batch problem

Section 42 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) reduces the rational cone by (g=(a,b)), (a=gq,b=gp). The exact result is a weighted Farey sum with ((p,q)=1), denominator (q\le\sqrt N), and reduced numerator (p\le\sqrt M=N^{7/38+o(1)}). The (p=1) boundary is a weighted reciprocal Weyl sum over (q\asymp[N^{6/19},N^{2/5}]); the other (O(\sqrt M)) numerator layers need a shared/batched evaluator. Complete Dedekind reciprocity does not apply directly because the p-range is a short initial interval, not a complete residue system.


### 9.5 Higher-Riesz-order check

Section 43 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) tests computing a higher Riesz mean and differencing back to (\mathcal R_1). For order (\ell), the B-process amplitude becomes (q^\ell/d^{\ell+1}); after gcd/Möbius cancellation and reducing the slope to (q/p), the primitive weight is ((q/p)^\ell/p). Thus higher Riesz order changes the ratio profile but does not give stronger than (1/p) decay in the reduced numerator. Simple absolute truncation of (p\ge2) therefore does not improve with order. Any benefit must come from a different phase cancellation or batch evaluator.


### 9.6 Mandatory square-endpoint matching in the two-stage B-process

Section 45 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) identifies a missing boundary lemma in §41. For the diagonal (b=n), the second-transform saddle is at (x=\sqrt N), only (O(1)) from the cutoff, while its Gaussian width is at least (N^{3/19+o(1)}). Its half-saddle is of the same size and phase as the explicit hyperbola square diagonal. This does not prove a double count: the first transform's strict (m>d) endpoint correction may cancel or match it. But the two boundary conventions must be computed together before the stationary self-duality can be treated as a complete identity. The family has only (O(\sqrt M)) terms, so this is a concrete finite audit target.


### 9.7 Exact square-diagonal cancellation at the first Poisson endpoint

Section 46 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) shows that the strict hyperbola sum (m>d) has a (-f_d(d)/2) half-line Poisson endpoint. After the outer factor (2N^{3/4}d^{-5/4}), this is exactly (-S_{\rm sq}), canceling the explicit square diagonal in the hyperbola identity. Therefore §41's separate restoration of that diagonal is not justified as written. The candidate missing square coefficient must instead be matched to the second-transform (b=n) half-saddle, with the first-transform near-(q=\sqrt N) Fresnel transition included. The two boundary profiles must be compared under one common cutoff convention.


### 9.8 Direct Li-table transfer: finite high cone solved, tail not solved

Section 47 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) specializes Li's Sections 4–6 to the high-slope rows (b\ge q_0a), (q_0=N^{1/5}). The extra ((a/B)^2\le q_0^{-2}) factor restricts the fourth Taylor residue set; with (K=X^{1/7}), Li's actual FFT moment tables evaluate a finite product shell at \(\widetilde O(X^{6/7})\), and the curvature/admissibility conditions hold through (M=N^{7/19}). Thus the finite high cone costs \(M^{6/7}), without using Hiary. The transfer stops at the infinite point-kink tail: Li's (W(m)) decays Gevrey in (L\sqrt m), while our high-side factor is (-1+o(1)), so Li's (M=N/H^2\) truncation is unavailable. The tail B-process returns the reciprocal cone; table plus modewise tail balances at (6/19), not (4/15).


### 9.9 Sanity audit of the apparent (6/19) improvement

Section 48 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) records the scope checks. The high-cone slope cut (b\ge q_0a) is not yet identified with the complement of the low Farey cutoff (m(F)\le P_H). The returned complete reciprocal block is an (O(K_0))-cost partial first Riesz primitive with (K_0=\sqrt{N/M}), but this is not yet the same formula as the existing compact-bump local correction. Retuning the current bump to (H=K_0=N^{6/19}) would change (P_H=N/H^2) to (N^{7/19}) and worsen the present low-fallback envelope to (N^{20/57}). The finite Li table additionally needs a proof that only occupied fourth-coordinate FFT slices can be built at cost (K^6|\mathcal Q_4|), and a final absolute error allocation below (1/2). Finally, (e(-Np/q)) is a smooth rational phase, not a Kloosterman phase; the hard key-count problem is the joint Farey/coprimality/weight structure. Therefore (6/19) is not presently an end-to-end first-Riesz algorithm.


### 9.10 High-cone-only audit of Li's method and the reciprocal tail

The new §49 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) confirms that the finite high-product cone really does fit Li's Section 5 selected-fourth-slice FFT construction: Li's Lemma 10 explicitly gives cost (\widetilde O(K^6|\mathcal Q_4|)) for a selected set of fourth residues. The high-slope factor (q_0^{-2}) makes (K=X^{1/7}) admissible with (\widetilde O(X^{6/7})) shell cost. The analytic multiplier (R^{-5/4}(\widehat\rho(\sqrt{R/P})-1)) is bounded on the same Bernstein ellipse because (K/\sqrt{Pq_0}=o(1)).

For the reciprocal tail, (e(-Np/q)) is a smooth rational phase, not a Kloosterman phase. But in a denominator block its quadratic coefficient is (\alpha_2=-NpK^2/B^3); on the top q-band, the rounded (q_2\bmod K^2) already assumes (\asymp\min(N^{7/38},K^2N^{-6/19})) distinct values as the short numerator varies. Li's FFT costs (K) per ((q_2,q_3,q_4)) slice, while the cone has (N^{13/19}/K) block queries. The straightforward one-dimensional Li table therefore balances at (N^{33/76+o(1)}), not (4/15). This is an architecture obstruction, not a general lower bound; a successful tail method must share keys across numerator rows or batch the Farey slopes in two dimensions.


### 9.11 Cubic-table improvement for the finite high cone

Section 50 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) lowers the Li table degree from four to three on the high-slope cone (b\ge q_0a). The cubic Taylor coordinate occupies (O(1+C_3K^3)) values with (C_3=\sqrt N/(Xq_0^{3/2})\le1); the quartic remainder and the cubic curvature ratio are both power-small at (K=(X/C_3)^{1/7}). The cubic FFT table costs \(\widetilde O(K^3+C_3K^6)), balanced with (X/K) block queries. Summing shells through (M=N^{7/19}) gives finite high-cone cost (N^{194/665+o(1)}\approx N^{0.29173}), improving the quartic (N^{6/19}) specialization. This remains a finite-cone subroutine; the undamped reciprocal tail is not addressed.


### 9.12 Two-scale smoothing candidate below Li

Section 51 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) uses the exact compact-Gevrey smoothing identity for the first Riesz mean, rather than Fourier-transforming the unsmoothed kink minus its mollification. The local correction costs \(H N^{o(1)}\) expected time by factoring its \(O(H)\) nearby integers; the averaged order-two Voronoï term has a Gevrey-decaying dual weight and truncates at \(M=N/H^2\operatorname{polylog}N\). Keep the spatial high-cone boundary \(q_0=N^{1/5}\) fixed by \(X=N^{2/5}\), independently of the smoothing width. The cubic Li table then costs \(N^{1/35}M^{5/7}\). Balancing with \(H\) gives
\[
H=N^{26/85},\quad M=N^{33/85},\quad T=N^{26/85+o(1)}.
\]
Since \(4/15<26/85<9/28\), this is the first plausible end-to-end first-Riesz architecture below Li. It is not yet a theorem: the exact cone partition of the smoothed order-two Voronoï sum, cubic selected-key FFT/precision ledger, and final rounding remain.

### 9.13 Direct tensor-table experiment rejected

Section 52 of the cone audit tests a bivariate Li table for \(e(-Np/q)\) on the top high-cone denominator band. The first mixed Taylor key is \(q_{11}\bmod LK\), giving \(\asymp LK\) slices, and each slice needs an \(L\times K\) two-dimensional Fourier table. The preprocessing is therefore \((LK)^2\), against \(N^{13/19}/(LK)\) block queries; balance is \(N^{26/57}\), not useful. A successful joint method must exploit the bilinear Fourier kernel structurally rather than tensor Li's one-dimensional tables.


### 9.14 Higher Riesz means: exact lift, no automatic exponent gain

Section 53 of the [positive-quadrant audit](4-15_positive_quadrant_riesz_cone_audit.md) studies the exact binomial means \(S_k(N)=\\sum_{n\\le N}\\binom{N-n}{k}d(n)\). They satisfy \(R_1(N)=\\Delta^{k-1}S_k(N+1)\); in particular \(R_1(N)=S_2(N+2)-S_2(N+1)\). For \(k=2\), an explicit signed Gevrey bump with moments 1 through 4 equal to zero preserves the quadratic kernel below the transition, so the local correction is still only \(H+O(1)\) divisor values. The order-\(k\) dual amplitude gains \( (N/m)^{(k-1)/2}\), but the \(k-1\) finite differences multiply it by the inverse factor \((m/N)^{(k-1)/2}\). Thus the target's high-frequency symbol returns to \(N^{3/4}m^{-5/4}\). For fixed \(k\), the same cubic Li table/local-correction balance remains \(26/85\); increasing Riesz order alone does not improve the exponent. A faster method would need joint cancellation across neighboring Riesz values before their high-frequency sums are evaluated, or a local correction faster than \(H\).
