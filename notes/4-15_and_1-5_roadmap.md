# Roadmap: from the proved \(1/3\) and \(9/28\) methods to \(4/15\) and \(1/5\)

## 0. Scope and status

This note is a research roadmap for the next complexity improvements. It is **not** a claim that either new exponent has been proved.

A companion [proof ledger](4-15_proof_ledger.md) now proves several supporting lemmas and repairs an endpoint defect in Work Package A. Those proofs do not yet close either end-to-end complexity theorem.

The existing results are the baseline:

- The weighted Sladkey evaluator has an exact connection to the first-Riesz/divisor-pair target and a proved \(\Theta(N^{1/3}\log N)\) operation count.
- The Li-style smoothed/dual method gives the already-established \(N^{9/28+o(1)}\) route.
- The current formalization contains substantial infrastructure for weighted Sladkey recursion, Farey geometry, smoothing, Fourier transforms, Chebyshev approximation, quadrature, dual truncation, and cost ledgers.
- The Gaussian/first-Riesz bridge in \`heat_kernel_riesz_bridge.md\` and \`Gaussian.lean\` is an exact analytic interface. It is not, by itself, a faster evaluator.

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

The fallback estimate to aim for is
\[
T_{\rm low}
 \ll N^{1/6}
       \sum_{ab\le P_*}\frac1{\sqrt{ab}}.
\]
The elementary divisor-hyperbola estimate gives
\[
\begin{aligned}
\sum_{ab\le P_*}(ab)^{-1/2}
&=\sum_{a\le P_*}a^{-1/2}
       \sum_{b\le P_*/a}b^{-1/2}\\
&\ll \sqrt{P_*}\sum_{a\le P_*}\frac1a
 \ll \sqrt{P_*}\log(2P_*).
\end{aligned}
\]
Consequently
\[
T_{\rm low}
 \ll N^{1/6}\sqrt{P_*}\log(2P_*)
 =\frac{N^{2/3}}{J}\log(2P_*).
\]
At \(J=N^{2/5}\),
\[
\boxed{T_{\rm low}\ll N^{4/15}\log N.}
\]

This is the conservative route to \(4/15\). The exact task is to prove that the *actual low-product fallback work in the paired algorithm* is bounded by this weighted divisor-pair sum. The estimate must not be applied to all possible \((a,b)\) pairs unless the recursion-to-pair injection and the restriction \(ab\le P_*\) have been proved.

### 1.2 Candidate high-product/dual cost

The proposed high-side estimate is
\[
\boxed{T_{\rm high}\stackrel{?}{\ll}
       \frac{N}{J^2}\,\operatorname{polylog}N.}
\]
At \(J=N^{2/5}\), this becomes
\[
\boxed{T_{\rm high}\stackrel{?}{\ll}
       N^{1/5}\operatorname{polylog}N.}
\]

The mode-count heuristic behind this is developed in §6. It is not yet a theorem: low dual frequencies, zero modes, endpoint terms, finite-cell clipping, and uniform stationary-phase errors all have to be controlled.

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
| Conservative low side | \(N^{2/3}J^{-1}\operatorname{polylog}N\) | \(N^{4/15}\operatorname{polylog}N\) | Candidate bound; must be localized to the actual paired fallback |
| Paired-frontier low side | \((N/J^2)\operatorname{polylog}N\) | \(N^{1/5}\operatorname{polylog}N\) | Conjectural improvement |
| High-side dual sum | \((N/J^2)\operatorname{polylog}N\) | \(N^{1/5}\operatorname{polylog}N\) | Main analytic/computational open problem |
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

## 5. Work package D: high-product Gaussian/Fourier dual

The high-product side should first be checked against the global product-only correction \(\mathcal P_J(N)=\sum_{x,y\geq1}\Psi_J(N-xy)\). If the paired Riesz identity gives this correction exactly (up to an explicitly controlled remainder), the root-half hyperbola reduction in §2.3 of the [proof ledger](4-15_proof_ledger.md) bypasses finite Farey-cell clipping and converts the positive \(y\)-sums to complete integer lines. If the actual correction retains node-dependent boundaries, the finite-node formulas from B remain necessary.

For the correction kernel \(\Psi_J\) used in the paired-window derivation, fix the Fourier convention
\[
\widehat f(\xi)=\int_{\mathbb R}f(s)e^{-2\pi i\xi s}\,ds.
\]
The claimed distributional identity is
\[
\Psi_J''(s)
=2\pi^2\delta_0
-\frac{2\pi^{5/2}}{J}e^{-\pi^2s^2/J^2}.
\]
Its Fourier transform is
\[
\boxed{
\widehat{\Psi_J}(\xi)
=\frac{e^{-J^2\xi^2}-1}{2\xi^2},\qquad \xi\ne0,
}
\]
with continuous zero-frequency value
\[
\widehat{\Psi_J}(0)=-\frac{J^2}{2}.
\]
The explicit definition
\[
\Psi_J(s)=\pi^2|s|\operatorname{erfc}\!\left(\frac{\pi|s|}{J}\right)
-J\sqrt\pi\,e^{-\pi^2s^2/J^2}
\]
and the complete proof of the transform, including \(\xi=0\), are now in §2.1 of the [proof ledger](4-15_proof_ledger.md). In particular, the two summands

### 5.1 What is now proved about the Fourier-side count

For the product-only kernel \(\mathcal P_J(N)\), §2.3 of the [proof ledger](4-15_proof_ledger.md) proves the complete-line reduction with an explicit tail error. It also proves that the global root-half cutoff has \(x\leq A=\lfloor\sqrt{N+W}\rfloor\), so \(X\ll\sqrt N\) on every dyadic block. The kernel transform splits exactly into:
- the zero mode \(-J^2/(2x)\);
- the undamped Bernoulli term \(-\pi^2xB_2(\{N/x\})\);
- the Gaussian-damped modes \(x e^{-J^2k^2/x^2}e(-kN/x)/(2k^2)\).

The Gaussian tail can be cut off at \(K_X\asymp (X/J)\sqrt{\log N}\) with an arbitrarily large fixed negative-power error. For each retained positive mode \(k\), the stationary dual integers for phase \(kN/x-\ell x\) lie in an interval of length \(3kN/(4X^2)\). Thus, after summing over modes and dyadic blocks, the **number of stationary Gaussian dual terms** is
\[
O\!\left(N^{1/5}(\log N)^2\right)
\]
when \(J=N^{2/5}\). This is a proved frequency count for the product-kernel formula, not yet a bound on the cost of evaluating every transformed integral.

The Gaussian cutoff and the small-\(x\) negligible range are accounted for in §2.5 of the proof ledger. The undamped algebraic term is exactly
\[
-\pi^2\sum_{x\leq A}xB_2(\{N/x\})
=-\frac12\sum_{a\ne0}\frac1{a^2}W_a(N;A),
\qquad
W_a(N;A)=\sum_{x\leq A}x\,e(-aN/x).
\]
The proof ledger shows that this equals an elementary harmonic expression plus \(2\pi^2\mathcal R_A(N)\), where \(\mathcal R_A(N)\) is the partial first Riesz mean with \(x\leq A\). For the chosen \(W=\lceil2J\sqrt{\log N}\rceil\), \(A=\lfloor\sqrt{N+W}\rfloor\) differs from \(\lfloor\sqrt{N-1}\rfloor\) by at most one for sufficiently large \(N\). Thus \(\mathcal R_A(N)\) is exactly the existing root-half first Riesz target at \(N-1\), plus at most one explicit column. This identifies the algebraic term with the existing Sladkey object; it does **not** yet make it cheaper than \(N^{1/3}\log N\). A \(4/15\) proof still needs the paired decomposition to cancel this baseline term, or a genuinely faster paired-difference evaluator.

The remaining high-side obligations are: (i) prove that the actual paired Riesz correction equals \(\mathcal P_J(N)\) plus a separately bounded remainder; (ii) evaluate the algebraic reciprocal-Weyl term within the available budget or prove that it cancels against another exact term in the paired decomposition; and (iii) give a uniform B-process theorem for the Gaussian modes, including nonstationary tails, stationary-phase remainders, and certified per-integral evaluation.

### 5.2 Required analytic and algorithmic lemmas

1. Prove the exact identity between the paired Riesz correction and \(\mathcal P_J(N)\), including every discrete endpoint and any residual term.
2. Resolve the algebraic Bernoulli component, equivalently the weighted reciprocal Weyl sum \(\sum_{a\ne0}a^{-2}W_a(N;A)\), by a reciprocity formula, an exact compressed evaluator, or a proved cancellation with another term.
3. Prove a uniform weighted B-process for the Gaussian modes, including amplitude derivatives, stationary-phase remainders, and nonstationary tails.
4. Sum its operation count over the retained \(k\) and dyadic \(X\), using the \(O(N^{1/5}\log^2N)\) stationary-frequency count already proved.
5. Use the existing Fourier/Chebyshev/quadrature infrastructure to evaluate transformed amplitudes with a rigorous total error and bit-cost ledger.
6. If the paired correction is not globally product-only, return to the exact finite-cell endpoints \(L(x),U(x)\) from B and prove the clipping corrections separately.

**Deliverable D:** an end-to-end high-side theorem with a proved \((N/J^2)\operatorname{polylog}N\) operation bound, including low modes and all endpoint contributions.

---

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

Set \(J=N^{2/5}\), \(P_*=N/J^2=N^{1/5}\). The desired theorem has the form
\[
\boxed{T(N)\ll_\varepsilon N^{4/15+\varepsilon}
       \quad\text{for every }\varepsilon>0.}
\]

It follows once all of the following are proved:

- the paired decomposition is exact;
- shared recursion traversal and preprocessing cost at most \(N^{4/15+o(1)}\);
- the localized low-side fallback satisfies
  \[
  T_{\rm low}\ll N^{1/6}\sqrt{P_*}\operatorname{polylog}N;
  \]
- the high-side dual sum satisfies
  \[
  T_{\rm high}\ll (N/J^2)\operatorname{polylog}N;
  \]
- corrections and certified numerical work fit the same total budget;
- the output error is small enough for exact rounding.

The low-side estimate is the conservative path. The high-side theorem and the shared-traversal theorem remain indispensable.

### 7.2 The \(1/5\) theorem

Under the same \(J,P_*\), the stronger target is
\[
\boxed{T(N)\ll_\varepsilon N^{1/5+\varepsilon}
       \quad\text{for every }\varepsilon>0.}
\]

In addition to the high-side and end-to-end obligations above, prove:

- the paired terminal frontier is a prefix-antichain;
- it injects into product pairs \(ab\le P_*\);
- each injected column is evaluated in polylogarithmic arithmetic/bit cost;
- shared traversal, root generation, and transition corrections also fit \(P_*\operatorname{polylog}N\).

Then
\[
T_{\rm low}^{\rm pair}
 \ll P_*\operatorname{polylog}N
 =N^{1/5}\operatorname{polylog}N,
\]
which matches the high side.

The \(1/5\) theorem is therefore not obtained merely by improving the high-side B-process. It requires the stronger paired-frontier compression on the low side as well.

---

## 8. Recommended order of attack

The order matters: prove the exact combinatorial geometry before spending time optimizing quadrature constants.

1. **Freeze notation and definitions.** State the exact paired target, \(\Psi_J\), integer endpoints, Farey conventions, and cost model in one note.
2. **Prove complete-sector reciprocity (A).** This is an isolated exact identity and tests the ceiling/residue argument.
3. **Prove finite-node reciprocity and weighted columns (B).** This bridges the exact identity to the actual recursion nodes.
4. **Prove paired displacement and strip transitions (C.1–C.4).** This identifies exactly which parts of the two recursions are common.
5. **Close the \(4/15\) low-side accounting first.** Use the existing fallback estimates; do not make the antichain theorem a prerequisite for this milestone.
6. **Prove the paired-frontier theorem.** This is the decisive additional step for \(1/5\).
7. **Analyze the high-side Fourier transform and low modes (D).** Do not count modes until the zero/low-frequency and endpoint ranges have explicit treatments.
8. **Attach the polynomial-moment evaluator and certified kernel approximation (E).**
9. **Close the shared traversal and bit-cost ledgers.** Check that no \(N^{1/3}\), \(N^{9/28}\), \(N^{2/5}\), or \(X/J\) overhead remains hidden in a preprocessing step.
10. **State the \(4/15\) theorem, then the \(1/5\) strengthening.** Keep their hypotheses and proof dependencies separate.

## 9. Immediate next mathematical questions

These are the first concrete questions to settle during the research session:

1. In A, what are the exact half-open residue and endpoint conventions that make the ceiling identity match the original upper-arm count with no correction term?
2. In B, what is the precise quadratic form \(Q(t,s)\) appearing in the current node's paired product window, and do all actual node rectangles map to a single contiguous \(x\)-projection?
3. In C, does the existing spine-index injection apply to the *symmetric difference frontier* after both recursions are paired, or only to one recursion's prefix-antichain?
4. In D, can the \(kN/X^2<1\) modes be aggregated as an explicit zero/endpoint term, rather than charging one operation for each \(k\)?
5. What is the largest of \(T_{\rm shared}\) and \(T_{\rm corr}\) after the proposed compression? These terms must be measured before either exponent can be claimed.

The key strategic point is that the two improvements have different bottlenecks:

- \(4/15\) is primarily a **paired low/high split plus high-side dual theorem**, while retaining a conservative low-side fallback.
- \(1/5\) is a **matched low/high algorithm**: reciprocal/Fourier compression on the high side and exact paired-frontier/column compression on the low side.

The determinant-one map is the bridge between the exact integer geometry and the smooth dual analysis. The square-root boundaries should remain exact; approximation belongs in the smooth kernel, not in the lattice geometry.
