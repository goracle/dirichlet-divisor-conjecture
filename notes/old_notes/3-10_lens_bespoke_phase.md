# A bespoke attack on the lens dual: product rank one, Farey fractions, and a degenerate B-process

**Status (2026-12-09): exploratory research note.** This records exact structural identities and a candidate transformation of the widened lens dual. It does not prove the R2 cut-cell identity, does not establish a faster evaluator, and does not supersede the conditional Li-table costs in notes/old_notes/3-10_lens_partition.md. The point is to stop treating the new terms as a generic two-variable cubic phase: they have more arithmetic structure.

## 1. The hypothetical balanced dual block

The R2 proposal says that the lens high part should be represented on the dual side by factor pairs outside the old unbalanced cone. After symmetrizing and sorting the factors, the new region is
\[
\mathcal B_Q(P,M)=
\{(n,k)\in\mathbb N^2:
P<nk\le M,\quad 1\le n\le k\le Qn\}.
\]
The other orientation is its transpose. The interior summand inherited from (3.4), in complex notation, is
\[
\frac{N^{3/4}}{\sqrt2\,(nk)^{5/4}}\,
W_L(nk)\,
e\!\left(2\sqrt{Nnk}+\frac18\right),
\qquad
W_L(m)=
\left(\frac{\sin(\pi h\sqrt{m/N})}
{\pi h\sqrt{m/N}}\right)^r.
\tag{1.1}
\]
All dependence on the pair (n,k) is through its product m=nk. The ratio restriction only changes the multiplicity of a given product.

For an unordered factor pair, define
\[
d_Q^+(m)=
\#\{d\mid m:\sqrt{m/Q}\le d\le\sqrt m\}.
\]
The exact ordered multiplicity is
\[
d_Q(m)=
\#\{d\mid m:m/Q\le d^2\le mQ\}
=2d_Q^+(m)-\mathbf 1_{m=\square}.
\tag{1.2}
\]
Consequently the whole balanced dual sum, before any approximation, can be regrouped exactly as
\[
\boxed{
\mathcal D_{\rm bal}
=
\frac{N^{3/4}}{\sqrt2}
\sum_{P<m\le M}
d_Q(m)m^{-5/4}W_L(m)
e\!\left(2\sqrt{Nm}+\frac18\right).
}
\tag{1.3}
\]
This is a one-dimensional oscillatory sum with a ratio-truncated divisor coefficient. It is not a generic two-dimensional sum. The obstacle has moved into the arithmetic coefficient d_Q(m), not disappeared.

A useful identity for comparison with the old B-process cone is
\[
d_Q(m)=\tau(m)-
2\#\{d\mid m:d<\sqrt{m/Q}\}
\]
with the square-boundary convention handled separately. Thus the balanced coefficient is the full divisor count with the extreme unbalanced factors removed. This identity may help align the S-side and lens-side ledgers, but it is not itself the missing cut-cell identity.

## 2. The phase is exactly rank one

Set
\[
\phi(n,k)=2\sqrt{Nnk}.
\]
Its Hessian is
\[
\nabla^2\phi=
\frac{\sqrt N}{2}
\begin{pmatrix}
-\sqrt{k}\,n^{-3/2} & (nk)^{-1/2}\\
(nk)^{-1/2} &-\sqrt n\,k^{-3/2}
\end{pmatrix},
\qquad
\det\nabla^2\phi=0.
\tag{2.1}
\]
The null direction is radial: \(\nabla^2\phi\,(n,k)^T=0\). This is forced by homogeneity,
\(\phi(\lambda n,\lambda k)=\lambda\phi(n,k)\).

There is an exact product-ratio normal form. Put
\[
u=\sqrt{nk},\qquad v=\sqrt{k/n};
\quad n=u/v,\quad k=uv.
\]
Then
\[
dn\,dk=\frac{2u}{v}\,du\,dv,\qquad
\phi=2\sqrt N\,u,\qquad
1\le k/n\le Q\iff 1\le v\le\sqrt Q.
\tag{2.2}
\]
The continuous amplitude in (1.1) depends only on u, and the phase is linear in u. The only nontrivial coupling left is the fact that the integer lattice in (n,k) becomes a curved set of rational points in (u,v).

**Interpretation.** A generic polynomial-block table regards the coefficients of t,t²,t³,... as independent coordinates. Here they come from the single product nk, and the Hessian has rank one. Any bespoke evaluator should preserve this structure rather than pay for a full Cartesian coefficient table by default.

## 3. A one-dimensional Poisson transform gives a rational phase

This is a formal stationary-phase calculation on a smoothly tapered interior block. It is not yet an error theorem.

Fix n and apply Poisson summation in k. For a dual integer ell>0, the phase is
\[
\psi_{n,\ell}(x)=2\sqrt{Nnx}-\ell x.
\]
Its stationary point and curvature are
\[
x_0=\frac{Nn}{\ell^2},\qquad
\psi_{n,\ell}(x_0)=\frac{Nn}{\ell},\qquad
\psi''_{n,\ell}(x_0)=-\frac{\ell^3}{2Nn}.
\tag{3.1}
\]
The stationary-phase factor is
\[
e(-1/8)\,|\psi''(x_0)|^{-1/2}
=e(-1/8)\frac{\sqrt{2Nn}}{\ell^{3/2}}.
\]
It cancels the +1/8 already present in (1.1). The amplitude also simplifies exactly:
\[
\frac{N^{3/4}}{\sqrt2}
\left(\frac{Nn^2}{\ell^2}\right)^{-5/4}
\frac{\sqrt{2Nn}}{\ell^{3/2}}
=\frac{\ell}{n^2}.
\tag{3.2}
\]
Thus the leading interior transform is
\[
\boxed{
\sum_{\ell}\sum_n
\frac{\ell}{n^2}
W_L\!\left(\frac{Nn^2}{\ell^2}\right)
e\!\left(\frac{Nn}{\ell}\right).
}
\tag{3.3}
\]
There is no remaining square-root phase: it has become a rational additive character.

The stationary point lies in the sorted balanced domain precisely when
\[
\boxed{
\sqrt{N/Q}\le\ell\le\sqrt N,\qquad
\ell\sqrt{P/N}<n\le\ell\sqrt{M/N}.
}
\tag{3.4}
\]
For the current balance P=Q=N^(4/15), M=N^(2/5+o(1)),
\[
N^{11/30}\lesssim\ell\lesssim N^{1/2},
\qquad
N^{-11/30}\lesssim n/\ell\lesssim N^{-3/10+o(1)}.
\tag{3.5}
\]
Writing t=n/ell, (3.3) becomes
\[
\boxed{
\sum_{\ell\asymp[N^{11/30},N^{1/2}]}
\frac1\ell
\sum_{t_0\ell<n\le t_1\ell}
G(n/\ell)e(Nn/\ell),
\quad
G(t)=t^{-2}W_L(Nt^2),
}
\tag{3.6}
\]
with t0=N^(-11/30), t1=N^(-3/10+o(1)).

This transform is structurally attractive but is **not automatically a speedup**: the raw (ell,n) lattice has about N^(7/10+o(1)) points. Its value is that it exposes an arithmetic rational-phase structure which may admit a non-naive compression. The stationary approximation, nonstationary ell, transition regions, and all four moving endpoints still need separate estimates.

## 4. Exact Farey/gcd regrouping of the rational-phase form

Expression (3.6) is a sum over rational samples t=n/ell. Write
\[
n=gu,\qquad \ell=gv,\qquad (u,v)=1.
\]
Then n/ell=u/v, and ell^(-1)=(gv)^(-1). Define
\[
H_v=\sum_{\substack{g\ge1\\ \ell_0\le gv\le\ell_1}}\frac1g,
\qquad
\ell_0=\lceil\sqrt{N/Q}\rceil,\quad
\ell_1=\lfloor\sqrt N\rfloor.
\]
The regrouping is exact:
\[
\boxed{
(3.6)=
\sum_{v\le\ell_1}\frac{H_v}{v}
\sum_{\substack{u\ge1\\(u,v)=1\\t_0<u/v\le t_1}}
G(u/v)e(Nu/v).
}
\tag{4.1}
\]
So the candidate problem is a weighted exponential sum over Farey fractions in a short interval adjacent to zero.

Coprimality can be removed by Möbius inversion. Writing v=dq, u=dr gives
\[
(4.1)=
\sum_{q\le\ell_1}\frac{C(q)}q
\sum_{t_0<r/q\le t_1}
G(r/q)e(Nr/q),
\quad
C(q)=\sum_{d\le\ell_1/q}\frac{\mu(d)}d H_{dq}.
\tag{4.2}
\]
For fixed q, the inner phase is a geometric progression in r; with the smooth weight G(r/q), it can be treated by discrete summation by parts or a short Euler expansion. The remaining challenge is the outer q-sum and the arithmetic coefficient C(q). The naive count in (4.2) is still too large, so a successful proof needs a genuine Farey/reciprocity/Dirichlet-series compression, not just Möbius inversion.

This is a concrete place to search for a bespoke algorithm:
- exploit that the character is e(Nr/q), whose modulus is q and whose numerator is the fixed integer N;
- exploit the short numerator range r/q in [N^(-11/30),N^(-3/10)];
- aggregate the Möbius-weight C(q) by divisor/floor-quotient structure;
- identify whether complete or incomplete Ramanujan sums, Estermann zeta functions, or a reciprocity formula can replace an O(sqrt(N)) denominator loop.

No cancellation estimate or complexity bound is asserted here.

## 5. A second view: the two-dimensional Fourier transform is conormal to rs=N

In the coordinates (2.2), the Fourier transform at integer frequencies (r,s) has phase
\[
u\left(2\sqrt N-rv-\frac{s}{v}\right).
\tag{5.1}
\]
For fixed v, the u-integral is the one-dimensional Fourier transform of the radial amplitude at frequency
\[
2\sqrt N-rv-s/v.
\]
The function rv+s/v has minimum 2sqrt(rs), attained at v=sqrt(s/r). Hence the transformed mass is concentrated near the divisor hyperbola
\[
rs\approx N,
\]
with a width determined by the radial support length u in [sqrt(P),sqrt(M)]. At a dyadic product scale X, the natural frequency-product window is heuristically
\[
|rs-N|\lesssim \frac{\sqrt N}{\sqrt X}.
\tag{5.2}
\]
The exact stationary set is rs=N, while nearby integer products form the transition layer.

This suggests a second bespoke route: use a rank-one two-dimensional Poisson transform and then evaluate the short product strip around rs=N by divisor-interval methods. It must be checked whether the strip's lattice-point count and transform weights actually beat the current block costs. Do not assume that the strip is sparse merely because its width is o(N).

## 6. What not to assume

1. The balanced dual formula itself is conditional on the missing exact lens-cut-cell to dual identity (R2). The algebra above only reorganizes the proposed dual sum.
2. The fixed-B ray relation in notes/old_notes/q1_q2_scripts/keycount2.py is real, but out_keycount.txt shows that the old restricted-cone (q1,q2) table nearly fills its K^3 grid. A lower-dimensional coefficient family does not automatically imply fewer discrete keys. Any curve-table proposal must prove a key-count bound, not just point out a parameterization.
3. The sequential Poisson transform (3.3) expands the raw number of terms to roughly N^(7/10). It is only useful if the rational/Farey sum is compressed substantially.
4. A numerical m_max about 0.08 N^(1/3) among branching lens nodes is not a theorem bounding all cut-cell contributions or all dual products.

## 7. The actual research target and AI handoff

The next mathematical target is not "re-run the cubic block estimate with a wider cone." It is:

> Starting from the balanced product sum (1.3), use its product-only amplitude and rank-one phase to derive an exact or rigorously controlled transform whose arithmetic core is cheaper than the generic Li table. Decide whether the Farey sum (4.1)/(4.2), the conormal product strip (5.2), or a compressed curve-table is the best route. Prove a cost exponent, or identify a precise obstruction.

The handoff should require the receiving model to:
- independently verify every constant and exponent in (3.1)-(3.6);
- distinguish the exact product/gcd regroupings from stationary-phase approximations;
- price all boundary, nonstationary, and smoothing-transition terms;
- test the arithmetic Farey compression against exact small/moderate-N data;
- compare with the conditional 39/110, 9/28, and degree-five lens-cap estimates in notes/old_notes/3-10_lens_partition.md;
- either produce a complete N^(3/10+o(1)) evaluator under a stated cut-cell identity, or give a rigorous obstruction within the proposed algorithm families.

### Copy/paste handoff prompt

You are auditing goracle/dirichlet-divisor-conjecture, especially notes/old_notes/3-10_lens_partition.md and this note. Do not formalize Lean yet. The lens recursion has branching nodes with smaller product above P=N^(4/15), so the old low-forest charge does not cover the full lens. R2 proposes moving that high part to a balanced dual region.

The proposed dual summand is
\[
\frac{N^{3/4}}{\sqrt2(nk)^{5/4}}W_L(nk)e(2\sqrt{Nnk}+1/8),
\quad P<nk\le M,\quad Q^{-1}\le k/n\le Q.
\]
Its amplitude depends only on m=nk, giving the exact divisor-coefficient form (1.3). Its phase has rank-one Hessian determinant zero. A one-variable Poisson transform in k, at fixed n, has stationary point k0=Nn/ell^2; the +pi/4 shift cancels the stationary Gaussian -pi/4, and the main term becomes
\[
\frac{\ell}{n^2}W_L(Nn^2/\ell^2)e(Nn/\ell),
\quad \sqrt{N/Q}\le\ell\le\sqrt N,\quad
\ell\sqrt{P/N}<n\le\ell\sqrt{M/N}.
\]
This is the rational/Farey form (3.6), with the exact gcd regrouping (4.1).

Develop a bespoke algorithm for this structure. In particular investigate:
1. Can (4.1) or its Möbius form (4.2) be compressed using Farey fractions, incomplete Ramanujan sums, Estermann zeta functions, reciprocity, floor-quotient grouping, or a fast divisor transform?
2. Does rank-one 2D Poisson give a more efficient transform concentrated near rs=N, and can the short product strip be evaluated faster than enumerating it?
3. Can the coefficient curve alpha_j=c_j A rho^j be tabulated by its actual arithmetic key set with a provable saving over the full Li tensor table?
4. What is the best rigorously justified exponent, including endpoints and precision? Do not infer a speedup from a formal stationary point or a numerical fit.

Keep the exact R2 cell-to-frequency identity separate: it is not yet proved. Return a concise theorem candidate, complete cost accounting, and the first lemma that should be proved or falsified.