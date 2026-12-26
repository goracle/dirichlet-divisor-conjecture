# Batching the CRT-root geometry: the \((u,z,K)\) formulation

**Verdict: no-go for this geometry.** The \((u,z,K)\) formulation is exact, the fixed-\(p\)
root family has real joint structure (a \(K\)-free band, a common \(c_1\) up to poststrip,
nested \(z\)-windows), and the batch evaluator was implemented and **cross-checked against the
recursion with zero mismatches at \(N=10^{10},10^{11},10^{12}\)**. But it does not reduce the
cost:

- **Column batching saves a bounded factor only**: \((\text{cell},u)\) pairs drop to
  \((p,c_1,u)\) pairs by a factor **1.283, 1.309, 1.360** — the average number of roots per
  group, not an exponent.
- **The \(K\)-free scan is worse, by a factor \(\Theta(P)\)**: recovering the points by scanning
  the band's \(z\)-interval and testing the \(K\)-free support condition touched **5.4M, 23.1M, 95.3M**
  integers to output 39 242, 111 870, 317 293 points — ratios **138, 207, 300**, i.e.
  \(\Theta(P)\). Scanning costs \(\Theta(P^3)\) against \(\Theta(P^2)\) for the per-root
  enumeration.

**The precise obstruction.** The only \(K\)-free description of the union is the quadratic
support condition \(\operatorname{lcm}(\gcd(A,p),\gcd(B,p))=p\) (§3.3, as corrected). Its
solution set *is* the root family:
\(z\equiv Kt\) with \(K\) ranging over the odd square roots of \(1\) mod \(4p\). So
"batch the \(K\)-family" and "solve the congruence" are the same operation. Dropping the
\(K\)-labels buys a description, not a computation, and the number of geometrically selected
points is unchanged at \(\Theta(P^2)\) against the target \(P^{4/3}\).

Strongest useful theorem obtained: §3.4 (the \(h\)-point exactness of the \(z\)-window) together
with Proposition 3.2 (the root count \(2^{\omega(p)}\), proved, not counted).

No Lean written, no build run. Script:
[`correction_region_scripts/kb.c`](correction_region_scripts/kb.c); reproduce with
`gcc -O3 -march=native -o kb kb.c -lm && ./kb 1e12`.

---

## 1. Repairs to `4-15_parent_vector_scaled_geometry.md`

All three were real errors. The previous note has been corrected in place.

### 1A. The first-crossing window

**Was:** cut cells with product \(p\) \(\leftrightarrow\) \(\{k\in(\kappa_p,\kappa_p+p]:p\mid k(k+1)\}\).
This misses the positivity constraint. A positive node needs \(r=bc\ge1\), i.e. \(k=p+r>p\).

**Is:** with
\[
\kappa_p=\tfrac12\big(\sqrt{1+4pP}-1\big),\qquad T_p=\max(p,\kappa_p),
\]
the first valid representative of each CRT class is the unique \(k\) with
\[
k\in(T_p,\;T_p+p],\qquad p\mid k(k+1).
\]

*Proof.* The valid \(k\) in a class are \(k\equiv k_0\ (\mathrm{mod}\ p)\) with \(k>p\);
\(D=k(k+1)/p\) is strictly increasing in \(k>0\); and \(D>P\iff k(k+1)>pP\iff k>\kappa_p\). So
the cut representative is the least class member exceeding both bounds, i.e. exceeding \(T_p\),
and since consecutive members differ by exactly \(p\) there is exactly one in
\((T_p,T_p+p]\). \(\blacksquare\)

**When does \(k>p\) bind?** \(\kappa_p<p\iff pP<p(p+1)\iff p\ge P\). So the positivity
constraint is active exactly for \(p\in\{P,P+1\}\), and only there.

**The actual range of \(p\).** Measured (and this corrects a second claim in the previous
note, which asserted \(p\in(P/4,4P]\)):

| \(N\) | \(P\) | cells | \(p\) range | \(p\le P\) | \(p>P\) | \(k\in(T_p,T_p+p]\) |
|---|---|---|---|---|---|---|
| \(10^{10}\) | 100 | 180 | \([2,101]\) | 179 | 1 | **180 / 0 fail** |
| \(10^{11}\) | 159 | 309 | \([2,160]\) | 308 | 1 | **309 / 0 fail** |
| \(10^{12}\) | 252 | 524 | \([2,253]\) | 523 | 1 | **524 / 0 fail** |

> **Proposition 1.1.** Every non-root cut cell has \(p\le P\); including roots, \(p\le P+1\).

*Proof.* For a left child \(p_{\rm child}=p_{\rm parent}\); for a right child
\(p_{\rm child}=D_{\rm parent}\). Walking up from a cut cell to the root of its tree, \(p\) is
therefore either some retained ancestor's \(D\) (hence \(\le P\)) or the top root's own
\(p=a_1b_1=a+1\). The top loop runs \(a_1\le P\), so \(p\le P+1\) there. \(\blacksquare\)

**The exceptional cell.** The single \(p>P\) cell at each scale is the root with \(p=P+1\),
where \(T_p=p\) and positivity, not the frontier, selects \(k\). This is the same cell as the
shell exception in §1B.

### 1B. The shell bound, proved from the actual tree parent

**Was:** a proof using \(k-p\) as predecessor. That is the *left*-parent, and a cut cell can be
a right child, so the argument does not apply to it.

**Is:** for a parent \(F=((a,b),(c,d))\) with \(D=(a+c)(b+d)\), the children's mediant products
are
\[
D_L=(2a+c)(2b+d),\qquad D_R=(a+2c)(b+2d).
\]
Put \(\mu=\frac a{a+c}\in(0,1)\), \(\nu=\frac b{b+d}\in(0,1)\). Then \(2a+c=(a+c)(1+\mu)\),
\(2b+d=(b+d)(1+\nu)\), \(a+2c=(a+c)(2-\mu)\), \(b+2d=(b+d)(2-\nu)\), so
\[
\boxed{D_L=D(1+\mu)(1+\nu),\qquad D_R=D(2-\mu)(2-\nu),}
\qquad D<D_L,D_R<4D .
\]

> **Proposition 1.2.** Every cut cell with a tree parent satisfies \(P<D\le4P\); a cut cell
> that is a top-loop root satisfies only \(D>P\).

*Proof.* The parent is retained, so \(D_{\rm parent}\le P\), and the displayed factorisation
gives \(D<4D_{\rm parent}\le4P\). \(\blacksquare\)

Measured \(D>4P\) violations: **1 root, 0 non-roots** at each of the three scales — exactly the
\(p=P+1\) root.

### 1C. The multiplicity identity

**Was:** "\(p=\gcd(A,p)\gcd(B,p)\) with the two gcds coprime". **False** when a prime power
divides both \(A\) and \(B\): then \(\gcd(A,p)\gcd(B,p)=\ell^{2e}\nmid\!\!\!\mid p\) and the
claimed equality fails.

**Is:** with \(A=t-B\),
\[
\boxed{M_p(t,B)=\sum_{\substack{ab=p\\ \gcd(a,b)=1}}\mathbf1_{a\mid A}\,\mathbf1_{b\mid B}
=\prod_{\ell^e\parallel p}\big(\mathbf1_{\ell^e\mid A}+\mathbf1_{\ell^e\mid B}\big).}
\]
The product form follows because a unitary factorisation assigns each \(\ell^e\parallel p\)
wholly to \(a\) or wholly to \(b\), independently. **If \(\ell^e\) divides both \(A\) and
\(B\)** then both assignments are admissible, so that prime power contributes a factor \(2\) —
the multiplicity is two, and the gcd product overshoots \(p\). The gcd formulation is removed
from the previous note; the surviving correct gcd statement is the weaker
\(\gcd(A,p)\gcd(B,p)\ge p\).

## 2. The \((u,z,K)\) geometry

Let \(F=((a,b),(c,d))\), \(ad-bc=1\), and
\[
p=ab,\quad q=cd,\quad r=bc,\quad K=ad+bc=2r+1,
\]
\[
A=ax,\quad B=by,\quad t=A+B,\quad z=A-B .
\]

> **Proposition 2.1.** \(AB=p\,xy\); \(t^2-z^2=4p\,xy\); \(2ps=Kt-z\);
> \(z\equiv Kt\ (\mathrm{mod}\ 2p)\); \(K^2-1=4pq\); \(K^2\equiv1\ (\mathrm{mod}\ 4p)\).

*Proof.* \(AB=ab\,xy\) and \(t^2-z^2=4AB\). From \(ps=\lambda A+(\lambda+1)B\) with
\(\lambda=r\) (previous note, Prop. 3.1),
\[
2ps=2rA+(2r+2)B=(K-1)A+(K+1)B=K(A+B)-(A-B)=Kt-z .
\]
Hence \(Kt-z=2ps\equiv0\ (\mathrm{mod}\ 2p)\). Finally \(K=2r+1\) gives
\(K^2-1=4r(r+1)=4pq\) by \(r(r+1)=pq\), so \(4p\mid K^2-1\). \(\blacksquare\)

Validated on every cut cell at all three scales: `K=2r+1` 0 bad, `K^2-1=4pq` 0 bad,
`K^2≡1 mod 4p` 0 bad, `K odd` 0 bad.

> **Proposition 2.2 (root count, proved).** The Farey directions with first product \(p\) are
> in bijection with the odd solutions of \(K^2\equiv1\ (\mathrm{mod}\ 4p)\) taken **modulo
> \(2p\)**, and there are exactly \(2^{\omega(p)}\) of them. Modulo \(4p\) there are
> \(2^{\omega(p)+1}\) odd solutions, paired as \(\{K,K+2p\}\).

*Proof.* Write \(K=2r+1\) (every odd \(K\) does). Then \(K^2-1=4r(r+1)\), so
\(K^2\equiv1\ (4p)\iff p\mid r(r+1)\). As \(\gcd(r,r+1)=1\), for each \(\ell^e\parallel p\)
exactly one of \(\ell^e\mid r\), \(\ell^e\mid r+1\) must hold, and both are single residue
classes mod \(\ell^e\) — including \(\ell=2\), where \(r,r+1\) have opposite parity so the
choice is still binary and unobstructed. CRT gives \(2^{\omega(p)}\) classes of \(r\) mod
\(p\), i.e. \(2^{\omega(p)}\) classes of \(K\) mod \(2p\). Each lifts to two classes mod
\(4p\), since \((K+2p)^2=K^2+4p(K+p)\equiv K^2\ (\mathrm{mod}\ 4p)\). Given \(K\), the direction
is recovered as \(b=\gcd(p,r)\), \(a=\gcd(p,r+1)\), \(c=r/b\), \(d=(r+1)/a\), and the
first-crossing cell is the unique class member \(k\equiv r\ (\mathrm{mod}\ p)\) in
\((T_p,T_p+p]\) by §1A. \(\blacksquare\)

**Cell conditions, original boundary conventions.** With \(t=c_1+u\), \(1\le u\le w\), and
\(\Delta_K=Kc_1-2pc_2\):
\[
\begin{aligned}
&c_1<t\le c_1+w,\\
&2pc_2<Kt-z\le2p(c_2+h)
&&\iff\quad Ku+\Delta_K-2ph\ \le\ z\ <\ Ku+\Delta_K,\\
&4pn_0<t^2-z^2\le4pn_1,\\
&z\equiv Kt\ (\mathrm{mod}\ 2p).
\end{aligned}
\tag{2.3}
\]

## 3. What the fixed-\(p\) family actually looks like

### 3.1 \(c_1\) is common within a \(p\)-group — but not always

Measured with the recursion's own post-`poststrip` offsets, grouping cut cells by \(p\) and
asking whether all cells in a group share \(c_1\):

| \(N\) | distinct \(p\) | groups with \(c_1\) common | groups split | max roots per \(p\) |
|---|---|---|---|---|
| \(10^{10}\) | 100 | 100 | 0 | 4 |
| \(10^{11}\) | 159 | 159 | 0 | 4 |
| \(10^{12}\) | 252 | **250** | **2** | 8 |

So \(c_1\) is common for the overwhelming majority — consistent with the closed form
\(c_1=\mathrm{isqrt}(4pn_1)\), which depends only on \(p\) — but **`strip1` can bump \(c_1\) by
one**, and then the group splits. This is not cosmetic: the first batch implementation keyed on
\(p\) alone and **overcounted by 112 points at \(N=10^{12}\)** (317 405 against the reference
317 293). Re-keying on \((p,c_1)\) restored exactness. Any batch must group by \((p,c_1)\),
not by \(p\).

### 3.2 \(c_2\), \(h\), and \(\Delta_K\)

\(c_2=\mathrm{isqrt}(4qn_1)\) with \(q=r(r+1)/p\), so \(c_2\) is a function of \((p,K,n_1)\) up
to the same poststrip \(\pm1\); \(h\) is the closed form of the previous note up to
\(|\varepsilon|\le15\). For \(\Delta_K=Kc_1-2pc_2\) there is a large cancellation: with
\(K\approx2\sqrt{pq}\), \(c_1\approx2\sqrt{pn}\), \(c_2\approx2\sqrt{qn}\), both terms are
\(\approx4p\sqrt{qn}\), and
\[
\Delta_K\ \approx\ \frac{\sqrt{n/q}}2 ,
\]
i.e. the same scale as \(|z|\) itself. Measured:

| \(N\) | \(|\Delta_K|\) | \(|\Delta_K|/|Kc_1|\) |
|---|---|---|
| \(10^{10}\) | \([4.88\!\times\!10^{3},\ 5.0\!\times\!10^{4}]\) | \([1.2\!\times\!10^{-5},\ 1.4\!\times\!10^{-3}]\) |
| \(10^{11}\) | \([1.24\!\times\!10^{4},\ 1.58\!\times\!10^{5}]\) | \([5.0\!\times\!10^{-6},\ 8.0\!\times\!10^{-4}]\) |
| \(10^{12}\) | \([3.12\!\times\!10^{4},\ 5.0\!\times\!10^{5}]\) | \([2.0\!\times\!10^{-6},\ 5.2\!\times\!10^{-4}]\) |

So \(\Delta_K\) is three to six orders of magnitude below either constituent. This is a genuine
simplification of the window's position and the best-behaved quantity in the whole formulation.

### 3.3 The band is \(K\)-free, and that is the whole of the joint structure

At fixed \((p,t)\) the band condition \(4pn_0<t^2-z^2\le4pn_1\) involves no \(K\): it is the
single interval
\[
|z|\in\big[\sqrt{t^2-4pn_1},\ \sqrt{t^2-4pn_0}\big)
\]
(both endpoints real throughout a cell by `OffInv`), of length
\(\approx 4p\Delta/(2|z|)\approx8p\) — about four periods of the modulus \(2p\). So **the
parabolic constraint can indeed be intersected with the entire root family at once** (question
7, answered affirmatively), and combining it with Proposition 2.1 gives the \(K\)-free union
\[
\boxed{\bigcup_K(\text{candidates})=\Big\{(t,z)\;:\;
\operatorname{lcm}\big(\gcd(A,p),\gcd(B,p)\big)=p,\ 4pn_0<t^2-z^2\le4pn_1\Big\}}
\qquad A=\tfrac{t+z}2,\ B=\tfrac{t-z}2
\]
with the root recovered as \(K\equiv zt^{-1}\ (\mathrm{mod}\ 2p)\) when \(\gcd(t,2p)=1\).

> **Correction (supersedes an earlier version of this subsection).** An earlier version stated
> the union as \(\{4p\mid t^2-z^2\}\), i.e. \(z^2\equiv t^2\ (\mathrm{mod}\ 4p)\). **That
> condition is necessary but not sufficient** when \(t\) is not coprime to \(2p\), and it
> contradicted §1C above, which already had the correct multiplicity identity.
> Counterexample: \(p=9\), \(A=B=3\), so \(t=6\), \(z=0\), \(t^2-z^2=36=4p\), yet the root
> classes \(K\equiv1,17\ (\mathrm{mod}\ 18)\) give \(Kt\equiv6,12\ne0\). The reason is that
> \(p\mid AB\) lets a prime power \(\ell^e\parallel p\) be *split* between \(A\) and \(B\),
> whereas a root needs the **whole** \(\ell^e\) to divide one of them. Derivation, the exact
> support/multiplicity statement, and validation (0 disagreements against brute-force root
> existence over 6.3M/19.7M/62M scans) are in
> [the global-residual note](4-15_global_cut_residual_arithmetic.md) §1, together with an audit
> of `kb.c`: it generated candidates with the weak condition but decided membership by the
> exact per-root congruence, so **the measured results below are unaffected** — the weak
> condition would have overcounted by 12–13 % had it been used as the membership test.

**And this is exactly where the idea dies.** The corrected \(K\)-free condition is still cheap
to test (two gcds), but its solution structure is still *the root family itself*: by Prop. 2.2
the admissible \(z\) are \(z\equiv Kt\) with \(K\) running over the odd square roots of unity
mod \(4p\), now further constrained by prime-power divisibility of \(A\) and \(B\). Enumerating
the \(K\)-free set therefore requires the same CRT data, and the correction *strengthens* this
point: the \(K\)-free description needs strictly more arithmetic information than one
divisibility. The alternative, scanning the band interval and testing the condition, is
measured below and is worse by \(\Theta(P)\).

### 3.4 The \(z\)-window contains exactly \(h\) admissible points

Both endpoints of \([Ku+\Delta_K-2ph,\ Ku+\Delta_K)\) are \(\equiv K(c_1+u)\ (\mathrm{mod}\ 2p)\),
since \(Ku+\Delta_K=K(c_1+u)-2pc_2\) and the two differ by \(2ph\). The window is therefore a
union of exactly \(h\) full residue steps, and

> **Proposition 3.1.** The admissible \(z\) in the window are exactly
> \(z_j=Kt-2p(c_2+j)\), \(j=1,\dots,h\), and \(z_j\) corresponds to \(s=c_2+j\).

*Proof.* \(z\equiv Kt\ (2p)\) means \(z=Kt-2ps\) for an integer \(s\), which is Prop. 2.1's
\(2ps=Kt-z\). The window reads \(2pc_2<2ps\le2p(c_2+h)\), i.e. \(c_2<s\le c_2+h\). \(\blacksquare\)

So the \((u,z)\) description is an exact relabelling of the \((u,v)\) grid: the congruence is
automatically satisfied by construction and carries no extra information. The arithmetic of
(2.3) is therefore entirely absorbed, and what remains to be decided per column is only the
parabolic band — which is the normal form of the previous note in new coordinates.

### 3.5 Window ordering and overlap

Window pairs at \(u=1\) within each \((p,c_1)\) group, and \(z\)-collisions:

| \(N\) | disjoint | nested | partial | max roots matching one \(z\) | candidates per \((p,u)\): max / avg |
|---|---|---|---|---|---|
| \(10^{10}\) | 0 | 88  | 16 | 4 | 119 / 5.00 |
| \(10^{11}\) | 0 | 194 | 19 | 4 | 184 / 5.16 |
| \(10^{12}\) | 0 | 326 | 87 | 8 | 193 / 5.28 |

**No pair is disjoint** and 79–91 % nest — unsurprising once \(c_1\) is common and
\(\Delta_K\ll Kc_1\): all windows start near the same place and differ mainly in length
\(2ph_K\). So a bounded envelope per \((p,u)\) does exist (questions 4–5). But an envelope only
removes the inner loop over roots, whose length is \(\le2^{\omega(p)}\le8\) here — a bounded
factor, not an exponent. Collisions (question 6) occur when \(\gcd(t,2p)>1\): then up to
\(2^{\omega(p)}\) roots share a \(z\), with the maximum exactly \(2^{\omega(p)}\) as predicted;
they are a partition of the candidates by root, not a new structure.

## 4. Measured complexity of the batch method

Implementation: group cut cells by \((p,c_1)\); for each \(u\le\max_K w_K\) form \(t=c_1+u\),
intersect the common band interval, test \(K\)-free support, recover the admitting roots, then
apply each root's own window with its own \((w_K,h_K)\). Reference: per-cell enumeration using
the recursion's own `Vfloor` band test.

| \(N\) | \(P\) | cells | distinct \(p\) | reference pts | batch pts | **mismatch** | \((\text{cell},u)\) | \((p,c_1,u)\) | saving | \(z\) scanned | scan/output | runtime |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 100 | 180 | 100 | 39 242  | 39 242  | **0** | 24 065  | 18 762  | 1.283 | 5 423 896  | 138 | 0.035 s |
| \(10^{11}\) | 159 | 309 | 159 | 111 870 | 111 870 | **0** | 68 096  | 52 015  | 1.309 | 23 125 396 | 207 | 0.142 s |
| \(10^{12}\) | 252 | 524 | 252 | 317 293 | 317 293 | **0** | 193 572 | 142 305 | 1.360 | 95 309 862 | 300 | 0.532 s |

Memory is negligible (the cell table is \(O(P\log P)\) records). Boundary points are included:
the cross-check compares totals produced by the strict/weak conventions of (2.3) against the
recursion's own `Vfloor(n_0)<v\le Vfloor(n_1)` test, and the agreement is exact.

Two readings.

1. **Column batching**: \((\text{cell},u)\to(p,c_1,u)\) saves \(1.283\to1.360\), drifting up
   slowly with the average roots per group. Bounded by \(\max_p2^{\omega(p)}=N^{o(1)}\), so at
   best a \(N^{o(1)}\) factor — it cannot touch the exponent.
2. **\(K\)-free scanning**: scan/output \(=138,207,300\), growing like \(P\) (as it must: the
   band interval holds \(\approx8p\) integers of which \(\approx4\cdot2^{\omega(p)}\) satisfy
   the divisibility). Total scan cost \(\asymp\sum_p w\cdot p\asymp P^3\), against \(P^2\) for
   per-root enumeration and \(P^{4/3}\) for the target.

## 5. Verdict

**No-go for this geometry.** The fixed-\(p\) root family has exactly the structure the
assignment hoped for — a common \(c_1\) (up to poststrip), a \(K\)-free parabolic band, nested
windows with a small envelope, a sharply cancelling \(\Delta_K\), and a proved root count — and
none of it reduces the number of geometrically selected points. The reason is structural, not
a failure of the implementation:

> The union of the fixed-\(p\) candidate sets has a \(K\)-free description, namely
> \(\operatorname{lcm}(\gcd(A,p),\gcd(B,p))=p\) inside the common band. But the solution set of that
> congruence *is* the root family. Removing the \(K\)-labels therefore changes the description
> and not the computation: either one solves the congruence (recovering the \(K\)'s, and the
> work per output point is already \(O(1)\), so nothing is saved), or one scans and pays
> \(\Theta(p)\) per output point. The geometrically selected points number \(\Theta(P^2)\)
> either way.

This is a statement about this geometry and this family of methods, measured at
\(N\le10^{12}\) and argued structurally; it is **not** a lower bound against all algorithms.

The gap to the target is unchanged and unchanged in character: \(\Theta(P\log P)\) cells, per
cell a conic-arc sum of length \(w\asymp P\), budget \(w^{1/3}\), best known \(w^{2/3}\).

## 6. Status of claims

- **Proved here:** Propositions 1.1, 1.2, 2.1, 2.2, 3.1, and the corrected \(M_p\) identity of
  §1C. The \(T_p=\max(p,\kappa_p)\) statement of §1A.
- **Computationally validated, zero violations:** every identity of Prop. 2.1 on all cut cells;
  the \(T_p\) window (180/309/524); the shell bound with its root exception (1/0 at each
  scale); the batch evaluator against the recursion (39 242 / 111 870 / 317 293, mismatch 0).
- **Empirical scaling, not proved:** the saving factor \(1.283\to1.360\); scan/output
  \(138\to300\asymp P\); \(|\Delta_K|/|Kc_1|\le1.4\times10^{-3}\); the nesting proportions.
- **Conjectural:** that \(\Delta_K\approx\sqrt{n/q}/2\) exactly to the stated order; the closed
  forms for \(c_1,c_2,h\) (still empirical, as flagged in the previous note).
- **Withdrawn and kept withdrawn:** the positivity/no-cancellation argument of
  `4-15_Dfront_offset_aggregation.md` §5.1.
