# Parent-vector scaled geometry and CRT aggregation of the \(D\)-frontier cut cells

**Verdict.** Every identity in Parts A and B holds and is validated exactly; the Part C
multiplicity formula is exact (**0 mismatches**); and Part D's answer is negative but now
*localised*: no reindexing changes the \(P^2\) count, and the reason is that the cut-cell
condition splits into an **arithmetic part that aggregates perfectly** (a multiplicative
CRT/divisor condition on \((B,B-t,p)\)) and a **geometric part that does not** (which \(k\)
is the first frontier crossing, and the cell's own \(t\)-width). The \(P^2\) is exactly
\[
\underbrace{\Theta(P)}_{\text{distinct }p\ \text{(arithmetic; compressed by CRT)}}
\times
\underbrace{\Theta(P)}_{t\text{-width }w\asymp\sqrt n/D^{3/2}\ \text{(geometric; untouched)}}
\]
and CRT aggregation reaches only the first factor. Measured at \(N=10^{10}\): the cut family
has **100 distinct \(p\)** and **125 distinct \(k\)** (both \(\asymp P=100\)) but 39 242 band
points, while \(AB\), \(A+B\), \(A-B\), \(xy\) and \(x\) each take \(\Theta(P^2)\) distinct
values. §5.

One genuine gain: the \(k\)-parameterisation **proves** what the previous note could only
measure — each Farey direction carries exactly one cut cell — because the left child
increments \(k\) by exactly \(p\). §2.4.

**Correction to the previous note.** Its §5.1 argued that same-signed summands forbid
aggregation. That argument is wrong and is withdrawn: \(\sum_{n\le x}d(n)\) is all-positive
and computable in \(x^{1/3}\). Positivity forbids *cancellation*, not *arithmetic
compression*. The correct obstruction is the exponent one in §6.

No Lean written, no build run. Code:
[`correction_region_scripts/pv.c`](correction_region_scripts/pv.c),
[`pv2.c`](correction_region_scripts/pv2.c),
[`pv3.c`](correction_region_scripts/pv3.c).

---

## 1. Notation

\(F=((a,b),(c,d))\) with \(ad-bc=1\) (the repo's `Farey` with \((a,b)=(a_1,b_1)\),
\((c,d)=(a_2,b_2)\)), and
\[
p=ab,\quad q=cd,\quad K=ad+bc,\quad D=(a+c)(b+d),\qquad
\lambda=bc,\quad k=p+\lambda .
\]
Chart: \(t=ax+by\), \(s=cx+dy\); inverse \(x=dt-bs\), \(y=as-ct\).

## 2. Part A — exact parent-product parameterisation

### 2.1 The identities

> **Proposition 2.1.** \(ad=\lambda+1\); \(K=2\lambda+1\); \(pq=\lambda(\lambda+1)\);
> \(pD=k(k+1)\); \(k\equiv0\ (\mathrm{mod}\ b)\); \(k\equiv-1\ (\mathrm{mod}\ a)\).

*Proof.* \(ad=bc+1=\lambda+1\) is the determinant. Then \(K=ad+bc=2\lambda+1\). Next
\(\lambda(\lambda+1)=(bc)(ad)=(ab)(cd)=pq\). For the fourth, note
\[
k=p+\lambda=ab+bc=b(a+c),\qquad
k+1=ab+bc+1=ab+ad=a(b+d),
\]
so \(k(k+1)=b(a+c)\cdot a(b+d)=ab\,(a+c)(b+d)=pD\). The two congruences are the two
displayed factorisations of \(k\) and \(k+1\). \(\blacksquare\)

Note \(\gcd(a,b)=1\) (forced by \(ad-bc=1\)), so by CRT the pair of congruences pins \(k\) to
a single class mod \(p\).

### 2.2 Reconstruction

Given a coprime factorisation \(p=ab\) and any \(k\) in the class \(k\equiv0\ (b)\),
\(k\equiv-1\ (a)\) with \(k>p\), set
\[
\lambda=k-p,\qquad c=\frac{\lambda}{b}=\frac{k-p}{b},\qquad d=\frac{\lambda+1}{a}=\frac{k-p+1}{a},
\]
both integral precisely by the two congruences, and \(ad-bc=(\lambda+1)-\lambda=1\). So
\(F\) is recovered, with \(D=k(k+1)/p\).

**Equivalently, dropping \((a,b)\) entirely:** since \(\gcd(k,k+1)=1\), a factorisation
\(p=ab\) with \(a\mid k+1\), \(b\mid k\), \(\gcd(a,b)=1\) exists **iff** \(p\mid k(k+1)\), and
then it is unique with
\[
b=\gcd(p,k),\qquad a=\gcd(p,k+1).
\]
So the nodes with parent product \(p\) are indexed by \(\{k>p:\ p\mid k(k+1)\}\), and
\(D=k(k+1)/p\).

### 2.3 The \(D\)-frontier in \(k\)

\(D\le P\iff k(k+1)\le pP\iff k\le\kappa_p\), where
\[
\kappa_p=\tfrac12\big(\sqrt{1+4pP}-1\big).
\]
So the retained/cut split is a single threshold in \(k\) — but \(\kappa_p\) alone is not the
operative threshold, because a positive node also needs \(\lambda=k-p\ge1\), i.e. \(k>p\).
**Corrected** (see [the root-batch note](4-15_fixed_p_root_batch_geometry.md) §1A), with
\[
T_p=\max(p,\ \kappa_p):
\]

> **Corollary 2.2.** The cut cells with parent product \(p\) are exactly
> \[
> \Big\{\,k\in(T_p,\ T_p+p]\ :\ p\mid k(k+1)\,\Big\},
> \qquad D=\frac{k(k+1)}p,
> \]
> one per residue class admitting the CRT shape, i.e. \(2^{\omega(p)}\) of them.

The positivity constraint binds exactly when \(\kappa_p<p\iff pP<p(p+1)\iff p\ge P\), so only
for \(p\in\{P,P+1\}\). Moreover \(p\le P\) for every non-root cut cell and \(p\le P+1\)
including roots (root-batch note, Prop. 1.1: \(p\) is inherited from a retained ancestor's
\(D\), or is the top root's own \(a_1b_1=a_1+1\le P+1\)). This supersedes an earlier claim
here that \(p\) ranged over \((P/4,4P]\); measured \(p\) ranges are \([2,101]\), \([2,160]\),
\([2,253]\) at \(N=10^{10},10^{11},10^{12}\) with \(P=100,159,252\), and the corrected window
statement holds **180/180, 309/309, 524/524**.

### 2.4 Why each Farey direction carries exactly one cut cell — now proved

The left child of \(((a,b),(c,d))\) is \(((a,b),(a+c,b+d))\): **same first vector**, and
\[
k'=b\big(a+(a+c)\big)=b(a+c)+ab=k+p .
\]
So descending by left children walks the class \(k\equiv k_0\ (\mathrm{mod}\ p)\) in steps of
exactly \(p\), with \(D=k(k+1)/p\) strictly increasing. Hence the left spine from \((a,b)\)
crosses the frontier \(k>T_p\) exactly once, and

> **Corollary 2.3.** Each primitive direction \((a,b)\) contributes exactly one \(D\)-frontier
> cut cell: the first \(k\) in its class exceeding \(T_p=\max(p,\kappa_p)\).

Note that this argument identifies the cell within a class by the *left*-parent \(k-p\); the
first member of a class is reached as a **right** child from another direction, which is why
the shell bound below cannot be proved from \(k-p\).

This proves the statement that §4 of
[the offset note](4-15_Dfront_offset_aggregation.md) could only measure
("max cut cells sharing one direction \((a,b)\) = 1").

### 2.5 First crossing and the shell bound

Validated over the whole cut family:

| \(N\) | cells | \(k(k+1)>pP\) | \(k\in(T_p,T_p+p]\) | \(k(k+1)\le4pP\) |
|---|---|---|---|---|
| \(10^{10}\) | 180 | 180 / 0 | 180 / 0 | 179 / **1** |
| \(10^{11}\) | 309 | 309 / 0 | 309 / 0 | 308 / **1** |
| \(10^{12}\) | 524 | 524 / 0 | 524 / 0 | 523 / **1** |

The single shell violation at each scale is a **root** cell, and that is not an anomaly: the
bound \(D\le4D_{\rm parent}\) needs a parent. A root has none, so the correct statement is

> \(P<D(F)\le4P\) for every **non-root** cut cell; a root cut cell satisfies only \(D>P\).

**Corrected proof.** An earlier version of this section argued through the left-parent
\(k-p\), writing \(k(k+1)\le4(k-p)(k-p+1)\). That is invalid: a cut cell can be a *right*
child, and then \(k-p\) is not its tree parent and need not be retained. The repaired argument
uses the actual tree parent and no \(k\)-arithmetic at all. For a parent \(F=((a,b),(c,d))\)
with \(D=(a+c)(b+d)\), the two children have mediant products \(D_L=(2a+c)(2b+d)\) and
\(D_R=(a+2c)(b+2d)\); with \(\mu=\frac a{a+c}\in(0,1)\) and \(\nu=\frac b{b+d}\in(0,1)\),
\[
D_L=D(1+\mu)(1+\nu),\qquad D_R=D(2-\mu)(2-\nu),\qquad D<D_L,D_R<4D .
\]
Both children therefore satisfy \(D_{\rm child}<4D_{\rm parent}\le4P\), whichever side they
are on. Details and validation in the
[root-batch note](4-15_fixed_p_root_batch_geometry.md) §1B.

### 2.6 Relation to §§33–36 of the positive-quadrant note

Those sections fix \(p\) and study the CRT roots of a quadratic condition mod \(p\); the
parameterisation here is the same CRT lattice but read in the other direction. There the
roots are the unknowns for a fixed modulus; here Proposition 2.1 identifies the root
\(k\bmod p\) **with the Farey node itself**, so the CRT class is not an auxiliary device but a
coordinate on the tree, and Corollary 2.3 turns "one root per unitary factorisation" into
"one cut cell per Farey direction". The new content is the dynamics (\(k\mapsto k+p\) along
the left spine) and the threshold form of the frontier (§2.3), neither of which is a
fixed-\(p\) root count.

## 3. Part B — the scaled lattice-point transform

Set \(A=ax\), \(B=by\), \(t=A+B\).

> **Proposition 3.1.** \(AB=p\,xy\); \(t^2-(A-B)^2=4p\,xy\);
> \(ps=(k-p)A+(k-p+1)B\); and for integers \(t,B\),
> \[
> B\equiv-kt\ (\mathrm{mod}\ p)\iff \big(b\mid B\ \text{ and }\ a\mid t-B\big).
> \]

*Proof.* \(AB=ax\cdot by=ab\,xy\). \(t^2-(A-B)^2=4AB\). Next
\[
ps=ab(cx+dy)=(bc)(ax)+(ad)(by)=\lambda A+(\lambda+1)B=(k-p)A+(k-p+1)B .
\]
For the congruence: mod \(b\), \(k\equiv0\) so \(-kt\equiv0\), giving \(b\mid B\); mod \(a\),
\(k\equiv-1\) so \(-kt\equiv t\), giving \(a\mid B-t\). Conversely those two determine \(B\)
mod \(ab=p\) by CRT, and \(-kt\) is a solution. \(\blacksquare\)

Also \((k-p)A+(k-p+1)B=(k-p)t+B\), so **the cell contribution is a sum over integer pairs
\((t,B)\) satisfying**
\[
\boxed{
\begin{aligned}
c_1&<t\le c_1+w,\\
p\,c_2&<(k-p)t+B\le p(c_2+h),\\
p\,n_0&<B(t-B)\le p\,n_1,\\
B&\equiv-kt\ (\mathrm{mod}\ p),
\end{aligned}}
\tag{3.2}
\]
with \(x=(t-B)/a\), \(y=B/b\). The band is now the region between two parabolas
\(B(t-B)=pn_i\) in the \((t,B)\) plane — the near-square factor-pair geometry — and the entire
arithmetic sits in the single congruence.

**Validation.** Against `Node.H` and the recursion's own `Vfloor` membership test, using the
actual node offsets and dimensions (not the empirical closed forms), over every band point of
every cut cell:

| identity | \(N=10^{10}\) (39 242 pts) | \(N=10^{12}\) (317 293 pts) |
|---|---|---|
| \(ad=\lambda+1\) | 0 | 0 |
| \(K=2\lambda+1\) | 0 | 0 |
| \(pq=\lambda(\lambda+1)\) | 0 | 0 |
| \(pD=k(k+1)\) | 0 | 0 |
| \(k\equiv0\ (b)\), \(k\equiv-1\ (a)\) | 0, 0 | 0, 0 |
| \(t=A+B\) | 0 | 0 |
| \(AB=p\,xy\) | 0 | 0 |
| \(t^2-(A-B)^2=4p\,xy\) | 0 | 0 |
| \(ps=(k-p)A+(k-p+1)B\) | 0 | 0 |
| \(B\equiv-kt\ (p)\) | 0 | 0 |
| **(3.2) reproduces membership** | **0** | **0** |

All violation counts are zero. Both mirrored orientations are covered because the walk visits
left and right children symmetrically, and the boundary conventions of (3.2) are the strict/weak
pattern of §1 of the offset note (open on the left, closed on the right, in all four
constraints).

## 4. Part C — the multiplicity formula, and what it does and does not aggregate

For each prime power \(\ell^e\parallel p\), §3's congruence says \(\ell^e\mid B\) (if
\(\ell^e\mid b\)) or \(\ell^e\mid B-t\) (if \(\ell^e\mid a\)). Hence over the unrestricted
family of unitary factorisations,
\[
M_p(t,B)=\prod_{\ell^e\parallel p}\big(\mathbf1_{\ell^e\mid B}+\mathbf1_{\ell^e\mid B-t}\big).
\]
equivalently, as a sum over unitary factorisations,
\[
M_p(t,B)=\sum_{\substack{ab=p\\ \gcd(a,b)=1}}\mathbf1_{a\mid A}\,\mathbf1_{b\mid B},
\qquad A=t-B .
\]

> **Correction.** An earlier version of this paragraph stated the condition in gcd form as
> \(p=\gcd(A,p)\cdot\gcd(B,p)\) with the two factors coprime. **That is false:** when a prime
> power \(\ell^e\parallel p\) divides *both* \(A\) and \(B\), the product of the gcds picks up
> \(\ell^{2e}\) and exceeds \(p\). Such a prime power is exactly the case where both unitary
> assignments are admissible, so it contributes a factor \(2\) to \(M_p\) — the source of the
> powers of two measured below. The only correct gcd statement is the inequality
> \(\gcd(A,p)\gcd(B,p)\ge p\), which is too weak to use. Use the sum or product form above.

> **Validated exactly.** The active-root count
> \(C_p(t,B)=\#\{k\in(T_p,T_p+p]:B\equiv-kt\ (p),\ p\mid k(k+1)\}\)
> was computed by brute force over the window and compared with \(M_p(t,B)\):
> **0 mismatches** at \(N=10^{10}\) and \(10^{11}\). Observed values are exactly powers of two —
> histogram at \(N=10^{10}\): \(1\!:\!23472,\ 2\!:\!13672,\ 4\!:\!1955,\ 8\!:\!143\); at
> \(10^{11}\): \(1\!:\!67184,\ 2\!:\!38077,\ 4\!:\!6271,\ 8\!:\!338\) — i.e.
> \(C_p=2^{\#\{\ell^e\parallel p\,:\,\ell^e\mid B\ \text{and}\ \ell^e\mid B-t\}}\).

So **the arithmetic half of the cut-cell condition aggregates perfectly.** \(C_p\) is a
multiplicative function of \(p\) determined by \(\gcd(B,p)\) and \(\gcd(B-t,p)\); summing it
over \(p\) is a divisor sum and needs no per-cell work.

**What does not aggregate.** \(C_p(t,B)\) counts up to 8 candidate \(k\)'s, while exactly one
cell contains \((t,B)\) (the cells are disjoint). The disambiguation is done by the two
geometric constraints of (3.2) — the \(t\)-window \((c_1,c_1+w]\) and the \(s\)-window — whose
parameters \(w,h,c_2\) depend on \(k\), hence on which crossing it is. Those are not
multiplicative in \(p\) and have no divisor-sum form: \(w\asymp\sqrt n/D^{3/2}\) with
\(D=k(k+1)/p\), and \(c_2=\mathrm{isqrt}(4qn_1)\) with \(q=(k-p)(k-p+1)/p\). Measured
\(w/p\in[0.24,\,97.5]\) at \(N=10^{10}\), so the \(t\)-width is not even commensurate with the
modulus; one cannot absorb the geometry into the congruence.

## 5. Part D — reindexing, and exactly where the \(P^2\) survives

Distinct values taken over the whole cut family, all cells pooled:

| \(N\) | \(P\) | band pts | \(P^2\) | \(P^{4/3}\) | \(AB\) | \(A+B=t\) | \(A-B\) | \(m=xy\) | \(x\) | \(k\) | \(p\) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 100 | 39 242  | 10 000 | 464 | 34 105 | 13 592 | 17 944 | 8 620  | 36 603  | **125** | **100** |
| \(10^{11}\) | 159 | 111 870 | 25 281 | 861 | 96 978 | 37 167 | 48 248 | 22 020 | 104 724 | **202** | **159** |

Reading the five requested reindexings:

1. **mediant \((a_3,b_3)\)** / **5. dual mode \((j,k)=(b_3,a_3)\)** — equivalent to indexing by
   cell: \(\Theta(P\log P)\) terms of size \(\Theta(P)\).
2. **\(D=a_3b_3\)** — \(D=k(k+1)/p\) takes \(\Theta(P)\) values on \((P,4P]\); a grouping, not a
   reduction.
3. **\(m=xy\)** — \(\Theta(P^2)\) values (8 620 of the \(\Delta=20\,001\) band integers at
   \(N=10^{10}\)); this is the short-interval divisor identity of the previous note.
4. **\(t=A+B\)**, and the scaled variants \(AB\), \(A-B\) — all \(\Theta(P^2)\) distinct
   values, i.e. \(O(1)\) points per value. No concentration.
5. **\(k\)**, **\(p\)** — the only genuine compressions: \(\Theta(P)\) values each. But
   \(p\) indexes the *arithmetic* datum and \(k\) the crossing, and both are just the cell
   label: \(\Theta(P)\) values of \(p\), \(2^{\omega(p)}\) cells each, \(\Theta(P)\) points per
   cell.

> **Where the \(P^2\) survives.** The count factors as
> \[
> \#\{\text{band pts in cut cells}\}
> =\underbrace{\Theta(P)}_{\text{values of }p}\times\underbrace{\Theta(2^{\omega(p)})}_{\text{crossings}}
> \times\underbrace{\Theta(P)}_{t\text{-width }w}\ \cdot\ \Theta(1)_{\text{band thickness}}
> =\Theta(P^2\log P).
> \]
> CRT aggregation (§4) collapses the first two factors — that is exactly what \(M_p\) does.
> The surviving factor is the **\(t\)-width \(w\asymp\sqrt n/D^{3/2}\asymp P\)**, which is
> geometric: it is the length of the hyperbola arc the cell is responsible for, set by the
> frontier \(D\asymp P\) and the size law, and it is untouched by any of the reindexings
> above. Reindexing by \(AB\), \(A\pm B\), \(m\) or \(x\) spreads the same \(P^2\) points over
> \(P^2\) index values; reindexing by \(p\) or \(k\) concentrates the *labels* but not the
> points.

**Union of the scaled regions for fixed \(p\).** The arithmetic part of the union is clean and
is the gcd-weighted set of §4: \(\{(A,B):\forall\ell^e\parallel p,\ \ell^e\mid A\ \text{or}\
\ell^e\mid B\}\), with multiplicative weight \(M_p\) depending only on \(\gcd(A,p)\),
\(\gcd(B,p)\) (and \(\gcd(A-B,p)\) through \(t=A+B\)). The *geometric* part of the union is not
simpler than the cells: all cells with the same \(p\) share \(c_1=\mathrm{isqrt}(4pn_1)\) (so
their \(t\)-ranges all begin at the same place) but have different widths \(w_k\) and different
\(s\)-offsets \(c_2=\mathrm{isqrt}(4qn_1)\), and they are disjoint only because of the
\(s\)-separation. So the union is a union of \(2^{\omega(p)}\) nested-in-\(t\),
separated-in-\(s\) strips, not a single region.

## 6. Honest complexity, and the correct form of the obstruction

Best routes, unchanged in exponent by anything in this note:

| route | count |
|---|---|
| enumerate the cut band | \(N^{2/5+o(1)}=P^{2+o(1)}\) |
| three-direction slicing | \(P^{2+o(1)}\) (compression 3.85, constant) |
| local recursion per cell | \(P^{5/3+o(1)}=N^{1/3+o(1)}\) |
| CRT aggregation of §4 **plus** per-cell geometry | \(\Theta(P)\) arithmetic work \(+\) \(\Theta(P\log P)\) cells \(\times\) per-cell cost |
| **target** | \(P^{4/3+o(1)}=N^{4/15}\) |

The fourth row is what this note adds, and it is the honest statement of the gain: the
arithmetic bookkeeping over \(p\) and the crossings drops from \(\Theta(P\log P)\) cell-by-cell
congruence solves to \(\Theta(P)\) divisor-sum work. That was never the bottleneck. The
bottleneck is the per-cell geometric sum over \(w\asymp P\) columns, for which the known cost
is \(w^{2/3}\) (§4 of [the slicing note](4-15_Dfront_cut_cell_slicing.md)) and the budget is
\(w^{1/3}\).

**The obstruction, correctly stated** (replacing the withdrawn positivity argument):
\[
\underbrace{\Theta(P\log P)}_{\text{cells}}\times w^{1/3}=P^{4/3+o(1)}
\quad\text{requires}\quad
\text{per-cell cost }=w^{1/3},\ \ \text{while the known method gives }w^{2/3}.
\]
Positivity is irrelevant to this — \(\sum_{n\le x}d(n)\) is a positive sum computed in
\(x^{1/3}\) — and §4 shows the arithmetic genuinely compresses. What does not compress is the
arc length, and §5 shows no change of variables shortens it.

## 7. What this does not show

- Propositions 2.1 and 3.1 and Corollaries 2.2–2.3 are proved here by hand and validated with
  zero violations; they are not formalised.
- The shell bound \(k(k+1)\le4pP\) is proved for non-root cut cells only; the one measured
  violation per scale is a root, as the proof predicts.
- §4's \(C_p=M_p\) was validated at \(N=10^{10},10^{11}\) by brute-force search over the whole
  \(k\)-window; the identity itself follows from Proposition 3.1 and \(p\mid k(k+1)\), so the
  numerics are a transcription check, not evidence.
- §5's conclusion is about the five reindexings named in the task plus \(x\) and \(m\). It does
  not prove that *no* reindexing compresses the arc length; it shows that the \(P^2\) is carried
  by the \(t\)-width and that none of these variables shortens it.
- The closed forms \(c_1=\mathrm{isqrt}(4pn_1)\), \(c_2=\mathrm{isqrt}(4qn_1)\) are used in §5
  only descriptively; the Part B validation deliberately used the actual node offsets, as
  required.
- Nothing here touches the kink obstruction of §8.5 of the polynomial-weight note.
