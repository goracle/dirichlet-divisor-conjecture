# The \((q_1,q_2)\) phase-table: structure, key count, and why it does not beat \(M^{3/4}\)

## 0. Verdict

The question was whether the \((q_1,q_2)\) phase-table data in the restricted
\((R=3)\) block evaluator have exploitable arithmetic structure that reduces the
\(M^{3/4}\)-type table/query cost toward \(M^{4/7+o(1)}\).

The answer found here is **negative**, and the negative is sharp:

1. **[paper]** The correct finite-block equivalence lattice is \(\mathbb Z^3\) in the
   **binomial** coordinates \((\theta_1,\theta_2,\theta_3)\); there are no extra
   equivalences special to the finite set \(t=0,\dots,K-1\) once \(K\ge4\).
   Monomial Taylor coefficients reduced independently mod one are **not** the
   canonical coordinates, but switching to the canonical ones does **not** change
   the number of occupied keys (verified).
2. **[paper]** For fixed \(B\) the whole key triple lies on a one-dimensional ray
   \((\theta_1,\theta_2,\theta_3)=\alpha_1(B)\cdot(\mu_1,\mu_2,\mu_3)(B)\),
   parametrized by the single scalar \(\alpha_1=K\sqrt{Na/B}=c(B)\sqrt a\). This is
   the exact meaning of the coefficient relations \(\alpha_2=-\tfrac{K}{4B}\alpha_1\),
   \(\alpha_3=\tfrac{K^2}{8B^2}\alpha_1\).
3. **[num; certified]** The relation in (2) is a relation between the **real**
   coefficients. After reduction modulo the key lattice it does **not** survive:
   the occupied \((q_1,q_2)\) keys fill the full \(K^3\) table, with occupancy
   matching the uniform-random (coupon-collector) prediction to \(\le0.3\%\), and
   the full \((q_1,q_2,q_3)\) keys are essentially all distinct (one key per block).
4. **[paper]** Consequence: neither of the two routes that a key structure could
   provide is open. You cannot build a table smaller than \(K^3(1+\rho_XK^3)\)
   (the queried keys are not sparse), and you cannot batch blocks by a shared key
   (keys are all distinct). The \((q_1,q_2)\) contribution to the phase-table cost
   is genuinely \(K^3\).
5. **[paper]** The only reparametrization that collapses the keys — grouping by the
   product \(m=aB\) — returns the original reciprocal-Weyl/divisor sum. This is the
   same involution already recorded in `4-15_nonnull_bulk_self_duality.md` §3.

So \(M^{3/4}\) stands as the \((R=3)\) phase-table bottleneck, and the conditional
\(N^{3/10+o(1)}\) high side is **not** improved by \((q_1,q_2)\) aggregation. A route
to \(M^{4/7+o(1)}\) must come from cancellation in the shell sum itself (a restricted
divisor Voronoï/Sladkey transform), not from the table's key structure. §7 states
what, precisely, would have to be proved instead.

Status labels follow the repo convention: **[paper]** proved here by hand;
**[num]** checked in high-precision arithmetic with a certified half-integer guard;
**[heuristic]**; **[open]**. No Lean files were touched; the build is untouched.

---

## 1. The exact phase-key convention and equivalence lattice

### 1.1 Setup

On a dyadic product shell \(X\le jk<2X\) in the restricted high cone
\(j\ge1,\ k\ge q_0 j,\ jk\le M\), write the block variables as \((a,B)\),
\(aB\asymp X\), split \(B\) into blocks of length \(K\),
\[
S(a,B,K)=\sum_{t=0}^{K-1}W\!\big(a(B+Kt)\big)\,e\!\left(2\sqrt{Na(B+Kt)}\right).
\]
With \(x=(K/B)t\) and \(\phi(t)=2\sqrt{NaB}\,(1+x)^{1/2}\), the cubic Taylor data are
\[
\alpha_1=K\sqrt{\tfrac{Na}{B}},\qquad
\alpha_2=-\tfrac{K}{4B}\,\alpha_1,\qquad
\alpha_3=\tfrac{K^2}{8B^2}\,\alpha_1 .
\tag{1.1}
\]
These are the exact relations; \(\alpha_2,\alpha_3\) are determined by
\(\alpha_1\) and \(B\).

### 1.2 Binomial coordinates and the equivalence lattice

For integer \(t\), expand in the integer-valued binomial basis
\(\binom t1,\binom t2,\binom t3\):
\[
\phi(t)-\alpha_0=\theta_1\binom t1+\theta_2\binom t2+\theta_3\binom t3,
\tag{1.2}
\]
\[
\theta_1=\alpha_1+\alpha_2+\alpha_3,\quad
\theta_2=2\alpha_2+6\alpha_3,\quad
\theta_3=6\alpha_3,
\tag{1.3}
\]
using \(t=\binom t1\), \(t^2=2\binom t2+\binom t1\),
\(t^3=6\binom t3+6\binom t2+\binom t1\).

**Lemma 1.1 (equivalence lattice is \(\mathbb Z^3\)) [paper].**
For \(K\ge4\), the set of real triples \((\delta_1,\delta_2,\delta_3)\) with
\(\delta_1\binom t1+\delta_2\binom t2+\delta_3\binom t3\in\mathbb Z\) for all
\(t=0,\dots,K-1\) is exactly \(\mathbb Z^3\).

*Proof.* \(t=0\) is vacuous. \(t=1\) gives \(\delta_1\in\mathbb Z\). \(t=2\) gives
\(2\delta_1+\delta_2\in\mathbb Z\), hence \(\delta_2\in\mathbb Z\). \(t=3\) gives
\(3\delta_1+3\delta_2+\delta_3\in\mathbb Z\), hence \(\delta_3\in\mathbb Z\). The
converse is clear since every \(\binom tj\in\mathbb Z\). \(\square\)

So on \(t=0,\dots,K-1\) **the sampled phase \(e(\phi(t))\) depends on
\((\theta_1,\theta_2,\theta_3)\) only through \((\theta_1,\theta_2,\theta_3)\bmod
\mathbb Z^3\), and there are no further finite-set equivalences.** The binomial
coordinates are therefore the canonical phase-key coordinates: they are the basis
in which the equivalence lattice is the standard integer lattice. This settles
Research Task 1's warning — monomial coefficients reduced independently modulo one
are **not** the canonical coordinates (their equivalence lattice is the
\(\det=12\) image of \(\mathbb Z^3\) under (1.3), not \(\mathbb Z^3\)).

### 1.3 The table keys

The table reduces coordinate \(j\) to resolution \(1/K^{\,j}\):
\[
q_j=\operatorname{round}\!\big(K^{\,j}\theta_j\big)\bmod K^{\,j},
\qquad j=1,2,3,
\tag{1.4}
\]
so \(q_1\) has \(K\) values, \(q_2\) has \(K^2\) values, \(q_3\) has \(K^3\) values;
the \((q_1,q_2)\) part has the nominal \(K\cdot K^2=K^3\) size. (The curvature
restriction confines \(q_3\) to \(1+\rho_XK^3\) values, \(\rho_X=\sqrt N\,q_0^{-3/2}X^{-1}\),
giving the ledger's \(K^3(1+\rho_XK^3)\).) Lemma 1.1 says this grid is the right one:
distinct \((q_1,q_2,q_3)\) at infinite resolution \(=\) distinct sampled phases.

---

## 2. The exact \((a,B)\mapsto(\theta_1,\theta_2,\theta_3)\) map and the ray

Substituting (1.1) into (1.3) and factoring out \(\alpha_1\):

\[
\boxed{\;
(\theta_1,\theta_2,\theta_3)=\alpha_1(a,B)\cdot\big(\mu_1(B),\mu_2(B),\mu_3(B)\big),
\qquad \alpha_1=K\sqrt{\tfrac{N}{B}}\,\sqrt a,
\;}
\tag{2.1}
\]
\[
\mu_1=1-\tfrac{K}{4B}+\tfrac{K^2}{8B^2},\quad
\mu_2=-\tfrac{K}{2B}+\tfrac{3K^2}{4B^2},\quad
\mu_3=\tfrac{3K^2}{4B^2}.
\tag{2.2}
\]

**This is the central structural fact. [paper; num]** For **fixed \(B\)**, the
direction \((\mu_1,\mu_2,\mu_3)\) is constant, and the only dependence on \(a\) is the
scalar multiplier \(\alpha_1=c(B)\sqrt a\). Hence the entire key triple of every
block with that \(B\) lies on a single ray through the origin in
\((\theta_1,\theta_2,\theta_3)\)-space, parametrized by \(\sqrt a\). Equivalently the
block phase factors as
\[
\phi(t)=\alpha_1\,\psi_B(t),\qquad
\psi_B(t)=\mu_1\binom t1+\mu_2\binom t2+\mu_3\binom t3,
\tag{2.3}
\]
a fixed (\(B\)-dependent) shape \(\psi_B\) scaled by the scalar frequency \(\alpha_1\).

The experiment (§4, part B) confirms \(\theta_j/\alpha_1=\mu_j(B)\) to all computed
digits, independent of \(a\). Numerically \(\mu_2\approx-K/2B\) and
\(\mu_3\approx 3K^2/4B^2\) are tiny: at the working balance
\(\rho:=K/B\asymp N^{-7/30}\), so \(\mu_2\asymp N^{-7/30}\), \(\mu_3\asymp N^{-7/15}\).

### 2.1 Scales at the working balance

With \(q_0=N^{4/15}\), \(X=M=N^{2/5}\), \(K=N^{1/10}\), at the shell floor
\(B\asymp\sqrt{Xq_0}=N^{1/3}\), \(a\le\sqrt{X/q_0}=N^{1/15}\):
\[
\alpha_1\asymp N^{7/15}\ (\text{so }\theta_1\gg1),\quad
\theta_2\asymp N^{7/30}\ (\gg1),\quad
\theta_3\asymp N^{0}\ (=O(1)).
\tag{2.4}
\]
Thus \(q_1\) ranges over \(\asymp K\) residues, \(q_2\) over \(\asymp K^2\) residues
(both coordinates have large integer parts, so their fractional parts wrap many
times), and \(q_3\) over \(O(1)\) residues — matching the ledger's \(K^3(1+\rho_XK^3)\).

---

## 3. Algebraic and modular constraints on the keys

The decisive point is the **distinction between a real relation and a relation
between discrete keys**, which §1.2's warning flags and which the experiment
settles.

### 3.1 The real relation does not pass to the fractional parts

For fixed \(B\), \(\theta_2=\mu_2\theta_1/\mu_1\approx-\tfrac{K}{2B}\theta_1\) is an
exact proportionality of the real coefficients. But \(q_1,q_2\) are
\(\operatorname{round}(K\theta_1)\bmod K\) and
\(\operatorname{round}(K^2\theta_2)\bmod K^2\). Writing \(\theta_1=n_1+f_1\),
\(\theta_2=n_2+f_2\) with large integer parts \(n_1\asymp N^{7/15}\),
\(n_2\asymp N^{7/30}\), the key \(q_2\) depends on \(f_2=\{\,-\tfrac{K}{2B}\theta_1\,\}\),
and the connecting factor \(K/2B\) is a \(B\)-dependent, non-integer scaling of a
quantity with a huge integer part. Multiplying a large number by a sub-integer
factor and taking the fractional part destroys the correlation with \(f_1\): this is
exactly modular wraparound. There is no congruence of the form
\(q_2\equiv g(q_1)\pmod{\cdot}\) valid across the admissible \((a,B)\).

**Prediction (confirmed in §4):** \(q_1\) does **not** restrict \(q_2\); the occupied
\((q_1,q_2)\) set fills \(K^3\).

### 3.2 Integer restrictions on \((a,B)\) give no extra thinning

The admissibility \(a\le\sqrt{X/q_0}\), \(B\ge\sqrt{Xq_0}\), \(aB\in[X,2X)\),
\(B\ge q_0a\) cuts out a 2-dimensional integer region of \(\asymp X/K\) block starts.
The map \((a,B)\mapsto(\theta_1,\theta_2)\) is a local diffeomorphism with nonzero
Jacobian on this region (the \((\sqrt a\,B^{-1/2},\sqrt a\,B^{-3/2})\) pair is
non-degenerate in \((a,B)\)), so the integer points map to \(\asymp X/K\) image
points with no lattice collapse. At the balance \(X/K=N^{3/10}=K^3\), so the image
**just fills** the table — it neither undershoots (sparsity) nor benefits from the
cone/shell integer constraints.

### 3.3 Weight and offsets

\(W(a(B+Kt))\) is a fixed smooth weight; absorbing \(e(V(t))\) and \(W\) into the
Chebyshev coefficients \(h_r(a,B)\) (Li §2) leaves the keys as in (1.4). The weight
does not introduce cross-query structure: \(h_r\) depends on \((a,B)\) smoothly and is
not shared across keys.

---

## 4. Computational test of the key-count conjecture

Code: `notes/old_notes/q1_q2_scripts/keycount.py`, `keycount2.py`, `validity.py`
(reproducible; raw output in `out_keycount.txt`, `out_keycount2.txt`,
`out_validity.txt`). All quantizations use `mpmath` at 40–60 decimal digits with a
half-integer guard: any \(K^{\,j}\theta_j\) within \(10^{-14}\)–\(10^{-25}\) of a
half-integer is flagged; **all reported runs have 0 ambiguities**, so floating point
neither manufactures nor hides a collision.

Regimes follow the balance \(q_0=\lceil N^{4/15}\rceil\), \(X=\lceil N^{2/5}\rceil\),
\(K=\lceil N^{1/10}\rceil\); admissible \((a,B)\) sampled across the full shell.

### 4.1 Table occupancy (main result)

| \(N\) | \(K\) | \(K^3\) | pairs | distinct \((q_1,q_2)\) mono | binom | binom occupancy\* |
|---|---|---|---|---|---|---|
| \(10^{9}\)  | 8  | 512   | 6319  | 512   | 512   | 1.000 |
| \(10^{10}\) | 10 | 1000  | 11501 | 1000  | 1000  | 1.000 |
| \(10^{11}\) | 13 | 2197  | 15000 | 2194  | 2195  | 0.999 |
| \(10^{12}\) | 16 | 4096  | 18000 | 4047  | 4047  | 0.988 |
| \(10^{13}\) | 20 | 8000  | 21000 | 7407  | 7415  | 0.927 |
| \(10^{14}\) | 25 | 15625 | 24000 | 12264 | 12270 | 0.785 |

\*occupancy \(=\) distinct\(/\min(\text{pairs},K^3)\). The apparent decline is a
sample-size effect: with `pairs` random draws into \(K^3\) cells the expected number
of occupied cells is \(K^3(1-e^{-\text{pairs}/K^3})\). The dedicated fill test
(`keycount2.py`, part A) pushes `pairs` up and matches this coupon-collector curve
to within \(0.1\%\):

```
fill N=1e11 K=13 K^3=2197 pairs=13180: distinct(q1,q2)=2191  coupon-pred=2192  ratio=1.000
fill N=1e12 K=16 K^3=4096 pairs=24572: distinct(q1,q2)=4085  coupon-pred=4086  ratio=1.000
```

**Conclusion [num].** The occupied \((q_1,q_2)\) keys behave as uniform-random points
in the \(K^3\) grid: they fill the table. No thinning.

### 4.2 Monomial vs binomial, and full-key distinctness

- Monomial and binomial \((q_1,q_2)\) counts are equal to within \(\pm1\) in every
  regime. **The basis change makes the keys canonical (Lemma 1.1) but does not
  reduce their number.** We are not paying for spurious distinctions between coefficient
  triples that generate identical sampled phases — distinct triples here generate
  distinct sampled phases.
- The full \((q_1,q_2,q_3)\) binomial keys and the directly quantized cubic
  phase-vectors \((e(\phi(t)))_{t<K}\) are both \(\approx\) `pairs` (e.g. at
  \(10^{12}\): \(17822\) and \(17999\) vs \(18000\) pairs). **Essentially every block
  has its own key** — negligible sharing.

### 4.3 The ray, and why it is not sampled in the useful direction

Part B confirms (2.1): for fixed \(B\), \(\theta_j/\alpha_1=\mu_j(B)\) to 8+ digits,
independent of \(a\). Part C shows the shell constraint \(X\le aB<2X\) admits only
\(\approx3\) values of \(a\) for each fixed \(B\) (because \(B\) is large and
\(a\approx X/B\) lies in a short interval). So the 1-D ray carries only \(\approx3\)
sample points per \(B\); the two-dimensional fill of the table comes entirely from
\(B\) rotating the ray direction \(\mu(B)\). The ray is real but sits in the
low-multiplicity direction.

### 4.4 \(R=3\) validity caveat

`validity.py`: the dropped quartic term is
\(|\alpha_4|(K-1)^4\le\tfrac{5}{64}\sqrt{NaB}\,K^8/B^4\), so \(R=3\) needs
\(Na\,K^{16}\ll B^{7}\). At the shell corner \(a\asymp\sqrt{X/q_0},\,B\asymp\sqrt{Xq_0}\)
this caps \(K\le(X^3q_0^4/N)^{1/16}=N^{19/240}\approx N^{0.079}\), **below** the
table/query balance \(K=N^{1/10}\). At \(K=N^{1/10}\), \(Na K^{16}\asymp N^{8/3}\) vs
\(B^7\asymp N^{7/3}\): the cubic truncation is invalid at the largest-\(a\) sub-blocks.
This is consistent with Li's remark that \(R=3\) cannot beat exponent \(1/3\) under
this scheme, and indicates the operative evaluator needs \(R=4\) (or \(a\)-dependent
\(K\)) there. It does **not** affect the key-count conclusion, which is a statement
about the table's coordinates and holds across the tested \(K\in[8,25]\).

---

## 5. Aggregation attempts and their obstructions

Per Research Tasks 3 and 5, we did not stop at "keys are/aren't sparse"; we asked
whether the block sums can be evaluated together more cheaply. Every route reduces to
one of three obstructions.

The table saves work in exactly two ways, and the experiment closes both:

- **Build a table only over queried keys.** Needs the queried key set to be sparse
  in the \(K^3\) grid. §4.1: it is not — it fills. Build stays \(K^3(1+\rho_XK^3)\).
- **Batch blocks sharing a key.** Needs many blocks per key. §4.2: keys are all
  distinct. No batching.

Three concrete aggregation ideas, and why each fails:

**(a) Aggregate by \(q_1\), evaluate the \(q_2\)-family collectively.**
Li already does this: for fixed \((q_2,q_3,r)\) the \(K\) moments over \(q_1\) are one
length-\(K\) DFT (Bluestein), so the build is \(\asymp\) table size. The ray (2.1)
is precisely the statement that, for fixed \(B\), motion in \(a\) is motion along the
\(q_1\)-axis (the scalar \(\alpha_1\)); this is the direction the DFT already
collapses. The \(q_2\)-family is not thereby made collective across different \(B\):
each \(B\) gives a different ray direction \(\mu(B)\), hence a different \(q_2\)-slice.
No saving beyond Bluestein.

**(b) A 2-D transform over the \((q_1,q_2)\) key set.**
A 2-D FFT over the occupied keys has input/output size \(=\) table size \(=K^3\) and
cost \(K^3\log K\); it does not beat \(K^3\). To beat \(K^3\) one would need the
occupied set to be supported on \(\ll K^3\) frequencies, i.e. sparse in a Fourier
sense. §4.1 shows the opposite (uniform fill \(\Rightarrow\) flat spectrum). An
explicit transform with input the \(\asymp X/K\) blocks and output the shell sum, with
cost \(<X/K\), is exactly what is missing, and no key structure supplies it.

**(c) Reparametrize by \(a/B\), \(aB\), or another invariant.**
\(\alpha_1=K\sqrt N\sqrt{a/B}\) depends on \(a/B\) and \(\mu(B)\) on \(B\); the pair
\((a/B,\,aB)\) is an invertible change of variables, so no single invariant absorbs
both the scalar and the shape. Grouping by the product \(m=aB\) does collapse the
keys — but \(\sum_m(\text{weight})\,e(2\sqrt{Nm})\) with the restricted-divisor
multiplicity is the **original** high-cone reciprocal-Weyl sum. This is the involution
documented in `4-15_nonnull_bulk_self_duality.md` §3: a second one-dimensional
B-process in the dual variable returns the original sum, with reciprocal curvature,
so it is not an algorithmic cycle that reduces cost.

**(d) Use \(\alpha_2=-\tfrac{K}{4B}\alpha_1\) to drop \(q_2\) as an independent
coordinate.** This is (2.1)/(3.1). It is a real-coefficient identity; §3.1 and §4.1
show it leaves the discrete \((q_1,q_2)\) keys 2-dimensional and space-filling. It
removes a coordinate only inside a fixed-\(B\) slice, where there are already only
\(\approx3\) points (§4.3) — no net saving.

**No aggregation below \(K^3(1+\rho_XK^3)+X/K\) was found, and the obstructions above
explain why not.** The block phase-vectors are all distinct (§4.2); any method that
must distinguish \(\asymp X/K\) distinct oscillatory blocks, and has no cancellation
across them, cannot evaluate them in \(o(X/K)\). The key structure provides no such
cancellation; cancellation, if it exists, lives in the shell sum (§7), not the table.

---

## 6. Exponent consequence

Within the prompt's cost model (table \(K^3(1+\rho_XK^3)\), \(O(X/K)\) block queries,
bottleneck \(M^{3/4}\)):

- The \((q_1,q_2)\) part is irreducibly \(K^3\) (§4, §5). With \(\rho_XK^3\asymp1\) at
  the balance and \(K\asymp X^{1/4}\), both table and query are \(\asymp X^{3/4}=M^{3/4}
  =N^{3/10}\). **No reduction.**
- Hence the high side stays \(N^{3/10+o(1)}\) (conditional on the other analytic/low-side
  obligations), and the \((q_1,q_2)\)-aggregation route does **not** move it toward
  \(M^{4/7+o(1)}\) or \(N^{4/15}\).
- Caveat (§4.4): a faithful \(R=3\) evaluator at the shell corner needs
  \(K\le N^{19/240}\), giving block count \(X/K\asymp N^{77/240}\approx N^{0.321}>N^{3/10}\)
  there; the \(M^{3/4}\) figure requires \(R=4\) or \(a\)-dependent \(K\). Either way the
  table-key conclusion is unchanged.

The low side is already \(N^{4/15+o(1)}\) conditionally (`4-15_spine_length_charge.md`
§7). The binding high-side cost is the phase table, and this note shows the table's
key structure is not the lever.

---

## 7. What would count as progress (open)

The target \(M^{4/7+o(1)}\) cannot come from the table's coordinates. It requires
cancellation in the shell sum
\[
\sum_{m\ge q_0+1}D_{q_0}(m)\,m^{-5/4}\,e\!\left(-2\sqrt{Nm}-\tfrac18\right)
\]
(the non-null bulk, `4-15_nonnull_bulk_self_duality.md` (1.5)), with \(D_{q_0}\) the
truncated divisor count and prefix (1.6) there. Concretely, the missing object is:

> a restricted-divisor Voronoï/Sladkey transform that evaluates the \(\asymp X/K\)
> oscillatory blocks of a shell **in aggregate** below their count, using the moving
> divisor cutoff \(j\le J(m)\) and the square-root phase **jointly** — not by first
> replacing \(D_{q_0}\) by \(\tau\), not by summing \(j,k\) independently, and not by
> a transform over the phase-key grid (shown here to be flat).

Two subsidiary findings are worth carrying forward:

1. **Use the binomial coordinates.** Lemma 1.1 makes them canonical; any future
   table/transform should key on \((\theta_1,\theta_2,\theta_3)\), not on monomial
   \(\alpha_j\) reduced independently.
2. **The ray (2.1) is the right normal form for a per-\(B\) treatment.** Writing
   \(\phi(t)=\alpha_1\psi_B(t)\) exhibits the block as a scalar frequency \(\alpha_1\)
   times a fixed shape; a genuine saving, if one exists, must exploit how
   \(\psi_B\) varies **smoothly in \(B\)** across a block (equivalently, cancellation
   in the \(B\)-sum), which is where the oscillation actually lives.

---

## 8. Proof-status summary

| Statement | Status |
|---|---|
| Equivalence lattice \(=\mathbb Z^3\), binomial basis canonical (Lemma 1.1) | **[paper]** |
| Exact map (2.1)–(2.2); ray structure for fixed \(B\) | **[paper; num]** |
| Real coefficient relation does not survive mod the key lattice (§3.1) | **[paper; num]** |
| \((q_1,q_2)\) keys fill \(K^3\) (uniform-random occupancy) | **[num, certified]** |
| Full \((q_1,q_2,q_3)\) keys essentially all distinct | **[num, certified]** |
| Monomial and binomial key counts equal | **[num, certified]** |
| No table-build or query-batch saving from key structure (§5) | **[paper]** |
| Product reparametrization returns the original sum (involution) | **[paper]**, cf. non-null note §3 |
| \(R=3\) corner needs \(K\le N^{19/240}\) (quartic tail) | **[paper; num]** |
| Target \(M^{4/7}\) requires shell-sum cancellation, not table structure | **[open]** |

No Lean proofs were modified. The research note and the three scripts are the only
additions.
