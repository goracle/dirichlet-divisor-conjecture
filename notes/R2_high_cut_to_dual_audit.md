# R2: the high-\(m_{\mathrm{tree}}\) cut residual against the compact-bump dual

**Verdict: IDENTITY FALSE.** Not "hard to match" — the high-side cut residual is, *exactly*,
the low-column block \(x\le Y\) with \(Y=\sqrt{r/P}\), i.e. the object \(R_{A,Y}(r)\) whose
smoothing defect is the correction band. The compact-bump dual expansion of that block is
exact, but its stationary index set has \(\asymp N^{1/3+o(1)}\) elements, not \(\asymp P\).
The hoped-for identification — cut subtrees \(\leftrightarrow\) the dual modes the retained
expansion omits, with \(\lesssim N^{3/10}\) indices — is false for a concrete reason given in
§3.3: the predicate \(m_{\mathrm{tree}}>P\) is **not constant on the fibres of the regrouping
variable** \(r_{\mathrm{dual}}=hm\), so no coefficient attached to \(r_{\mathrm{dual}}\) can
express it. Smallest witness at \(P=100\): \(r_{\mathrm{dual}}=406\) (§3.3).

A correct identity of the requested shape does exist (§3.2). It is useless: it is the Fourier
dual of the low-column block, with \(N^{1/3}\) modes, and §4 shows the truncate-then-dualise
route is a measured **regression** against simply running the untruncated recursion.

No Lean was modified, no build was run, no package was installed. New scripts:
`correction_region_scripts/high_cut_residual_geometry.py`, `high_cut_mode_count.py`,
`high_cut_tiling_check.py`, `rdual_fibre_mixing.py`, all on the validated
`sladkey_model.py` transcription.

---

## 1. The exact high-side residual

### 1.1 What the recursion actually sums

`Sladkey/WeightedRun.lean` is the whole object:

```
weightedRun n C (fuel+1) N
  = weightedStripContribution n N
  + match step n C N with
    | leaf empty        => 0
    | leaf terminal     => weightedTerminalColumns/Rows n (postStrip n N)
    | leaf (fallback _) => weightedFallback n (postStrip n N)
    | branch _ L R      => weightedBranchPolygon n (postStrip n N)
                           + weightedRun n C fuel L + weightedRun n C fuel R
```

So a node's own contribution is *strip + (polygon | terminal | fallback)*, and the only
recursion is into `L` and `R`. Cutting a child therefore removes **exactly**
`weightedRun n C fuel child` — a sum over that child's rectangle, with the node's own
coordinates and conventions. Nothing is shared between a parent and a cut child, so the
residual needs no inclusion–exclusion and carries multiplicity one. The weight enters only
through `H (N) u v = (b₂t − b₁s)(a₁s − a₂t) = xy` (`Recursion.H`), so for a polynomial \(A\)
the integrand \(A(xy)=A(H_F(u,v))\) is a polynomial of degree \(2\deg A\) in the node
coordinates: **the polynomial weights are preserved verbatim under every coordinate change**,
which is what `weightedPolygonN`/`WeightedTriMoments` already assume.

### 1.2 What is cut, at each node and at the roots

The cut rule is `Sladkey/LowProductCutoff.lean`. With \(m=\min(p,q)\), \(M=\max(p,q)\):

* `lowProductChild_iff_spineOrLowMax`: `(F.child b).m ≤ P ↔ (spineIdx F).2 = b ∨ F.M ≤ P`.
  The smaller-product child is **always** retained (its \(m\) equals the parent's); the
  off-spine child is retained iff \(M(F)\le P\).
* `m_children_partition`: the off-spine child's new smaller product is exactly \(M(F)\).
  So the cut children are precisely the off-spine children at retained nodes with \(M(F)>P\),
  and each such child has \(m'=M(F)>P\).
* `lowProductPath_root_iff`: `lowProductPath P (s,[]) ↔ s ≤ P`, and `nodeF_root_m_eq` gives
  \(m(\text{root }s)=s\). **A whole root subtree is cut whenever \(s>P\).**

That second cut is the one the earlier notes do not account for, and it dominates everything.

> **Definition 1.1 (the residual).** For a threshold \(r\) and weight \(A\),
> \[
> \mathcal H_{A,P}(r)\;=\;
> \underbrace{\sum_{\substack{\text{roots }s\\ m(\text{root}_s)>P}}
>   \Big[\mathrm{bdry}_s(r)+\texttt{weightedRun}\,r\,C\,\infty\,(\text{root}_s)\Big]}_{\text{cut roots}}
> \;+\;
> \underbrace{\sum_{\substack{F\ \text{retained branch}\\ M(F)>P}}
>   \texttt{weightedRun}\,r\,C\,\infty\,(\text{off-spine child of }F)}_{\text{off-spine}},
> \]
> a disjoint union with multiplicity one. \(\mathrm{bdry}_s\) is the two columns
> \(x_4(s),x_4(s)+1\) the root loop emits directly before handing over the node
> (`roots` in `sladkey_model.py`, `weighted_half_region` in the source).

### 1.3 The cut-root part **is** the low-column block (exact)

For the standard root \(F_s=((a_1,1),(a_2,1))\), \(a_2=a_1-1\), the chart has \(b_1=b_2=1\),
so \(x=t-s\) and the rectangle's \(x\)-extent is, evaluating the corners,
\[
x\in[\,x_4(a_1)+2,\;x_4(a_1-1)-1\,],\qquad x_4(a)=\lfloor\sqrt{n/a}\rfloor .
\]
Consecutive root rectangles therefore abut with a gap of exactly the two columns
\(x_4(a_1-1),x_4(a_1-1)+1\) — which are \(\mathrm{bdry}_{a_1-1}\). **Measured**
(`high_cut_tiling_check.py`): gap-size histogram is `{2: #roots−1}` at every \(n\), zero
overlaps, and covered length equals interval length exactly.

| \(n\) | \(P\) | cut-root block | \(x_{\min}=\lceil(2n)^{1/3}\rceil\) | \(\sqrt{n/P}\) | gaps | overlaps |
|---|---|---|---|---|---|---|
| \(10^8\) | 40 | \([588,1560]\) | 585 | 1581 | all \(=2\) | 0 |
| \(10^9\) | 63 | \([1263,3951]\) | 1260 | 3984 | all \(=2\) | 0 |
| \(10^{10}\) | 100 | \([2718,9949]\) | 2715 | 10000 | all \(=2\) | 0 |
| \(10^{11}\) | 158 | \([5852,25077]\) | 5849 | 25157 | all \(=2\) | 0 |

And the off-spine cut children all sit **strictly above** the cut-root block (lowest
off-spine column 2615, 3955, 9953, 25081 against block tops 1560, 3951, 9949, 25077).

> **Proposition 1.2.** With \(x_P:=x_4(P+1)-1\) (so \(x_P/\sqrt{r/P}\to1\): measured
> \(0.987,0.992,0.995,0.997\)),
> \[
> \mathcal H_{A,P}(r)\;=\;
> \sum_{x_{\min}<x\le x_P}\ \sum_{1\le y\le r/x}A(xy)
> \;+\;\Omega^{\mathrm{off}}_{A,P}(r),
> \]
> with \(\Omega^{\mathrm{off}}\) supported in \(x>x_P\). The first term is the **entire
> low-column block**, not a boundary sliver.

So the frontier translation is
\[
\boxed{\,m_{\mathrm{tree}}\le P\ \Longleftrightarrow\ x>Y,\qquad Y=\sqrt{r/P}\,}
\]
up to \(\Omega^{\mathrm{off}}\). The low-\(m\) Farey frontier is the Farey-side spelling of the
architecture's own column cutoff. At the operating point of
`3-10_correction_band_attack.md` §3 this reads \(Y=\sqrt{N/N^{4/15}}=N^{11/30}=L\), which is
why coincidence 1 there (\(L=Y\)) was never a coincidence.

### 1.4 The four thresholds

Four residuals, formally independent (the tree depends on \(n=r\), so the forests differ).
But the cut block moves by \(\Delta x_P=\Delta r/(2\sqrt{rP})\); with
\(\Delta r\le 2L\), \(L=N^{11/30}\), \(P=N^{4/15}\) this is \(N^{11/30-19/30}=N^{-4/15}<1\),
and at the \(4/15\) scale \(H/\sqrt{NP}=N^{-1/5}<1\). **The four cut-root blocks are the same
integer column interval up to one column.** Consequently the four residuals combine, over
that shared block, into the band-restricted sum
\(\sum_{x\le x_P}\sum_{|xy-N|<L}c(xy)\) — which is `corrSum` with column cutoff \(x_P\).
Via `SmoothDefect.partialRiesz_smoothing_correction` that is exactly \(\mathrm{Corr}=S-R_Y\).

---

## 2. The exact compact-bump dual expansion

Verbatim from the repo, not reconstructed. `ThreeTen/BernoulliReal.oscS`:
\[
\mathrm{Osc}(\psi,N,Y)=\int\Big(-\tfrac12\sum_{a\le Y}a\,B_2(\{(N+t)/a\})\Big)d\psi(t),
\]
i.e. **the oscillatory part of the partial Riesz mean over the columns \(a\le Y\)** — the dual
machinery in this repo is attached to \(R_Y\), not to \(\mathrm{Mid}\).
`ThreeTen/FourierB2.oscS_fourier_symm` and `ThreeTen/BoxSplineFourier.oscS_boxSpline` give,
for \(\psi=\texttt{boxSpline}\,h\,\rho\) (radius \(L=\rho h\)) and \(\rho h\le N\),
\[
\mathrm{Osc}
=-\frac1{2\pi^2}\sum_{a=1}^{Y}a\sum_{n\ge1}\frac1{n^2}\,
\cos\!\Big(\frac{2\pi nN}{a}\Big)\,
\Big[\frac{\sin(2\pi nh/a)}{2\pi nh/a}\Big]^{\rho}.
\tag{2.1}
\]
(`cosM_unifH`: \(\widehat\psi\) of the uniform law is \(\sin(ch)/(ch)\); `cosM_boxSpline`
raises it to \(\rho\).)

**Exact dual coefficient per index.** For \((a,n)\), \(a\le Y\), \(n\ge1\):
\[
c_{a,n}=-\frac{1}{2\pi^2}\cdot\frac{a}{n^2}\cdot
\Big[\tfrac{\sin(2\pi nh/a)}{2\pi nh/a}\Big]^{\rho},
\qquad
K_{a,n}(r)=\cos(2\pi nr/a).
\]
Quantities kept distinct, as required:
\(m_{\mathrm{tree}}=\min(p,q)\) (tree datum);
\(r_{\mathrm{dual}}=hm\) (regrouping variable of the balanced dual);
\(M=N/L^2\) (box-spline cutoff);
\(D=a_3b_3=p+q+K\) (node determinant, \(=jk\) under Lemma 2.1 of
`4-15_cut_to_dual_index_correspondence.md`).

**Truncation, honestly.** \(|\widehat\psi(n/a)|\le(a\rho/2\pi nL)^{\rho}\)
(`abs_cosM_unifH_le`), superpolynomially small once \(n\gtrsim e\rho a/(2\pi L)\). With
\(a\le Y\le L\) this leaves only \(n=O(\rho)=O(\log N)\) per column. **This is a bound on
individual terms; the tail estimate is the summed one in `DualTail`/`DualTruncate` and I did
not re-derive it.** Note what it does *not* say: the number of columns is unchanged, so (2.1)
evaluated as written costs \(Y\cdot\mathrm{polylog}\).

**The algebraic kink.** The \(n\)-sum in (2.1) is the oscillatory part only. The kink of the
compact bump at \(\bar x\) survives in the *non*-oscillatory part: `polyY` plus the root-half
first Riesz mean \(R_A(\bar x)\), \(A=\lfloor\sqrt{\bar x}\rfloor\). It is **not** negligible
and is not reached by \(\widehat\psi\)'s decay — §1 of `4-15_cut_to_dual_index_correspondence.md`
shows that substituting the hyperbola trick cancels it against \(R_{\lfloor\sqrt{\bar x}\rfloor}\)
and leaves \(S_{\mathrm{smooth}}\), which the dual could already compute. The present note
does not improve on that; it localises *why* (§3.4).

---

## 3. The cut-to-dual identity

### 3.1 The two frontiers, on the shared index

By Lemma 2.1 of the companion note, node \(\leftrightarrow\) mediant \((a_3,b_3)\) is a
bijection and the dual mode is \((j,k)=(b_3,a_3)\) with stationary point
\(a^*=\sqrt{jr/k}\) and \(jk=D\). Composing with §1.3's frontier translation:
\[
\text{node retained}\iff a^*>Y=\sqrt{r/P}\iff \frac{jr}{k}>\frac rP
\iff \boxed{k<jP},
\]
so the cut side is \(k\ge jP\). For \(j=1\) that is \(D\ge P\). This reproduces Lemma 2.2's
\(jk\lesssim P^*\) for the retained side and says the cut side is its **complement**.

### 3.2 The identity that is true, and worthless

Because §1.3's first term is literally \(\sum_{x_{\min}<x\le x_P}\sum_{y\le r/x}A(xy)\),
(2.1) with \(Y:=x_P\) *is* an exact dual representation of it, and B-processing the \(a\)-sum
(stationary \(k=nr/a^2\), \(a^*=\sqrt{nr/k}\)) gives the requested shape
\[
\mathcal H_{A,P}(r)=\sum_{(h,m)\in\mathcal I_P(r)}c_{h,m}(r)K_{h,m}(r)+\mathcal E_P(r),
\qquad
\mathcal I_P(r)=\Big\{(h,m):h\ge1,\ hP\le m\le \frac{hr}{x_{\min}^2}\Big\},
\]
\(\mathcal E_P(r)=\Omega^{\mathrm{off}}+\) endpoint/non-stationary terms. The index count is
the phase-derivative range over the block, \(nr/x_{\min}^2-nr/x_P^2\), i.e.
\(\asymp r/x_{\min}^2\asymp r^{1/3}\) at \(h=1\). **Measured** (`high_cut_mode_count.py`,
\(h=1\)):

| \(n\) | \(P\) | \(x_{\min}\) | \(x_P\) | modes **cut** block | modes **retained** block |
|---|---|---|---|---|---|
| \(10^8\) | 40 | 585 | 1581 | 252 | 39 |
| \(10^9\) | 63 | 1260 | 3984 | 566 | 62 |
| \(10^{10}\) | 100 | 2715 | 10000 | 1256 | 99 |
| \(10^{11}\) | 158 | 5849 | 25157 | 2765 | 157 |
| \(10^{12}\) | 251 | 12600 | 63119 | 6047 | 250 |

The retained count is \(P\) to within one (39/40, 62/63, 99/100, 157/158, 250/251) — Lemma 2.2
confirmed. The cut count grows by \(\times2.19\text{–}2.25\) per decade against
\(10^{1/3}=2.154\): it is \(N^{1/3+o(1)}\), **not** \(N^{3/10}\), and not \(P\).

### 3.3 The first exact term that fails: \(r_{\mathrm{dual}}\) fibres are mixed

The identity the architecture wants is not §3.2's; it is "the cut subtrees are the modes the
retained expansion omits", with the coefficients of the *regrouped* balanced dual
\(\sum_{r_{\mathrm{dual}}}d_Q(r_{\mathrm{dual}})w(r_{\mathrm{dual}})e(2\sqrt{Nr_{\mathrm{dual}}})\)
(§1 of `3-10_sub_9_28_attack.md`). Every object on that right-hand side — restricted divisor
weight \(d_Q\), amplitude \(w\), phase, and the \(M=N/L^2\) truncation — is a function of
\(r_{\mathrm{dual}}=hm\) **alone**. So a necessary condition for any such identity is:

> \(\big[m_{\mathrm{tree}}(j,k)>P\big]\) must be constant on each fibre
> \(\{(j,k):jk=r_{\mathrm{dual}},\ \gcd(j,k)=1\}\).

It is not. Recovering the node from its mediant by \(a_1=b^{-1}\bmod a\),
\(b_1=(a_1b-1)/a\) (`rdual_fibre_mixing.py`):

| \(P\) | \(r_{\mathrm{dual}}\le\) | fibres | **mixed** fibres | % |
|---|---|---|---|---|
| 10 | 400 | 400 | 223 | 55.8 |
| 40 | 1600 | 1600 | 974 | 60.9 |
| 100 | 4000 | 4000 | 2514 | 62.9 |
| 251 | 10040 | 10040 | 6464 | 64.4 |
| 631 | 25240 | 25240 | 16630 | 65.9 |

Two thirds of fibres are mixed, and the fraction **grows** with \(P\). Smallest fully
nondegenerate witness at \(P=100\) is \(r_{\mathrm{dual}}=406\):

| \((j,k)\) | mediant \((a_3,b_3)\) | \(\min(p,q)\) | \(\max(p,q)\) | side |
|---|---|---|---|---|
| \((2,203)\) | \((203,2)\) | 101 | 102 | **CUT** |
| \((7,58)\) | \((58,7)\) | 75 | 132 | retained |
| \((14,29)\) | \((29,14)\) | 2 | 351 | retained |
| \((29,14)\) | \((14,29)\) | 2 | 351 | retained |
| \((58,7)\) | \((7,58)\) | 75 | 132 | retained |
| \((203,2)\) | \((2,203)\) | 101 | 102 | **CUT** |

All six share \(D=jk=406\), hence share
\(c_{h,m}\), \(K_{h,m}\) and the truncation test. The coefficient at
\(r_{\mathrm{dual}}=406\) would have to both include \((2,203)\) and exclude \((7,58)\).

> **Obstruction 3.1.** \(m_{\mathrm{tree}}\) is a function of the mediant (Stern–Brocot) but
> **not** of \(D=a_3b_3\). The regrouping \(\sum_{hm=r}\) that produces the balanced dual's
> one-dimensional form destroys precisely the information the \(m_{\mathrm{tree}}\) cut
> depends on. Hence no identity whose right-hand side is indexed by \(r_{\mathrm{dual}}\) with
> \(r_{\mathrm{dual}}\)-measurable coefficients can represent \(\mathcal H_{A,P}(r)\).

This is the sharp form of §3(a) of `4-15_cut_to_dual_index_correspondence.md` ("cannot be a
term-by-term matching"). It upgrades that to: it cannot be an *aggregate* identity on the
regrouped index either. The two escapes are (i) keep the dual unregrouped in \((h,m)\) — then
§3.2 applies and the count is \(N^{1/3}\); (ii) restate the frontier on \(D\) — then §3 of the
companion note's own caveat bites, every spine truncates after \(\approx\sqrt{P/m}\) steps and
the contribution moves back to the high side.

### 3.4 Why every route has been circular, in one line

§1.4 plus `SmoothDefect.partialRiesz_smoothing_correction`:
\[
\mathcal H_{A,P}\ \text{(combined over the four thresholds)}\;=\;\mathrm{Corr}\ \text{at column
cutoff}\ x_P,\qquad \mathrm{Corr}=S-R_Y .
\]
So **R2 is not an independent obligation.** R2, §2.1's circularity barrier, and §8.2's
band-sublinearity question are the *same problem* under \(P\leftrightarrow N/Y^2\). Three
open items in the repo collapse to one.

---

## 4. Cost ledger

The identity does not work, so this is the ledger of the route's actual cost, not of a
success.

| component | count/cost | source |
|---|---|---|
| retained forest (low side) | \(N^{1/6}\sqrt P\,\mathrm{polylog}=N^{3/10}\) | `4-15_spine_length_charge.md` (7.1), conditional |
| cut-root block, length | \(x_P-x_{\min}\asymp\sqrt{N/P}=N^{11/30}\) | §1.3, measured |
| cut-root block, dual indices | \(\asymp N^{1/3+o(1)}\) | §3.2, measured |
| off-spine cut children | \(\asymp\) retained node count | §1.3, measured |
| coefficient/multiplicity per index | polylog | `4-15_polynomial_weight_extension.md` §4.4 |
| four thresholds | \(\times4\), same column block | §1.4 |
| exact-cancellation bits | \(\Omega((\log N)^3)\) | `3-10_and_4-15_correction_region_cost.md` §3.0 |
| **total, either route** | \(\mathbf{N^{1/3+o(1)}}\) **or** \(\mathbf{N^{11/30+o(1)}}\) | — |

Not counted, and still absent from any version of this ledger: summed dual tail, endpoint and
non-stationary integrals, certified amplitudes, and the final rounding margin. Their absence
does not rescue the verdict — the headline counts already exceed \(3/10\).

**The route is a measured regression.** Node counts against enumerating the handed-over block
(`high_cut_mode_count.py`):

| \(n\) | \(P\) | full tree | truncated tree | nodes the full tree spent on the cut subtrees | \(x_P-x_{\min}\) | truncated + enumerate |
|---|---|---|---|---|---|---|
| \(10^8\) | 40 | 556 | 253 | 250 | 996 | **1249** |
| \(10^9\) | 63 | 1341 | 551 | 594 | 2724 | **3275** |
| \(10^{10}\) | 100 | 3194 | 1186 | 1392 | 7285 | **8471** |
| \(10^{11}\) | 158 | 7635 | 2582 | 3173 | 19308 | **21890** |

The untruncated recursion handles the cut block in 3173 nodes where enumeration needs 19308
columns — a factor \(4.0\to4.6\to5.2\to6.1\), growing like \(N^{1/30}\), exactly
\(N^{11/30}/N^{1/3}\). Truncating at \(m\le P\) and paying for the residual by enumeration
costs \(2.2\)–\(2.9\times\) **more** than not truncating. The frontier only pays if the high
side is strictly sub-enumeration, which is the original problem.

---

## 5. What would actually be needed

Not a pairing argument, not a stationary-phase bookkeeping exercise, and not the full
\(\mathrm{Mid}\) dual. Exactly one estimate, in either of two equivalent spellings:

> **(R2′)** Evaluate \(\displaystyle\sum_{x\le Y}\ \sum_{1\le y\le r/x}A(xy)\) for
> \(Y=N^{11/30}\), \(\deg A=O((\log N)^2)\), in \(N^{3/10+o(1)}\) operations with certified
> precision.
>
> **(R2″)** Equivalently (`SmoothDefect`): evaluate
> \(\sum_{|N-ab|<L}\mathrm{defect}_\psi(N-ab)\), \(L=N^{11/30}\), in \(N^{3/10+o(1)}\) —
> i.e. §8.2's band sublinearity \(\delta=3/85\).

These are the same statement, and §2.1's reduction applies to both: such an evaluator *is* a
\(3/10\) algorithm, so (R2′) is not a sub-problem to be discharged before the main result.
That is the honest status, and it is a demotion of R2 from "remaining interface" to
"restatement of the target".

Three things that are now known **not** to help, and should not be re-attempted:
1. regrouped-dual identities on \(r_{\mathrm{dual}}\) (Obstruction 3.1);
2. the mediant-line device — free at this frontier (§6 of `3-10_correction_band_attack.md`)
   but it bounds the branch polygon, and the residual is whole subtrees, not polygons;
3. a \(D\)-frontier as a fix — it makes the partitions tile (§3(b) of the companion note) but
   moves the cut-root block back onto the high side, where §3.2's count is unchanged.

---

## 6. Status, and the one cheap Lean item

**IDENTITY FALSE**, with the precise missing lemma being (R2′)/(R2″) above — which is the
target, not a lemma. Nothing here is conditional on the spine hypotheses: §§1.3, 3.2 and 3.3
are statements about the Farey/Stern–Brocot combinatorics and the published `oscS` expansion,
and the numbers are measurements on the validated transcription, at \(n\le10^{12}\) and
\(r_{\mathrm{dual}}\le25240\) — far below the certificate thresholds, and offered as
measurements, not proofs. Obstruction 3.1 needs no numerics (the witness at 406 is an exhibit,
not evidence).

The task asks for the smallest certifying Lean theorem only if the identity is found. It is
not, so instead: the one statement worth having on the shelf is the **frontier translation**,
which is cheap and unconditional and is what makes §§3–5 non-negotiable:

```
theorem nodeF_root_cut_iff_column_block (P s : ℕ) :
    ¬ lowProductPath P (s, []) ↔ P < s
```

— already immediate from `lowProductPath_root_iff` and `nodeF_root_m_eq`, both present. What
is *not* present and would be the real content is the \(x\)-extent identity
\(x\in[x_4(a_1)+2,\;x_4(a_1-1)-1]\) for the root rectangle, which is the Lean form of
Proposition 1.2. `mediant_sq_sub_four_D_H` remains cheap and unconditional but is now demoted
twice over: it is the Lean form of Lemma 2.1, and Lemma 2.1 is what Obstruction 3.1 uses to
*refute* the route.
