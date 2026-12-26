# The \(4/15\) branch-spine charge

## 0. Main result and status

This note isolates a stronger low-side estimate than the fallback-only estimate in the proof ledger.

The key observation is that the branch nodes of the Farey recursion do not need to be charged by the crude bound
\[
\#\{\text{branches}\}\leq 2\#\{\text{all leaves}\}.
\]
Instead, partition the branch nodes into maximal smaller-product spines. On a left spine the first product \(p\) is fixed; on a right spine the second product \(q\) is fixed. The other product grows by at least \(\sqrt m\) in square-root scale at every step, where \(m=\min(p,q)\).

The existing survival results show that an active spine reaches a fallback at a node with determinant
\[
D\leq \frac{62}{100}t,\qquad n=t^3.
\]
Consequently, a spine with smaller product \(m\) has length
\[
O\!\left(\frac{\sqrt t}{\sqrt m}\right)
=O\!\left(\frac{n^{1/6}}{\sqrt m}\right).
\]
The existing prefix-antichain injection for fallback leaves then gives the same divisor-pair sum as the fallback-work estimate.

**Proved conditional theorem.** If the low-side correction traversal has the same smaller-product spine structure, if every nontrivial low-side spine is certified by the existing survival-to-fallback theorem, and if its fallback leaves have \(m\leq P\), then both its branch count and its total fallback work are
\[
O\!\left(n^{1/6}\sqrt P\log(2P)\right).
\]
For \(P\asymp n^{1/5}\), this is \(O(n^{4/15}\log n)\). The polynomial-weight evaluator from the companion note adds only a polylogarithmic factor per node/column.

This does **not** yet prove that the compact-bump correction's low/high split satisfies those hypotheses. In particular, the exact mapping of the omitted \(m>P\) subtrees to the compact-bump dual expansion remains an end-to-end obligation.

---

## 1. Farey spines and their exact growth

Let \(F\) be a Farey node with products
\[
p=F.p,\qquad q=F.q,\qquad
D=F.D=p+q+K,\qquad K^2=4pq+1.
\]
For positive \(p,q\), equality \(p=q\) is impossible. Thus exactly one child preserves the smaller product:

- if \(p<q\), the left child has products \((p,D)\) and preserves \(m=p\);
- if \(q<p\), the right child has products \((D,q)\) and preserves \(m=q\).

Call this the **smaller-product child**. A maximal spine follows that child for as long as the current node branches. Its smaller product \(m\) is constant along the spine. The other child has new smaller product \(m'=\max(p,q)>m\), so it either starts a distinct low-side spine (if \(m'\leq P\)) or is cut into the high side (if \(m'>P\)).

The exact facts are already in Sladkey/Spine.lean and Sladkey/SurvSpineCross.lean:

- Farey.leftChild_m and Farey.rightChild_m identify the preserved smaller product;
- spineW_left_pq says \(p\) is constant on a left spine;
- spineW_right_pq says \(q\) is constant on a right spine;
- spineW_left_sqrt_growth and spineW_right_sqrt_growth give the strict growth below.

### Lemma 1.1 (square-root growth on a left spine)

Let
\[
F_j=\operatorname{spineW}(F,\mathrm{left},j).
\]
Then \(p(F_j)=p(F)=m\), and
\[
\sqrt{q(F_{j+1})}>
\sqrt{q(F_j)}+\sqrt m.
\]
Consequently, for every \(k\geq1\),
\[
\sqrt{q(F_k)}>\sqrt{q(F_0)}+k\sqrt m
\geq k\sqrt m.
\]

**Proof.** The product recurrence is
\[
q(F_{j+1})=p(F_j)+q(F_j)+K(F_j).
\]
The determinant identity gives
\[
K(F_j)>2\sqrt{p(F_j)q(F_j)}.
\]
Therefore
\[
q(F_{j+1})
>p+q+2\sqrt{pq}
=(\sqrt p+\sqrt q)^2.
\]
Taking square roots proves the one-step inequality. Induction proves the final bound. \(\square\)



### Lemma 1.3 (the branch tree partitions into smaller-product spines)

At every branch node with \(p\ne q\), exactly one child preserves \(m\), and the other child strictly increases \(m\). Along the preserving child the same direction remains the smaller-product direction:

- if \(p<q\), the left child has products \((p,D)\), with \(p<D\), so the next smaller-product child is again left;
- if \(q<p\), the right child has products \((D,q)\), with \(q<D\), so the next smaller-product child is again right.

Therefore the branch nodes of any rooted binary recursion forest partition uniquely into maximal consecutive runs of smaller-product-child edges. Each such run is one maximal smaller-product spine. The non-spine child of a branch either starts a new spine or is cut when its new \(m\) exceeds \(P\).

This is a purely combinatorial decomposition; it does not require the two endpoint recursion trees to be identical.

### Lemma 1.2 (square-root growth on a right spine)

Let \(F_j=\operatorname{spineW}(F,\mathrm{right},j)\). Then \(q(F_j)=q(F)=m\), and
\[
\sqrt{p(F_{j+1})}>
\sqrt{p(F_j)}+\sqrt m.
\]
Hence
\[
\sqrt{p(F_k)}>k\sqrt m.
\]

**Proof.** This is the transposed product recurrence
\[
p(F_{j+1})=p(F_j)+q(F_j)+K(F_j)
\]
and the same determinant inequality. \(\square\)

---

## 2. Length of a spine ending at the certified fallback

Write \(n=t^3\), with \(t>0\). The existing theorems left_spine_fallback and right_spine_fallback (and their wide/small-head variants) produce a fallback endpoint \(F_k\) on an active spine with
\[
D(F_k)\leq \frac{62}{100}t.
\tag{2.1}
\]
The endpoint statement is explicit in SurvSpineIter.lean and SurvSpineIter2.lean; the numerical determinant estimate is D_le_of_cross in SurvCrossSize.lean.

### Theorem 2.1 (spine-length bound)

Suppose a left or right smaller-product spine starts with smaller product \(m\geq1\), contains exactly \(k\) branch nodes, and its first non-branch node is the certified fallback \(F_k\) satisfying (2.1). Then
\[
\boxed{\quad
k<\sqrt{\frac{62t}{100m}}
<\frac{\sqrt t}{\sqrt m}.
\quad}
\tag{2.2}
\]

**Proof, left case.** Lemma 1.1 gives
\[
k\sqrt m<\sqrt{q(F_k)}.
\]
Since \(q(F_k)<D(F_k)\),
\[
k\sqrt m<\sqrt{D(F_k)}
\leq\sqrt{\frac{62}{100}t}.
\]
Divide by \(\sqrt m\). The right case follows from Lemma 1.2 and \(p(F_k)<D(F_k)\). \(\square\)

Since \(n=t^3\),
\[
\sqrt t=n^{1/6}.
\]
Thus each such spine contributes fewer than
\[
\frac{n^{1/6}}{\sqrt m}
\tag{2.3}
\]
branch nodes. This is the same \(m\)-weight as the existing per-fallback work estimate.

**Important distinction.** The theorem bounds the *number of branch nodes along one maximal smaller-product spine*. It does not bound the number of spines. That count is supplied by the fallback injection below.

---

## 3. Charge all low-side spines to fallback leaves

Represent a node by its root/path pair \(x=(s,\ell)\), as in Chain.lean, and let \(F_x=\operatorname{nodeF}(x)\). For a finite fallback set \(S\), the repository already proves:

1. AntiCh S: no fallback leaf is a strict path-prefix ancestor of another fallback leaf;
2. spineIdx_injOn: the smaller-product vector and its left/right slot are injective on S;
3. spineIdx_m: the product of the two coordinates of the spine index equals \(F_x.m\);
4. spineIdx_mem: if \(F_x.m\leq P\), the vector belongs to pairs P.

The pair set is
\[
\operatorname{pairs}(P)
=\{(b,a):1\leq b\leq a,\ ab\leq P\}.
\]
The Boolean slot records left versus right. Therefore, for any fallback prefix-antichain S with \(m(F_x)\leq P\),
\[
x\longmapsto \operatorname{spineIdx}(F_x)
\]
injects S into \(\operatorname{pairs}(P)\times\{\mathrm{left},\mathrm{right}\}\).

### Lemma 3.1 (reciprocal-square-root charge)

For such an S,
\[
\boxed{
\sum_{x\in S}\frac1{\sqrt{m(F_x)}}
\leq
4\sqrt P\left(1+\frac12\log P\right).
}
\tag{3.1}
\]

**Proof.** By spineIdx_m, the summand for x is \(1/\sqrt{ab}\) for its image \((b,a,\mathrm{slot})\). Injectivity and nonnegativity let us enlarge the sum to the whole pair set with both Boolean slots:
\[
\sum_{x\in S}\frac1{\sqrt{m(F_x)}}
\leq
2\sum_{(b,a)\in\operatorname{pairs}(P)}\frac1{\sqrt{ab}}.
\]
The existing Count.sum_pairs_inv_sqrt_le theorem bounds the last pair sum by
\[
2\sqrt P\left(1+\frac12\log P\right).
\]
This gives (3.1). \(\square\)

### Theorem 3.2 (total low-side branch count)

Assume:

- every nontrivial low-side maximal smaller-product spine ends at a fallback leaf;
- the endpoint satisfies (2.1);
- the collection of fallback endpoints is a prefix-antichain;
- every such endpoint has \(m\leq P\);
- the low-side branch nodes are partitioned by their maximal smaller-product spines, as in Lemma 1.3.

Then the total number \(B_{\mathrm{low}}\) of low-side branch nodes satisfies
\[
\boxed{
B_{\mathrm{low}}
\leq
4n^{1/6}\sqrt P
\left(1+\frac12\log P\right).
}
\tag{3.2}
\]

**Proof.** Lemma 1.3 partitions the low-side branch nodes by maximal smaller-product spines. By hypothesis each such nontrivial spine ends at one fallback leaf, and different spines have different endpoints. If \(k_x\) is the number of branch nodes on the spine ending at fallback leaf x, Theorem 2.1 gives
\[
k_x<\frac{n^{1/6}}{\sqrt{m(F_x)}}.
\]
Sum this over the fallback leaves and apply Lemma 3.1. \(\square\)

This estimate includes the long one-child portions of the binary recursion tree. It avoids the invalid shortcut of bounding all branch nodes by the number of low-m leaves while silently dropping high-m siblings.

---

## 4. Combine branch and fallback work

The already-recorded fallback theorem (Theorem 7.2 of the proof ledger) says that, under the existing SL/DL hypotheses, a fallback prefix-antichain with \(m\leq P\) has total fallback work
\[
F_{\mathrm{low}}
\leq
\frac{4.8}{c}\,n^{1/6}\sqrt P
\left(1+\frac12\log P\right).
\tag{4.1}
\]
The new estimate (3.2) charges branch nodes at precisely the same scale.

The polynomial-weight evaluator from the companion note evaluates each branch polygon with \(\operatorname{poly}(d)\) moment operations and each terminal/fallback column with \(\operatorname{poly}(d)\) operations, where \(d=O((\log n)^2)\). Thus the arithmetic overhead per branch or per fallback-axis unit is a fixed polylogarithmic factor.

Terminal/empty children created off a spine cost at most a constant number of node operations each. There are at most two children per branch node, so their constant bookkeeping is absorbed by the branch count. Initial roots must be charged separately; for the standard root family
\[
F_s=((s+1,1),(s,1)),
\]
restricting low roots to \(m(F_s)=s\leq P\) gives at most P roots.

### Corollary 4.1 (conditional low-side operation count)

Under the spine/fallback hypotheses of Theorem 3.2 and the fallback-work hypotheses of (4.1), the low-side evaluator with polynomial degree \(d=O((\log n)^2)\) has operation count
\[
T_{\mathrm{low}}
\ll
\operatorname{polylog}(n)
\left[
n^{1/6}\sqrt P\left(1+\log(2P)\right)+P
\right].
\tag{4.2}
\]

For
\[
H=\lfloor n^{2/5}\rfloor,\qquad
P=\left\lceil\frac{n}{H^2}\right\rceil\asymp n^{1/5},
\]
we have
\[
n^{1/6}\sqrt P\asymp n^{1/6+1/10}=n^{4/15},
\qquad P\asymp n^{1/5}.
\]
Therefore
\[
\boxed{
T_{\mathrm{low}}=n^{4/15+o(1)}.
}
\tag{4.3}
\]

This is the desired low-side exponent, including branch nodes, not merely fallback leaves.

---

## 5. What must still be proved for the compact-bump correction

The preceding result is conditional on transferring existing single-target survival certificates to the **actual local correction traversal**. The following are the remaining interfaces.

### 5.1 Exact low/high frontier

At a branch with \(p<q\), the left child preserves \(m=p\), while the right child has smaller product \(m'=q\). At a branch with \(q<p\), the right child preserves \(m=q\), while the left child has \(m'=p\).

Thus the smaller-product child stays on the low spine. The other child either:

- has \(m'\leq P\), in which case it starts another low-side maximal spine; or
- has \(m'>P\), in which case it belongs to the high-side region.

The exact correction partition must prove that all contributions from the second type are represented exactly once by the high-side compact-bump dual expansion, with the \(m'>M_H\) tail bounded by the existing dual truncation estimate. This is not implied by Farey monotonicity alone.

### 5.2 Survival hypotheses at every low-spine head

The existing left_spine_fallback / right_spine_fallback results require certified head data (off-invariant, entry estimates, determinant/curvature bounds, and the appropriate wide/small-head alternatives). The full root-loop analysis constructs these data for the original evaluator. The local correction traversal must show that every active low-side spine head inherits the same hypotheses, or supply a direct replacement.

Once that is done, the existing fallback theorem supplies the endpoint \(D\leq0.62t\) used in Theorem 2.1.

### 5.3 The fallback cutoff

The low traversal must stop before expanding a non-spine child with \(m'>P\). Along a smaller-product spine, \(m\) is invariant, so this cutoff does not change the spine whose length is charged in Theorem 2.1. The high-side routine must take responsibility for every omitted subtree.

### 5.4 Pairing the two compact-bump endpoints

The local correction uses two one-sided pieces separated at \(k=\bar x\), and its exact support is \((s-L)^2<k<(s+L)^2\). The two polynomial approximants from the previous note are rational-polynomial weights up to a certified uniform error. The actual implementation still needs to establish that the two one-sided product regions are disjoint, cover the support with the chosen half-open convention, and are traversed without duplicated branch/root work.

### 5.5 Bit complexity and rounding

The polylogarithmic moment and Chebyshev-coefficient construction must be implemented with certified intervals. The resulting local correction error, centre displacement, dual truncation, Hankel/K2 remainder, and quadrature error must be combined below the final \(1/2\) rounding margin.

---

## 6. Updated proof status

The work completed by this note is the branch-spine estimate:
\[
\text{fallback work}
\quad+\quad
\text{branch count}
\quad\ll\quad
n^{1/6}\sum_{\substack{a,b\geq1\\ab\leq P}}\frac1{\sqrt{ab}}
\quad\ll\quad
n^{1/6}\sqrt P\log P.
\]
At \(P=n^{1/5}\), both terms are \(n^{4/15+o(1)}\).

The remaining central problem is no longer “how do we count the branch nodes?” in isolation. It is:

> Prove that the compact-bump correction's exact low/high partition yields a low forest whose maximal smaller-product spines satisfy the existing survival-to-fallback certificates, and that every non-spine child cut at \(m>P\) is covered by the high-side dual sum.

That is the next theorem to attack.


### 5.2.1 The low-head scale hypotheses follow from \(m\le P\)

There is a useful strengthening of the preceding transfer obligation. The numerical hypotheses in the existing left_spine_fallback2 and right_spine_fallback2 theorems are automatic for every low-side head once its wide-context head certificate is known.

Suppose a positive Farey node \(F\) has \(p,q\le P\). Since
\[
K^2=4pq+1\le4\max(p,q)^2+1
 <(2\max(p,q)+1)^2
\]
and \(K\) is an integer,
\[
K\le2\max(p,q)\le2P.
\]
Thus
\[
D(F)=p+q+K\le4P.
\]
The child determinant formulas from Basic.lean give
\[
D(F_{\rm L})=4p+2K+q\le9P,\qquad
D(F_{\rm R})=p+2K+4q\le9P.
\tag{5.3}
\]

For the standard root \(F_s=((s+1,1),(s,1))\),
\[
m(F_s)=s,\qquad D(F_s)=4s+2\le6P
\quad (1\le s\le P).
\tag{5.4}
\]
At a branch with \(p<q\), the non-spine child is the right child and its new smaller product is \(q\); at a branch with \(q<p\), the non-spine child is the left child and its new smaller product is \(p\). If that child is retained on the low side, its new smaller product is at most \(P\), so both parent products were at most \(P\), and (5.3) applies. Hence every low-side spine head, whether an initial root or a retained non-spine child, satisfies
\[
m(F)\le P,\qquad D(F)\le9P.
\tag{5.5}
\]

Now put \(n=t^3\). If
\[
P\le\frac{9}{10^7}t,
\tag{5.6}
\]
then for a left smaller-product spine \(p=m\) and
\[
p\le\frac9{10^7}t,\qquad
D\le9P\le\frac{81}{10^7}t
 <\frac9{10^6}t.
\]
These are exactly the two scale inequalities required by left_spine_fallback2; the right-spine case is identical with \(q=m\) and right_spine_fallback2. The remaining numerical side conditions \(n\ge10^6\), \(t\ge800\) hold for sufficiently large \(n\).

The head hypotheses are supplied by the existing context machinery, with one explicit type conversion that must not be skipped:

- The exact theorem \`rootLoopHeadLimit_spec\` gives
  \[
  t/11\leq\operatorname{rootLoopHeadLimit}(t).
  \]
  Since \(P\leq(9/10^7)t<t/11\), every standard root \(1\leq s\leq P\) is in the certified head interval.
- \`rootLoop_dimensions_of_small\`, applied with \(s\leq P\leq(9/10^7)t\), gives positive root width and height. Then \`rootLoop_head_rootDataWide\` gives \`RootDataWide\` at that root.
- \`RootDataWide\` is not literally \`RootData\): its allowed root range is wider (\(s+1\leq t/10\), rather than \(s+1\leq t/10000\)). But for these low roots the stronger inequality follows:
  \[
  s+1\leq (9/10^7)t+1\leq t/10000
  \]
  once \(t\geq10091\). Unpack the \`RootDataWide\` witness and reuse its exact integer fields; the only changed hypotheses are \(220\leq t\Rightarrow6\leq t\) and this sharper \(s+1\) bound. This yields \`RootData\`, hence both \`LeftHeadG\` and \`RightHeadG\` at the root.
- For a non-root head, the parent/branch/\`OffInv\`/positive-\(p,q\)/\(D\geq6\) clauses in \`LeftHeadWideG\` and \`RightHeadWideG\` are already exactly the non-root clauses in \`LeftHeadG\` and \`RightHeadG\`. No root conversion is needed.
- \`lctxWideG_head\`, \`rctxWideG_head\`, \`lctxWideG_extend\`, and \`rctxWideG_extend\` propagate the corresponding source-spine contexts through actual \`step\` branches. After converting a low root's \`RootDataWide\` head to \`RootData\`, the wide contexts can be read as ordinary \`LCtxG\`/\`RCtxG\` contexts with the same paths and branch equalities.

Thus every low-side spine head that is either a standard root \(s\leq P\) or an off-spine child of a retained source branch has the exact \`LeftHeadG\`/\`RightHeadG\` data consumed by \`left_spine_fallback2\`/\`right_spine_fallback2\`. This closes the *head-type* and *numerical-scale* obligations for a pruned subforest of the original step tree. The remaining transfer is to prove that the compact-correction band traversal is exactly such a pruned subforest, and that every omitted child is supplied by the high-side dual term.

For completeness, the asymptotic comparison in (5.6) can be made explicit. For \(n\geq6\),
\[
H=\lfloor n^{2/5}\rfloor\geq\tfrac12n^{2/5},
\qquad
P=\left\lceil\frac{n}{H^2}\right\rceil\leq4n^{1/5}+1\leq5n^{1/5}.
\]
Thus it is enough that
\[
n^{2/15}\geq \frac{50\,000\,000}{9},
\]
which ensures \(P\leq(9/10^7)n^{1/3}=(9/10^7)t\). In particular this same inequality implies \(t\geq10091\), so the \(+1\) in the root conversion \(s+1\leq t/10000\) is absorbed. Since \(P<t/11\leq\operatorname{rootLoopHeadLimit}(t)\), every low root is actually in the certified root-head interval.

Finally, for the target choice \(H=\lfloor n^{2/5}\rfloor\),
\[
P=\left\lceil\frac{n}{H^2}\right\rceil\asymp n^{1/5}
=o(n^{1/3})=o(t).
\]
So (5.6) holds for all sufficiently large \(n\). No new exponent loss is incurred by the root/head survival hypotheses.


## 7. Fixed-many thresholds: the low-side trees need not be paired

There is a useful simplification for the compact-bump application. The correction profile is split at its single kink \(\bar x\), and each one-sided piece is approximated by a polynomial:
\[
P_-(k)\quad\text{on }(x_-,\bar x],
\qquad
P_+(k)\quad\text{on }(\bar x,x_+).
\]
For exact integer cutoffs put
\[
a_- = \lfloor x_-\rfloor,\qquad m_0=\lfloor\bar x\rfloor,
\qquad b_+=\lceil x_+\rceil-1.
\]
Then the two disjoint integer bands are \(a_-<xy\le m_0\) and \(m_0<xy\le b_+\). Each band sum is a difference of two cumulative polynomial-weighted sums. Explicitly,
\[
\sum_{a_-<xy\le m_0}P_-(xy)
=\mathcal W_{P_-}(m_0)-\mathcal W_{P_-}(a_-),
\]
where
\[
\mathcal W_P(r)=\sum_{x,y\ge1,\ xy\le r}P(xy).
\]
The upper half is \(\mathcal W_{P_+}(b_+)-\mathcal W_{P_+}(m_0)\). Thus exactly four cumulative threshold evaluations suffice.

For each threshold \(r\), run the **same deterministic low-\(m\) truncation independently**:

- begin at the standard root family;
- at a node \(F\), continue the ordinary Sladkey step only if \(m(F)=\min(F.p,F.q)\le P\);
- if a child has \(m>P\), cut it and assign its entire contribution to the high-\(m\) residual;
- keep all children with \(m\le P\).

Because \(m\) is constant along the smaller-product child and strictly increases along the other child, this cut is prefix-closed along every non-spine direction. Every retained maximal smaller-product spine has fixed \(m\le P\); by the existing survival-to-fallback theorem it ends at a fallback. Its fallback leaves form a prefix-antichain, and the root/path injection applies exactly as in §§1--4.

All four integer thresholds lie in the same scale range. Indeed \(x_-=(s-L)^2\), \(\bar x=s^2+L^2\etaVar\), and \(x_+=(s+L)^2\), with \(L=H/(4\sqrt N)\) and \(H\asymp N^{2/5}\), so for sufficiently large \(N\),
\[
N/2\le a_-,m_0,b_+\le2N.
\]
For each such threshold \(r\), put \(t_r=r^{1/3}\). Since \(P\le5N^{1/5}\) and \(t_r\ge(N/2)^{1/3}\), the low-head scale condition
\[
P\le \frac9{10^7}t_r
\]
holds for all sufficiently large \(N\), uniformly in the at most four choices of \(r\). The RootData / LeftHeadG / RightHeadG context construction is therefore applied separately at each threshold; no head certificate is transferred between the \(n_0\) and \(n_1\) trees.

Thus the conditional \(4/15\) estimate applies **separately to each threshold**:
\[
T_{\mathrm{low}}(r)
\ll \operatorname{polylog}N\,
N^{1/6}\sqrt P\log(2P).
\]
The number of thresholds is at most four, independent of \(N\), so their combined low-side cost remains
\[
\boxed{T_{\mathrm{low,total}}
=O\!\left(N^{1/6}\sqrt P\,\operatorname{polylog}N\right)
=N^{4/15+o(1)}.}
\tag{7.1}
\]

This is important: **the \(4/15\) low-side theorem does not require a paired recursion tree.** Pairing may still save constants, but it is not needed for the exponent. The independent-threshold method also avoids the one-sided branch/leaf mismatch problem for the low-side cost itself.

There are two conditions that remain explicit:

1. the polynomial-weight evaluator must support cumulative \(\mathcal W_P(r)\) with the same branch/strip geometry and a \(\operatorname{polylog}N\) overhead, as established algebraically in the companion polynomial-weight note;
2. for each threshold, every high child cut at \(m>P\) must be evaluated exactly once by a separately proved high-\(m\) routine.

The second condition is still the main unresolved one. The compact-correction Fourier transform gives a smooth dual component with \(N^{1/5}\operatorname{polylog}N\) candidate stationary modes, but the algebraic kink term is a root-half Riesz mean. The present note does not identify that high-\(m\) residual with the smooth dual component.

