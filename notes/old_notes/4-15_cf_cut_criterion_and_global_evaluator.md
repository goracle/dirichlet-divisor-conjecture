# Certifying the path cut criterion, and what its interval structure does not buy

**Verdict: go on the criterion, no-go on a route below \(N^{1/3}\) through it.**

Three outcomes, two of which correct the previous note.

**1. The criterion is now proved, not measured, and the thresholds are \(O(1)\) (§1).** The
node offsets \(c_1,c_2\) *cancel identically* in exactly the four combinations the recursion
tests. Writing \(p=a_1b_1\), \(K=a_1b_2+a_2b_1\), \(D=(a_1+a_2)(b_1+b_2)\),
\[
U_F=\Big\lfloor\sqrt{\tfrac{(K+2p)^2n_1}{D}}\Big\rfloor,\quad
V_F^{\,i}=\mathrm{flms}\big(K(U_F\!+\!i),\,(U_F\!+\!i)^2-4pn_1,\,2p\big),\quad
\theta_F^L=U_F+V_F^{0},\quad \theta_F^R=U_F+1+V_F^{1},
\]
and the descent at \(F\) is **exactly**
\[
\text{left}\iff a_1x+b_1y\le U_F\ \wedge\ a_3x+b_3y>\theta_F^L,\qquad
\text{right}\iff a_2x+b_2y\le V_F^{1}\ \wedge\ a_3x+b_3y>\theta_F^R,
\]
absorbed otherwise. Two `isqrt` and two `flms` per node, from the Farey pair and \(n_1\) alone
— better than the \(O(\mathrm{polylog})\) asked for. Validated: **0 discrepancies** against the
traversal on all 42 / 80 / 150 / 272 retained nodes, and the path test reproduces the recursion
with **0 mismatches on every forest band point** at \(N=10^{9},\dots,10^{12}\).

**2. The separate left/right thresholds are needed, and the mediant side test is wrong (§1.3).**
\(\theta^L\ne\theta^R\) in general, so they must not be merged. And item 1 of the assignment is
**disproved**: \(a_3x\le b_3y\) is *not* the side test. It disagrees with the exact test
\(a_1x+b_1y\le U_F\) on **150 / 227 / 365 / 613** band points. The previous note's (2.2) is
withdrawn, and with it the description of the descent as "the continued fraction of \(y/x\)":
the path lives in the Stern–Brocot tree, but the branching rule is a linear form in the
*original* Farey vectors, not a slope comparison against the mediant.

**3. The \(O(P\log P)\) boundary-layer claim was false, and also unnecessary (§2).** Her
counterexample reproduces exactly: at \(N=10^{6}\) the line \(5x+2y=6326\) carries **8** band
points at \(F=((3,1),(2,1))\), not one. The correct law, from the tangent-cap normal form, is
\(\Theta(1+\sqrt{\Delta/D})\) — predicted 7.77 for her case against 8 actual. Aggregated over
the retained family the layer has \(N^{3/10+o(1)}\) points (measured 822 → 10 831), which would
exceed the budget by \(N^{1/30}\). **But no case is ambiguous:** \(\theta^L,\theta^R\) are exact
integers, so all 8 of her points are decided (all survive, 4 left and 4 right, all landing
directly in cut cells). The layer exists; the ambiguity does not.

**4. The tangent-cap intervals are clean and cover almost nothing (§3).** The caps are
**pairwise disjoint** (0 overlaps out of 12 403 pairs at \(10^{12}\)) and cover **2.8–4.0 %** of
the forest \(x\)-range and 8–19 % of its points. So the cut set is the complement of a disjoint
family of \(O(P)\) short intervals covering ~97 % of the range: evaluating it is evaluating
essentially the whole weighted short-interval divisor sum, which is the reduction of
[the previous note](4-15_global_cut_residual_arithmetic.md) §3.A in new coordinates.

This yields the sharpest architectural statement so far:

> **The \(D\)-frontier truncation is a net loss.** It removes ~3 % of the \(x\)-range and ~8 %
> of the band points, cutting the node count from \(N^{1/3}\) to \(N^{1/5+o(1)}\), but it
> leaves a residual of \(\Theta(\Delta\log N)=N^{2/5+o(1)}\) points. Since
> \(N^{2/5}>N^{1/3}\), truncating and then enumerating the residual is *worse* than not
> truncating. The frontier does not reduce work; it defers it into a harder object.

Scripts: [`correction_region_scripts/cf.c`](correction_region_scripts/cf.c),
[`correction_region_scripts/cf2.c`](correction_region_scripts/cf2.c). No Lean.

---

## 1. The exact criterion

### 1.1 The offsets cancel (proved)

`stepCore` computes `u4 = u4Raw n - c1` and `v_i = Vfloor n (u4+i) - c2`, and
`Paired/GeneralWeightPartition.lean` reads the children's regions in their own charts. Writing
the child conditions out (previous note (2.1)) gives thresholds
\(A_F=c_1+c_2+u_4+v_4\) and \(B_F=c_1+c_2+u_4+1+v_5\) and side tests \(u\le u_4\),
\(v\le v_5\). Each of these groups an offset with the quantity it was subtracted from:

> **Proposition 1.1 (proved, by cancellation).** With \(t=a_1x+b_1y\), \(s=a_2x+b_2y\),
> \(r=t+s=a_3x+b_3y\), and \(U_F,V_F^{0},V_F^{1}\) as displayed above:
> \[
> u\le u_4\iff t\le U_F,\qquad
> v\le v_5\iff s\le V_F^{1},\qquad
> A_F=U_F+V_F^{0},\qquad
> B_F=(U_F+1)+V_F^{1}.
> \]

*Proof.* \(u=t-c_1\) and \(u_4=\texttt{u4Raw}(n_1)-c_1\), so \(u\le u_4\iff t\le
\texttt{u4Raw}(n_1)=U_F\); and \(U_F\) is defined from the Farey data alone, since
\(\texttt{u4Raw}=\mathrm{isqrt}\big((K+2p)^2n_1/D\big)\). Next \(c_1+u_4=U_F\) and
\(c_2+v_4=\mathrm{flms}(K\,t,\,t^2-4pn_1,\,2p)\big|_{t=U_F}=V_F^{0}\), because
`Vfloor` evaluates at \(t=u_4+c_1=U_F\) and then subtracts \(c_2\). Hence
\(A_F=(c_1+u_4)+(c_2+v_4)=U_F+V_F^{0}\). The same computation at \(t=U_F+1\) gives
\(c_2+v_5=V_F^{1}\), so \(v\le v_5\iff s\le V_F^{1}\) and
\(B_F=(c_1+u_4+1)+(c_2+v_5)=(U_F+1)+V_F^{1}\). \(\blacksquare\)

So every quantity in the descent test is a function of \((a_1,b_1,a_2,b_2)\) and \(n_1\) only.
Nothing in it refers to \(c_1,c_2,w,h\), and nothing requires knowing how the node was reached.
This is the content of the criterion; the previous note's \(T_F+\delta_F\) was a numerical
shadow of it.

> **Theorem 1.2 (the path criterion).** Let \((x,y)\) lie in the rectangle of a top-level root
> \(F_0\). Descend: at \(F\), go left if \(t\le U_F\) and \(r>\theta_F^L\); else right if
> \(s\le V_F^{1}\) and \(r>\theta_F^R\); else \((x,y)\) is absorbed into \(F\)'s branch region.
> Stop at the first child with \(D>P\): that child is the cut cell. Each step costs two
> `isqrt` and two `flms`.

### 1.2 The upper caps

The exact child regions also carry upper caps \(r\le c_1+c_2+h\) (left) and
\(r\le c_1+c_2+w\) (right), which do *not* cancel. Measured over the whole retained family at
\(N=10^{9},\dots,10^{12}\): **0 nodes at which either cap could exclude anything**
(consistent with the earlier 0/11 498 827 for the upper \(s\)-edge in
[the offset note](4-15_Dfront_offset_aggregation.md)). Theorem 1.2 therefore omits them, and
this omission is **experimentally validated, not proved** — the one remaining gap in an
otherwise proved statement. It is the natural next lemma.

### 1.3 The side test is not the mediant comparison (disproved)

\(t\le U_F\) and \(a_3x\le b_3y\) are half-planes with different normals, \((a_1,b_1)\) versus
\((a_3,-b_3)\); they agree only away from a lens at the mediant tangency. Measured
disagreements on forest band points:

| \(N\) | \(10^{9}\) | \(10^{10}\) | \(10^{11}\) | \(10^{12}\) |
|---|---|---|---|---|
| mediant comparison vs \(t\le U_F\) | 150 | 227 | 365 | 613 |

Both of my earlier statements of the criterion used the mediant form; it happened to give 0
end-to-end mismatches at \(10^{11}\) because a wrong side choice at one node is often repaired
downstream, but it is not the rule the recursion applies. **Withdrawn.**

### 1.4 Validation of Theorem 1.2

`cf.c`: walks the retained family computing both the traversal values and the intrinsic ones,
then classifies every forest band point twice — once by the exact recursion, once by
Theorem 1.2 using no rectangle data after the root.

| \(N\) | \(P\) | retained nodes | \(U_F\) | \(V_F^1\) | \(\theta^L\) | \(\theta^R\) | path test vs recursion | \(\theta^L\!-\!T_F\) | \(\theta^R\!-\!T_F\) |
|---|---|---|---|---|---|---|---|---|---|
| \(10^{9}\)  | 64  | 42  | 0 bad | 0 bad | 0 bad | 0 bad | **0 mismatches** | 0 (all 42)  | 0 (all 42)  |
| \(10^{10}\) | 100 | 80  | 0 bad | 0 bad | 0 bad | 0 bad | **0 mismatches** | 0 (all 80)  | 0 (all 80)  |
| \(10^{11}\) | 159 | 150 | 0 bad | 0 bad | 0 bad | 0 bad | **0 mismatches** | 0 (all 150) | 0 (all 150) |
| \(10^{12}\) | 252 | 272 | 0 bad | 0 bad | 0 bad | 0 bad | **0 mismatches** | 0 (all 272) | 0 (all 272) |

On item 2 of the assignment: within the **retained family** the offset is identically \(0\), not
\(\{0,1\}\). The previous note's \(\{0,1\}\) came from recording at top-level roots whose own
mediant product already exceeds \(P\) — nodes that are cut cells themselves and not members of
the retained family. The question is moot in any case: Proposition 1.1 gives the thresholds
exactly, so no offset rule is required, and none is assumed.

**`poststrip` is not modelled by Theorem 1.2.** Points removed by `strip1`/`strip2` are
classified as stripped by the recursion and are invisible to the path test: 20 / 13 / 0 / 22
points at the four scales. This is a genuine gap, small but not proved small; a correct
evaluator must treat the strips separately, as the existing architecture already does.

## 2. The boundary layer: her count is right, my bound was wrong twice

### 2.1 The test case, traced

\(N=10^{6}\), \(H=251\), \(n_0=999\,749\), \(n_1=1\,000\,252\), \(P=16\),
\(F=((3,1),(2,1))\), \((a_3,b_3)=(5,2)\), \(D=10\), \(T_F=\lfloor2\sqrt{Dn_1}\rfloor=6325\).
The line \(5x+2y=6326\) carries exactly the eight band points listed in the assignment —
reproduced digit for digit. Traced through the recursion (`cf2.c 1e6 case`):

- \(\theta_F^L=\theta_F^R=6325\), so every one of the eight has \(r=6326>\theta\) and
  **survives**; none is absorbed.
- Four go left \((616,1623),(618,1618),(620,1613),(622,1608)\) and four go right
  \((642,1558),(644,1553),(646,1548),(648,1543)\).
- All eight land **directly in a cut cell**: child \(D=24\) on the left, \(D=21\) on the right,
  both \(>P=16\). The node \(F\) is a top-level root, so there are no preceding mediants to
  survive.

So the layer is genuinely 8 points at this node, and all 8 are unambiguous.

### 2.2 The correct count law (proved)

Using the tangent-cap normal form of
[the tangent-cap note](4-15_farey_tangent_cap_count.md) §1 in the form
\(4D\,xy=\ell^2-g^2\) with \(\ell=a_3x+b_3y\) and \(g=a_3x-b_3y\): on the line \(\ell=\)const
the lattice points step by \((b_3,-a_3)\), so \(g\) runs over an arithmetic progression of
modulus \(2D\). The band \(n_0<xy\le n_1\) reads
\[
\ell^2-4Dn_1\ \le\ g^2\ <\ \ell^2-4Dn_0 ,
\]
two intervals in \(g\) (one per sign). Hence

> **Proposition 2.1.** The number of band points on the line \(a_3x+b_3y=\ell\) is
> \[
> \frac{\sqrt{\ell^2-4Dn_0}-\sqrt{(\ell^2-4Dn_1)^+}}{D}+O(1)
> \;=\;\Theta\!\Big(1+\sqrt{\tfrac{\Delta}{D}}\Big)\quad\text{at }\ell=T_F+1 ,
> \]
> since there \(\ell^2-4Dn_1=O(\sqrt{Dn_1})\) and \(\ell^2-4Dn_0=4D\Delta+O(\sqrt{Dn_1})\).

Her case: \(\ell^2-4Dn_1=8196\), \(\ell^2-4Dn_0=28\,316\), so \(|g|\in[90.5,168.3)\) in an AP
of modulus 20, predicting **7.77** against **8** actual. The crude form \(2\sqrt{\Delta/D}\)
gives 14.18, an upper bound. **My \(O(1)\)-per-node-per-side claim is false**: I had confused
the number of *columns* at which a \(\pm1\) shift could flip a verdict with the number of
*points* on a line of constant \(r\).

### 2.3 Aggregate cost, had the layer been ambiguous

Summing Proposition 2.1 over the retained family (`cf.c`, exact per-node evaluation):

| \(N\) | \(10^{9}\) | \(10^{10}\) | \(10^{11}\) | \(10^{12}\) |
|---|---|---|---|---|
| points on \(r=T_F+1\), summed | 822.2 | 1 926.8 | 4 472.4 | 10 831.3 |

The per-decade ratios are 2.34, 2.32, 2.42. The derived form is
\(\sum_{D\le P}2^{\omega(D)}\sqrt{\Delta/D}\asymp\sqrt{\Delta P}\log P\), i.e.
\(N^{1/5}\cdot N^{1/10}\cdot\log=N^{3/10+o(1)}\); the measured values sit within a factor 2 of
\(\sqrt{\Delta P}\log P\) and the drift above \(N^{0.3}\) is the log. So pointwise resolution of
an ambiguous layer would cost
\[
N^{3/10+o(1)}\quad\text{against a budget of } N^{4/15},\qquad
\text{excess } N^{3/10-4/15}=N^{1/30},
\]
exactly the excess the assignment anticipated.

### 2.4 Why that cost is not incurred

Proposition 1.1 gives \(\theta_F^L,\theta_F^R\) as exact integers in \(O(1)\), so the threshold
bit is resolved **once per node** and no point is ever in doubt. The distinction the assignment
draws is the right one, and it falls on the favourable side: the ambiguous layer is large, the
threshold is cheap, and the layer never has to be summed.

Were a layer ever to need summing, §5.3 of the tangent-cap note is the right instrument: for
fixed \(\ell\), \(xy\) is a quadratic in the layer parameter \(k\), so a polynomial weight of
degree \(d\) sums over a whole layer in \(\mathrm{poly}(d)\) operations regardless of how many
points it holds. That remains unavailable for the correction weight as such, for the reason in
[the previous note](4-15_global_cut_residual_arithmetic.md) §3.D — the algebraic kink is not a
bounded-degree spline, and replacing it changes the object. The layer-moment method is not
needed here, so the kink question does not arise in Part 2.

## 3. Moving tangent-cap intervals

### 3.1 The exact interval description (proved)

Fix \(m\) and intersect each half-plane of Theorem 1.2 with \(xy=m\). Each linear form
\(\alpha x+\beta y\) restricted to the hyperbola is the convex function
\(\alpha x+\beta m/x\), so \(\{\alpha x+\beta y\le\gamma\}\) is a single closed \(x\)-interval
with endpoints \(\big(\gamma\pm\sqrt{\gamma^2-4\alpha\beta m}\big)/(2\alpha)\), empty when
\(\gamma^2<4\alpha\beta m\). Hence, with
\[
X_F^{\pm}(m)=\frac{\theta_F\pm\sqrt{\theta_F^{\,2}-4Dm}}{2a_3},
\]
the node's three sets on \(xy=m\) are
\[
\text{left}=I_F^{U}(m)\setminus\big[X_F^{L-},X_F^{L+}\big],\qquad
\text{right}=I_F^{V}(m)\setminus\big[X_F^{R-},X_F^{R+}\big],\qquad
\text{absorbed}=\text{the rest of the node},
\]
where \(I_F^U,I_F^V\) are the \(x\)-intervals of \(t\le U_F\) and \(s\le V_F^{1}\). The
absorbed set is a union of \(O(1)\) \(x\)-intervals per node, moving smoothly with \(m\) —
\(X_F^\pm\) has derivative \(O(\sqrt{D/m}\,/a_3)\) in \(m\), so over the whole band each
endpoint moves by \(O(\Delta\sqrt{D/N}/a_3)\), i.e. \(O(N^{1/15})\) in \(x\)-units. The
side restrictions are essential and were omitted from the assignment's statement: without
\(I_F^U,I_F^V\), the cap alone is not the absorbed set.

### 3.2 The caps are disjoint, and they cover almost nothing

`cf2.c`, at the band midpoint \(m\):

| \(N\) | forest \(x\)-range | caps | total cap length | coverage | overlapping pairs |
|---|---|---|---|---|---|
| \(10^{9}\)  | 18 468  | 19  | 708    | 3.83 % | **0** of 171 |
| \(10^{10}\) | 60 809  | 44  | 2 427  | 3.99 % | **0** of 946 |
| \(10^{11}\) | 198 685 | 93  | 7 837  | 3.94 % | **0** of 4 278 |
| \(10^{12}\) | 644 361 | 158 | 17 974 | 2.79 % | **0** of 12 403 |

Answering items 2–5 of Part 3.

- **Structure (item 2): a disjoint family**, as one expects since each cap sits inside its own
  node and the nodes tile. So no inclusion–exclusion is needed, and the union is a sorted list
  of \(O(P)\) intervals with endpoints given in closed form by §3.1.
- **Divisor sums over the intervals (item 3): no.** Summing \(c_{s,L}(m)\) over divisors of
  \(m\) inside the caps is, by §3.1, exactly \(\sum_F\mathcal B_F\) — the branch term, which
  the existing `Moment6` algebra already evaluates in \(O(1)\) per node. The interval picture
  reproduces the complement identity, it does not extend it. And counting divisors of a single
  \(m\) in an interval has no known route that avoids factoring \(m\); there is no floor-sum or
  multipoint identity for it, because the constraint is on the *divisors* of \(m\), not on a
  residue or a quotient.
- **Batching across \(m\) (item 4): the endpoints move smoothly, but the divisor sets do not.**
  \(X_F^\pm(m)\) is smooth and cheap, so generating the intervals for all \(\Delta\) values of
  \(m\) is free; what is needed is \(\#\{x\mid m:x\in I\}\), and consecutive \(m\) have
  arithmetically unrelated divisor sets. This is the trap the assignment names: the endpoints
  being cheap is not a speedup.
- **Comparison with the \(N^{1/3}\) recursion (item 5): the caps hold 3 % of the range.** So
  the cut set is ~97 % of the forest range, and evaluating it is evaluating the full weighted
  short-interval divisor sum — the reduction of the previous note, now with a quantitative
  measure of how little the truncation removes.

### 3.3 The architectural consequence

| object | cost |
|---|---|
| untruncated Farey recursion (no residual) | \(N^{1/3+o(1)}\) |
| truncated at \(D\le P\): node evaluations | \(N^{1/5+o(1)}\) |
| the residual it creates, enumerated | \(N^{2/5+o(1)}\) |
| budget | \(N^{4/15}\) |

Since \(N^{2/5}>N^{1/3}\), **truncation plus residual enumeration is strictly worse than not
truncating.** The \(D\)-frontier is only worth having if the residual is evaluated
sublinearly in its own size, and §3.2 says the residual is asymptotically the whole problem.
This is the clearest statement of where the architecture stands, and it is consistent with the
earlier finding that the low side handles 1.24 % → 0.42 % of band points.

## 4. Frequency side

Not derived, and nothing is claimed. The specific obstruction, stated precisely enough to be
attacked:

The survival indicator of Theorem 1.2 is a **conjunction along a path** — \((x,y)\) is cut iff
*no* ancestor absorbs it. Under the correspondence \((j,k)=(b_3,a_3)\), \(D=jk\), the condition
is the absence of any \((j,k)\) with \(jk\le P\) on the point's own Stern–Brocot path whose
threshold test fails. A B-process or Poisson transform acts termwise on a sum over modes; a
path-conjunction is not a character, not multiplicative in \(D\), and not a function of the
mode index alone, since which \((j,k)\) lie on the path depends on \((x,y)\). So there is no
termwise insertion of the indicator into the mode sum, and the two natural repairs both fail
for recorded reasons: expanding the conjunction by inclusion–exclusion over ancestors
reintroduces the \(O(P\log P)\) node family with signs and no amplitude decay, and dropping
the path restriction is exactly the path-free cap condition of §3, which returns the branch
term. The cutoff mismatch of
[the correspondence note](4-15_cut_to_dual_index_correspondence.md) §3 is unchanged: the Farey
frontier retains ~23× as many nodes as the dual cutoff, with 97 % of retained nodes carrying a
mediant beyond it. The partial-Riesz-mean circularity check of that note's §1 applies to any
candidate, and I have no candidate to apply it to.

## 5. Verdict

**Go** on the criterion. Theorem 1.2 is proved (modulo the upper-cap omission of §1.2 and the
`poststrip` gap of §1.4, both explicitly flagged), costs \(O(1)\) per node, needs no rectangle
data, and reproduces the recursion exactly on every forest band point at four scales. It is a
usable theorem and the right thing to formalise when Lean work resumes.

**No-go** on a route below \(N^{1/3}\) through its interval structure. The caps are disjoint
and closed-form, and they cover 3 % of the range; summing over them is the branch term we can
already compute; and the complement — the cut set — is the weighted short-interval divisor sum.
Nothing in Parts 1–3 moves the exponent, and §3.3 shows the truncation itself is a net loss at
these parameters.

**Honest ledger, unchanged:** low side \(N^{4/15+o(1)}\) **conditional**; initial strip
**unresolved**; high side **unresolved**; full \(N^{4/15}\) **not established**; the \(3/10\)
result unaffected.

## 6. Strongest remaining lemma

Unchanged from the previous note, and now sharper about what it must beat:

> **Target Lemma.** Evaluate
> \(\sum_{n_0<m\le n_1}c_{s,L}(m)\,d_{\rm forest}(m)\), kink intact, in
> \(O(\Delta^{2/3+o(1)})=O(N^{4/15+o(1)})\).

By §3.3 the thing to beat is \(N^{1/3}\), not \(N^{2/5}\), and by §3.2 the cut/branch split
does not help: 97 % of the object is the divisor sum itself. Theorem 1.2 contributes the one new
handle — an \(O(1)\)-per-node, offset-free description of the indicator — but §4 shows the
transform that would exploit it is still missing.

## 7. Status of claims

- **Proved:** Prop. 1.1 (offset cancellation; the four intrinsic quantities); Theorem 1.2
  modulo §1.2 and §1.4; Prop. 2.1 (the layer count law); the interval description §3.1.
- **Disproved:** the mediant comparison as the side test (§1.3, 150–613 counterexamples); the
  \(O(P\log P)\) boundary-layer bound (§2.2, her 8-point case plus Prop. 2.1); the merging of
  \(\theta^L\) and \(\theta^R\) into one threshold.
- **Validated exactly, zero violations:** intrinsic vs traversal thresholds on 544 retained
  nodes; the path test against the recursion on all 439 534 forest band points across four
  scales; cap disjointness (0 of 17 798 pairs).
- **Experimentally validated, not proved:** the upper caps never binding (§1.2); the cap
  coverage 2.8–4.0 %; \(\theta-T_F=0\) on the retained family.
- **Empirical scaling:** the layer aggregate \(N^{3/10+o(1)}\) (822 → 10 831 over four scales,
  derived form \(\sqrt{\Delta P}\log P\)).
- **Not claimed:** any frequency-side identity (§4); any lower bound against all algorithms.
- **Withdrawn and kept withdrawn:** the positivity argument of
  `4-15_Dfront_offset_aggregation.md` §5.1; the \(4p\mid t^2-z^2\) sufficiency claim of
  `4-15_fixed_p_root_batch_geometry.md` §3.3; and now (2.2) and the \(O(P\log P)\) layer claim
  of `4-15_global_cut_residual_arithmetic.md` §2.
