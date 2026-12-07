# Cellwise cutoff transfer (§56.4): exact decomposition and obstruction

## 0. Verdict

- The finite decomposition of the cut residual is explicit (Theorem A).
- Its head columns, combined over the spline components, are elementary plus a term with a simple rigorous bound (Theorem B). This needs no Bessel transform and no radial estimate.
- The statement "the high-\(m(F)\) part of the **local correction** is suppressed by the high-order filter" is **false** for the head: it still contains the partial Riesz block \(\mathcal R_A(T-1)\) (§4).
- The deeper cut cells are **not** identified with any transform. §56.4 is not proved, and \(N^{1/6+o(1)}\) is not established.

Numerical check for Theorem A: four small cases, \(s\in\{2,3,4\}\), \(T\le 20000\), exact equality, using whole root-node sums (not `truncRuns`); all had \(A_j=A\). Three further cases (\(T\le 2999\)) also gave exact equality, two of them with \(A_j-A=1\), exercising the moving-edge term.

Status labels: **[Lean, unbuilt]** written in Lean, not yet compiled; **[Lean]** existing theorem; **[paper]** proved here by hand; **[num]** also checked in exact rational arithmetic; **[heuristic]**; **[open]**.

## 1. Source cells

A node \(N=(w,h_N,c_1,c_2,F)\), \(F=((a_1,b_1),(a_2,b_2))\), \(a_1b_2-a_2b_1=1\), has region sum
\[\mathcal W_G(N)=\sum_{(x,y)\in\mathcal Z_n(N)}G(xy),\]
\[\mathcal Z_n(N)=\{(x,y)\in\mathbb Z^2:\ c_1<a_1x+b_1y\le c_1+w,\ \ c_2<a_2x+b_2y\le c_2+h_N,\ \ xy\le n\}.\]
The local coordinates are \(u=a_1x+b_1y-c_1\), \(v=a_2x+b_2y-c_2\). Positivity of \(x,y\) comes from the node invariants, not from this formula. **[Lean, unbuilt]** `mem_nodeCell`, `nodeWeightSum_eq_cellSum`.

The cut is on \(m(F)=\min(a_1b_1,a_2b_2)\), not on \(xy\).

### 1.1 Two defects in the existing split

`spline_trunc_split_exact_of_loop` is correct as an identity, but its "low" term is not a low-\(m\) object:

1. `truncRoots` tests `mIdx` only on children. Root \(a\) has \(m=a\), and every emitted root is stepped, including those with \(a>P\). There are of order \(n^{1/3}\) of them.
2. `genHalfPiece` contains `genS1`, the columns \(x<x_{\min}\asymp n^{1/3}\), whose quotient endpoints \(\lfloor n/x\rfloor\) are summed column by column.

So that output cannot be charged \(n^{1/6}\sqrt P\). The spine note §4 already assumes the roots are restricted to \(a\le P\). The fix is to stop the top loop after \(P\) steps. **[Lean, unbuilt]** `genTopLoop_mIdx`, `genHalf_decomp_upTo`, `cumSum_cutoff_split`.

### 1.2 The recursion must run once per truncated-power threshold

With a single recursion at \(n=T+sh\), strips and branch polygons contain points with \(T<xy\le n\), where \(\Phi_{s,h}(T-xy)\) is not one polynomial. Moment formulas do not apply to them. Run instead, for each \(j=0,\dots,s\),
\[r_j=T+jh,\qquad G_j(z)=(r_j-z)^s,\qquad n=r_j,\]
so each component is a single polynomial on its whole region. With \(\tilde c_j=c_j/(s!\,h^{s-1})\), \(c_j=(-1)^{s+j+1}\binom sj\big(\frac{s+1}{2}-\frac js\big)\),
\[\sum_{x,y\ge1}\Phi_{s,h}(T-xy)=\sum_{j=0}^s\tilde c_j\sum_{xy\le r_j}(r_j-xy)^s.\]

## 2. Theorem A: exact decomposition **[paper; num]**

Let \(s\ge2\), \(h\ge1\), \(P\ge1\), and for each \(j\):
\[x_{\min,j}=\min(\lceil(2r_j)^{1/3}\rceil,\lfloor\sqrt{r_j}\rfloor),\quad x_j=\lfloor\sqrt{r_j/(P+1)}\rfloor,\quad y_j=\lfloor r_j/x_j\rfloor,\quad A_j=x_j-1.\]
Assume \(x_j>x_{\min,j}\), so the loop emits exactly the roots \(a=1,\dots,P\). Put \(A=A_0\) and \(\mathrm{col}_j(x)=\sum_{1\le y\le r_j/x}(r_j-xy)^s\). Define

- \(\Delta_j=\sum_{x=x_{\min,j}}^{x_j-1}\sum_{y=1}^{(P+1)(x_j-x)+y_j}(r_j-xy)^s\) (polygon under the terminal line);
- \(S_{2,j}\) = `genS2`, \(E_j\) = the accumulated `genTopStrips` for \(a\le P\);
- \(Q_j\) = `genSquare`, the square \(x,y\le\lfloor\sqrt{r_j}\rfloor\);
- \(L_j,\ \mathcal C_j\) = value and cut list of `truncRoots` on the roots \(a\le P\).

Then
\[\boxed{\begin{aligned}
\sum_{x,y\ge1}\Phi_{s,h}(T-xy)={}&2\sum_{x\le A}\sum_{y\ge1}\Phi_{s,h}(T-xy)
&&\text{(head columns)}\\
&+2\sum_j\tilde c_j\sum_{A<x\le A_j}\mathrm{col}_j(x)&&\text{(moving column edges)}\\
&+\sum_j\tilde c_j\big(2(S_{2,j}+E_j-\Delta_j+L_j)-Q_j\big)&&\text{(polygons, square, low)}\\
&+2\sum_j\tilde c_j\sum_{M\in\mathcal C_j}\mathcal W_{G_j}(M)&&\text{(deeper cut cells)}.
\end{aligned}}\]
There is no other remainder.

**Proof.**
1. \(\mathrm{cumSum}=H+H-Q\) (`cumSum_eq_half_add_half_sub_square`).
2. \(H=S_1+S_2+S_3\), and the top loop with fuel \(P\) is exact (`genTopLoop_exact` holds for any fuel). Its terminal tail is \(S_3\) at slope \(P+1\).
3. The terminal line lies under the hyperbola (`sqrtState_line_le`), so \(S_1+\text{tail}=\sum_{x\le A_j}\mathrm{col}_j(x)-\Delta_j\) (`genS1_add_S3G_eq_head`).
4. Apply `truncRoots_exact` to the roots \(a\le P\).
5. Split \(x\le A_j\) at \(A\le A_j\) (`spline_head_moving_edge`) and use \(\sum_j\tilde c_j\,\mathrm{col}_j(x)=\sum_y\Phi_{s,h}(T-xy)\) (`pospart_sum`). ∎

The assembled statement is `spline_cut_residual` in `HigherSplineResidual.lean` **[Lean, unbuilt]**, with `cumSum_spline_eq_components` for the left side. There \(P\) of this note is the root count `K`; the descendant cutoff `P` is a separate argument (take them equal).

**Moving edges.** \(\sqrt{r_j/(P+1)}-\sqrt{r_0/(P+1)}\le sh/(2\sqrt{r_0(P+1)})\). When this is below 1, \(A_j-A\in\{0,1\}\), so there are at most \(s+1\) extra columns.

**Multiplicity.** The factor 2 is the half \(x\le\sqrt{r_j}\) and its transpose \((x,y)\mapsto(y,x)\); the overlap is the square, subtracted once. Cells are half-open in both Farey forms. Within one half, the branch proof (`nodeWeightSum_branch`) splits a region into the polygon and two disjoint child images, so strips, polygons, leaves and cut cells are disjoint by induction. **[paper]** Lean states this for every product-only weight, not for arbitrary point weights, so point-level disjointness is not itself formalized.

## 3. Theorem B: the head columns **[Lean identity, unbuilt; bound paper; num]**

With \(n'=s-1\),
\[\sum_{x\le A}\sum_{y\ge1}\Phi_{s,h}(T-xy)=\Big(\frac{T^2}{2}-\frac{n'(3n'+5)}{24}h^2\Big)H_A-\frac{TA}{2}+\frac{A(A+1)}{24}+\mathcal S_{\Phi,A}(T)\]
(`spline_head_columns`, from `spline_partial_riesz_identity`), and
\[\boxed{|\mathcal S_{\Phi,A}(T)|\le(s+1)\,h^2\Big(\frac{A}{\pi h}\Big)^{s+1}.}\]

**Proof of the bound.** In (54.9), use \(|B_{s+1}(\{u\})|\le 2(s+1)!\,\zeta(s+1)/(2\pi)^{s+1}\), \(\sum_j|c_j|\le 2^s(s+1)/2\), and \(\sum_{x\le A}x^s\le A^{s+1}\). This gives \(\tfrac{\zeta(s+1)}2(s+1)h^2(A/\pi h)^{s+1}\), and \(\zeta(s+1)<2\). ∎ **[Lean, unbuilt]** `abs_splineBernS_le` in `HigherSplineTailBound.lean` (via `abs_bernoulliFun_le`).

**Choice of cut.** \(|\mathcal S|<1/8\) whenever \(A\le\pi h\,(8(s+1)h^2)^{-1/(s+1)}\). With the §56 scales this holds for some \(P=N^{4/s+o(1)}=N^{o(1)}\). It is **not** guaranteed at \(P=P_h=\lceil N/h^2\rceil\), where \(A\approx h\) and the bound is only about \(h^2\pi^{-(s+1)}\), which is large for \(s\approx\sqrt{\log\log N}\). The low-side charge becomes \(N^{1/6+2/s+o(1)}\), still \(N^{1/6+o(1)}\).

## 4. The local correction is not suppressed

Let \(\mathcal Q_\infty\) be the correction, so \(R_1(T-1)=\sum\Phi-\mathcal Q_\infty\). Its head columns are, by `splineQ_signed_expanded`,
\[-\mathcal Q_A(T)=\mathcal R_A(T-1)-\Big(\text{elementary terms of Theorem B}\Big)-\mathcal S_{\Phi,A}(T).\]
So
\[\underbrace{\Phi\text{-head}}_{\text{elementary}+\mathcal S}\;-\;\mathcal Q_A=\mathcal R_A(T-1).\]

- The filter acts on \(\widehat\Phi\) only. The correction's transform is \(\widehat\Phi+1/(4\pi^2\xi^2)\), and the ramp term has no high-order decay.
- With two mirror halves, \(2\mathcal R_A\) (equivalently \(2\mathcal B_A\) plus elementary terms) survives in \(R_1\). The head contains nothing that cancels it. This is a tautology of \(R_1=\sum\Phi-\mathcal Q_\infty\), not a cancellation.
- \(A=N^{1/2-o(1)}\), and \(\mathcal R_A\) is the head of the target's own recursion. Nothing in the repository evaluates it in \(N^{1/6+o(1)}\). No lower bound is claimed.

**Example [num].** \(T=20000,\ s=12,\ h=60,\ A=30\): \(\mathcal S\approx-3.7\times10^{-9}\), while \(\mathcal Q_A\approx-2.50\times10^5\).

So "split the correction at \(m=P\), charge the low part, suppress the high part" does not work. The suppression is available for \(\sum\Phi\), which was already the smooth side.

## 5. The deeper cut cells **[open]**

What remains in \(\sum\Phi\) is \(2\sum_j\tilde c_j\sum_{M\in\mathcal C_j}\mathcal W_{G_j}(M)\).

- Each \(M\) is a parallelogram clipped by the hyperbola (§1), with \(m(M)>P\).
- **Cut sets depend on \(j\).** The trees for different thresholds need not agree. A single component \((r_j-xy)^s\) has no filter; cancellation is only in the combination over \(j\). Independent per-threshold cutting (needed for polynomiality, §1.2) therefore separates exactly the terms that must be combined.
- **[heuristic]** Every fraction strictly inside the Farey interval of \(M\) is \((\alpha a_1+\beta a_2)/(\alpha b_1+\beta b_2)\), so its product exceeds \(2P\). The saddles inside a cut cell should then be filtered for the combined weight \(\Phi\). Turning this into a bound needs a common cell family for all \(j\) and exact Euler–Maclaurin terms on the two straight edges.
- The number of cut cells is at most twice the number of low branches. Meeting the target needs an \(N^{o(1)}\) evaluation per cell (or in aggregate). None exists.

## 6. Remaining obligations for \(N^{1/6+o(1)}\)

1. A common (threshold-independent) cut-cell family, with the drift between thresholds written as explicit strips, at every depth.
2. An evaluation of the combined cut cells: main term, edge terms, filtered remainder.
3. A route to \(R_1\) that does not require \(\mathcal R_A\) with \(A=N^{1/2-o(1)}\) (§4). As posed, the correction decomposition does not provide one.
4. Survival hypotheses for the per-threshold low spines.
5. Bit complexity: precision for \(H_A\) and for the cancellation in \(\sum_j\tilde c_j\).
   (Point-level disjointness of the cells is also still unformalized.)
6. The radial estimate (7.1), where the high-slope cone is still used. Theorem B does not need it. It was not investigated here.
