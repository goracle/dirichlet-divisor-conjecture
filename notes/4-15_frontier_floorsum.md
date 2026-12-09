# Cut-frontier floor-sum representation and aggregate count

Follow-up to `4-15_cellwise_cutoff_transfer.md` §7. Question: is there an exact quotient-block or floor-sum
representation of the high-cell ramp sum, per Farey cell and for the whole cut frontier, whose aggregate
cost beats \(N^{1/3}\)?

Labels: **[paper]** proved here by hand; **[repo]** follows from a theorem already in the repository (with its
cited inputs); **[heur]** asymptotic estimate, not proved; **[open]**. No Lean is attached to this note.

## 0. Verdict

- Exact one-cell and frontier representations exist (Theorems 1, 2). They use only the primitives the recursion already
  uses (linear floor sums, \(\lfloor T/x\rfloor\), integer square roots). **[paper]**
- **No quotient sharing between cells.** For \(x<\sqrt T\) all quotients \(\lfloor T/x\rfloor\) are distinct, so every
  quotient block is a single column (Prop. 3). **[paper]**
- **Endpoint sharing is real but only constant-factor.** Adjacent cells in a run share their boundary column (the sum
  telescopes) and, on a spine, one lattice-line family (its isqrt data is reused at most twice) (Prop. 4). **[paper]**
- After telescoping, the whole frontier equals \(R\) differences of the partial column sum \(G\) plus Euclid-type
  corrections (Theorem 2). \(G\) is exactly the partial Riesz block \(\mathcal R_A\) of §4. The representation moves
  the cost there; it does not remove it.
- Aggregate count: the cut subtrees cost \(\Theta(N^{1/3}\log N)\) in the repository's own recursion **[repo]**, and
  that cost sits at the *finest* cells (smaller product \(m\asymp N^{1/3}\)), about \(N^{1/3}\log N\) of them with
  \(O(1)\) lattice points each. Cell-local line evaluation is worse (\(\approx N^{2/5}\) **[heur]**).
- Conclusion: this family bottoms out at \(N^{1/3+o(1)}\). It gives no route to \(4/15\) or \(1/5\) unless a
  mechanism that sums *across* cells (exponential-sum type) is added. Floor sums and quotient blocks do not
  supply one.

## 1. The quantity

Write \(T\) for the ramp threshold and \(\Phi_x(y)=Ty-\tfrac{x\,y(y+1)}{2}=\sum_{y'=1}^{y}(T-xy')\).
By §7.2 the coupled cut residual is
\[
S_{\rm cut}(T)=\sum_{M\in\mathcal C}\ \sum_{(x,y)\in\mathcal Z(M)}(T-xy),\qquad
\mathcal Z(M)=\{c_1<a_1x+b_1y\le c_1+w,\ c_2<a_2x+b_2y\le c_2+h,\ xy\le T\}.
\]
The ramp vanishes for \(T<xy\le n\), so the cell is cut at \(T\), not at the run's \(n\). The cell lines
come from the run's geometry, the hyperbola from \(T\). Positivity of \(x,y\) comes from node invariants, as in §1.

## 2. One cell: Theorem 1 **[paper]**

For integer \(x\) set
\[
\lambda(x)=\max\big(\lfloor\tfrac{c_1-a_1x}{b_1}\rfloor,\lfloor\tfrac{c_2-a_2x}{b_2}\rfloor\big),\quad
\kappa(x)=\min\big(\lfloor\tfrac{c_1+w-a_1x}{b_1}\rfloor,\lfloor\tfrac{c_2+h-a_2x}{b_2}\rfloor\big),
\]
\(U(x)=\min(\kappa(x),\lfloor T/x\rfloor)\). Since \(y\) is an integer, \(c<ax+by\le c+w\iff
\lfloor\frac{c-ax}{b}\rfloor<y\le\lfloor\frac{c+w-ax}{b}\rfloor\). Hence
\[
W(M)=\sum_{x:\,U(x)>\lambda(x)}\big[\Phi_x(U(x))-\Phi_x(\lambda(x))\big].
\]
**Theorem 1.** The \(x\)-axis splits into at most \(14\) integer intervals on each of which \(U\) and \(\lambda\)
are each one fixed linear floor or \(\lfloor T/x\rfloor\). The breakpoints are integers found with one integer
square root each. Consequently
\[
W(M)=\mathrm{Lin}(M)+\mathrm{Hyp}(I_M),\qquad
\mathrm{Hyp}(I)=\sum_{x\in I}\Phi_x(\lfloor T/x\rfloor)=G(\max I)-G(\min I-1),
\]
with \(G(X)=\sum_{x\le X}\Phi_x(\lfloor T/x\rfloor)\), \(I_M\) the set of columns whose top lattice point lies in \(M\)
(at most two intervals), and \(\mathrm{Lin}(M)\) a signed sum of \(O(1)\) terms \(\sum_x x^i\lfloor(\alpha x+\beta)/\gamma\rfloor^j\),
\(i+j\le3\). Each is \(O(\log)\) arithmetic operations by the Euclid-type recursion.

*Proof.* \(\lfloor\min(f,g)\rfloor=\min(\lfloor f\rfloor,\lfloor g\rfloor)\) and the same for \(\max\). So every selector
switches exactly where the real functions cross. Line against line is linear in \(x\). Line against hyperbola is
\(\ell(x)x\le T\), a quadratic inequality in integer \(x\), solved by integer square root. On a piece with
\(U\ge\lambda\) forced by the real inequality, \(\sum_{y=\lambda+1}^{U}=\Phi_x(U)-\Phi_x(\lambda)\) separates, and
\(\Phi_x(f)=Tf-\tfrac12xf^2-\tfrac12xf\) gives the stated floor-sum shapes. Columns with real \(T/x<\ell(x)\)
are empty. The counts \(14\), \(2\) are crude. ∎

**Equivalent line form.** On lattice line \(t=a_1x+b_1y\) the cell's points are those with
\(v\in(c_2,c_2+h]\) and \(xy\le T\), and the cut points are
\(\lfloor\frac{Kt-\sqrt{t^2-4pT}}{2p}\rfloor\) type values. Summing over \(t\in(c_1,c_1+w]\) costs \(O(w)\) isqrts.
The dual form costs \(O(h)\). This is exactly the repository's fallback (`stepCore`: cost \(1+\min(w,h)\)), so the
one-cell representation adds no primitive beyond `floorLinSqrt` and the Euclid sums.

## 3. The frontier: Theorem 2 **[paper]**

The cut cells partition the cut region, so the sets \(I_M\) are pairwise disjoint (a column's top point lies in at
most one cell). Let \(U_\cup=\bigsqcup_M I_M=\bigsqcup_{r=1}^{R}[A_r,B_r]\) (maximal integer runs). Then
\[
\boxed{S_{\rm cut}(T)=\sum_{M\in\mathcal C}\mathrm{Lin}(M)+\sum_{r=1}^{R}\big[G(B_r)-G(A_r-1)\big],\qquad R\le 14\,|\mathcal C|.}
\]
Adjacent cells in a run therefore share their boundary column and the whole sum telescopes to \(2R\) values of
\(G\). The first sum costs \(O(|\mathcal C|\log)\).

**What \(G\) is.** \(G(X)=\sum_{x\le X}\sum_{y}(T-xy)_+\) is the head-column sum of §3 and the partial Riesz block of §4.
The identity is therefore a reduction of \(S_{\rm cut}\) to partial Riesz sums at the run endpoints. It is not an evaluation.
Both sides are of size about \(T^{3/2}\) while \(S_{\rm cut}\) is far smaller, so the representation is a large cancellation.

## 4. Quotient blocks: Prop. 3 **[paper]**

**Proposition 3.** If \(x(x+1)<T\) then \(\lfloor T/(x+1)\rfloor<\lfloor T/x\rfloor\).

*Proof.* \(T/x-T/(x+1)=T/(x(x+1))>1\), so the floors differ. ∎

So within \(x\le\sqrt T\) there are no quotient blocks: no two columns, hence no two cells, share a quotient value, and
\(\mathrm{Hyp}(I)\) by blocks costs \(|I|\). The transposed half is symmetric (rows against columns), and rows are
the larger set for \(x<\sqrt T\), so there is no better axis.

**[heur]** Arc length of a cut cell with smaller product \(\mu\): \(\Delta x\approx x/(2\mu)\). Summed over cut cells
this is a constant fraction of the arc, so \(|U_\cup|=\Theta(\sqrt T)\). Block evaluation of the frontier costs
\(\Theta(\sqrt T)\), worse than the baseline, on top of the cancellation above.

## 5. What neighbouring cells share: Prop. 4 **[paper]**

On a left spine with fixed form \(f_1\) and far endpoints \(f_2^{(k)}\), the off-spine right child is
\(M_k=(f_2^{(k+1)},f_2^{(k)})\) (from `rightChild` and the mediant recursion), so \(M_{k+1}=(f_2^{(k+2)},f_2^{(k+1)})\)
has \(f_2^{(k+1)}\) as its \(v\)-form while \(M_k\) has it as its \(u\)-form. They use the same line family
\(a'x+b'y\), the same product \(p'=a'b'\) and the same global line indices. The value \(\sqrt{t^2-4p'T}\) for a line \(t\)
is computed once and used by both cells (one cell sees the line's near root, the other the far root).

- Reuse factor is at most \(2\) per family on a spine, so caching saves a constant, not an exponent.
- Quotient intervals are not shared (Prop. 3). Endpoint columns are shared only through the telescoping in Theorem 2.
- Across different spines, a family appears as a form of \(O(1)\) cut cells. **[paper sketch]** At a low node at most one
  child is cut, and for a fixed endpoint \(f\) with product \(>P\) the chain nodes with partner product \(\le P\) are at most one
  (the partner's \(\sqrt q\) grows by at least \(\sqrt{p_f}>\sqrt P\) per step).

## 6. Aggregate operation count

**6.1 Cell counts and sizes.** **[heur]** (curvature estimates, comparable forms).
Cut cells hang off low spines (smaller product \(m\le P\), \(k\)-th off-spine cell has \(\mu\approx k^2m\)). Per scale
\(\mu\in[Y,2Y]\), \(Y\ge P\):
\[
\#\text{cells}\asymp\sqrt{PY}\log P,\qquad \text{area}\asymp\frac{T}{48\,\mu^3},\qquad \text{sides}\asymp\sqrt T\,\mu^{-3/2}.
\]
Area: sagitta \(T\Delta x^2/(4x^3)=T/(16x\mu^2)\), times \(\tfrac23\Delta x\). Total cells up to \(Y=N^{1/3}\): \(\sqrt{P N^{1/3}}=N^{4/15}\) at \(P=N^{1/5}\), matching
the branch count (3.2) of the spine note. Total lattice points in cut slivers \(\asymp T/P^2=N^{3/5}\).

**6.2 Finishing cut cells with the existing recursion.** **[repo]** The run tally is additive over the step tree,
and the cut subtrees are the subtrees below the frontier. So
\[
\sum_{M\in\mathcal C}\mathrm{cost}(\mathrm{run}\ M)=\mathrm{total}-\mathrm{low}.
\]
- Upper: total \(=O(N^{1/3}\log N)\) (`sladkey_total_theta_root`, cited inputs (DL), (SL)).
- Lower: every primitive pair \(y=(a,b)\) with \(ab\le X\asymp N^{1/3}\) carries a fallback leaf of work
  \(\ge\kappa_0\sqrt t\,(ab)^{-1/2}\) (`run_fallback_lower'`, cited inputs `hφ`, `hwork`), the leaves are distinct
  (`lower_sum`), and \(m\) is nondecreasing along paths, so every such leaf with \(ab>P\) lies below the frontier.
  With \(\sum_{y\in V}(ab)^{-1/2}\ge\tfrac1{16}\sqrt X\ln X\) and the low part \(\le4\sqrt P(1+\tfrac12\ln P)\) (Lemma 3.1):
  \[
  \mathrm{cost}(\text{cut subtrees})\ \ge\ \kappa_0\sqrt t\,\Big(\tfrac1{16}\sqrt X\ln X-4\sqrt P\big(1+\tfrac12\ln P\big)\Big)=\Omega(N^{1/3}\log N).
  \]
- So the cut part is \(\Theta(N^{1/3}\log N)\) and the \(N^{4/15}\) low part is lower order.

**6.3 Where the cost sits.** Work from spine heads with smaller product \(m\le Y\) is
\(\asymp N^{1/6}\sqrt Y\log Y\) for \(Y\ge P\) (upper by Lemma 3.1 with \(P\to Y\); lower from the same injection). It
is geometric in \(\sqrt Y\): a fixed fraction of the total comes from \(m\in(X/16,X]\), i.e. cells of area
\(O(1)\), about \(N^{1/3}\log N\) of them. Their points are sparse and their residue data (\(\{T/x\}\) against a
rational line) are independent from cell to cell.

**6.4 Cell-local line evaluation.** **[heur]** Cost \(\min(w,h)\asymp\sqrt T\mu^{-3/2}\) per cell:
\(\sum_{\text{scales}}\sqrt{PY}\,\sqrt T\,Y^{-3/2}\asymp\sqrt{T/P}\) (at \(Y=P\)) \(=N^{2/5}\) at \(P=N^{1/5}\). Worse
than \(N^{1/3}\), so recursion below the frontier is the better cell evaluator.

**6.5 Tradeoff.** **[heur]** Suppose some evaluator costs \(E(A)=A^{\theta}\) for a cell of area \(A\) and the
low recursion is cut at \(P=N^{y}\). Then the cost exponent is \(\max\big(\tfrac y2+\tfrac16,\ y+\theta(1-3y)\big)\) if \(\theta\ge\tfrac16\),
and \(\tfrac y2+\tfrac16\) if \(\theta<\tfrac16\), the latter with the cell sum dominated by the finest cells.
For \(\theta\ge\tfrac13\) the optimum is \(y=\tfrac13\), exponent \(\tfrac13\); for \(\tfrac16<\theta<\tfrac13\) it is
\(y=0\), exponent \(\theta\), i.e. treating the whole region as one cell. So cell-by-cell evaluation helps below
\(N^{1/3}\) only if the cell evaluator is itself better than the whole-problem evaluator on a region of that area. The
decomposition adds nothing in that regime. The \(4/15\) and \(1/5\) targets would need \(E(A)\) at a smaller exponent than
the known whole-problem evaluator on a cell of the same area.

## 7. Consequence for the roadmap

1. Floor-sum and quotient-block evaluation of the cut frontier is exact (Theorems 1, 2), has no quotient sharing
   (Prop. 3), at most a factor \(2\) in shared isqrt data (Prop. 4), and costs \(N^{1/3+o(1)}\) through the
   recursion (§6.2), with the cost carried by about \(N^{1/3}\log N\) area-\(O(1)\) cells.
2. The remaining path to \(4/15\) or \(1/5\) is a *collective* evaluation of the sparse near-hyperbola points of the
   high cells. By Theorem 2 that is equivalent to evaluating \(G\) (the partial Riesz block of §4) at \(2R\)
   endpoints. Nothing in the floor-sum calculus does this.
3. Recommended: stop spending time on refinements of the high-cell geometry for the *unsmoothed* ramp, as in §7.6.
   Smoothing helps only on the spectral side, and §7.3 shows that side returns \(R_1\) itself.

## 8. Open or unproved in this note

- 6.1, 6.4, 6.5 are asymptotic curvature estimates, not theorems. The constants \(14\), \(48\) are not sharp.
- 6.2 inherits the cited inputs of `sladkey_total_theta_root` and `run_fallback_lower'`.
- Cut cells with unequal forms (not off-spine at depth \(k\ge2\)) were not separately analysed in 6.1.
- Point-level disjointness of the cells (needed for the disjointness of the \(I_M\)) is the unformalized item already
  listed in the cut-residual note §6.
