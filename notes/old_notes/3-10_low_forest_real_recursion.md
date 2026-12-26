# The low/high partition on the real recursion: exact split and the \(N^{3/10+o(1)}\) rate

**Status: the exact partition and the \(N^{3/10+o(1)}\) low-side rate are verified on the
actual weighted-Sladkey recursion; the correction-specific partition identity remains the
open structural item.**

The hardest open interface for \(N^{3/10}\) is the partial-Riesz \(\leftrightarrow\)
low-forest transfer (`3-10_conditional_case.md` §5): is the low side an \(N^{3/10}\)
object, and is every high child cut at \(m>P\) represented exactly once? This note tests
the checkable parts on the **actual** recursion `cuberoot/weighted_sladkey.py` (which
computes \(A_n=\sum_{k\le n}(n{+}1{-}k)d(k)\), the Hoying sum / first Riesz mean, exactly),
not the idealized mediant tree.

Scripts: `notes/old_notes/q1_q2_scripts/transfer_check.py`, `tree_exponent.py`, `survival_cutoff.py`.

---

## 1. Method

Instrument the real recursion: at each node with products \(p=a_1b_1,\ q=a_2b_2\),
\(m=\min(p,q)\), apply the frontier cutoff — if \(m>P\), **cut** (evaluate the node's exact
contribution with the original uncut `SR`, add to a `cut` total, do not descend); if
\(m\le P\), process normally (a branch node pushes its two Farey-mediant children, a
terminal/fallback node is a low leaf). This routes the single exact recursion into a low
part and a cut part.

---

## 2. Exact partition (exact-once coverage) — verified

For every top region and every tested \(n\), with \(P=\lfloor n^{4/15}\rfloor\):
\[
\text{low total}+\text{cut total}=\text{full (uncut) }SR\text{ total}=A_n=\texttt{hoying\_sqrt}(n).
\]
Checked at \(n=10^9,10^{10},\dots,10^{13}\) (`transfer_check.py`): all exact. Because the
cut is applied at node entry and the descendants of a cut node are not separately visited,
the split is **prefix-closed**: every node is in exactly one part. So the \(m>P\) high
children are represented exactly once, with no drop or double-count — the "exact-once
coverage" obligation, on the real geometry.

Also verified: every low leaf has \(m\le P\) (the leaves inject into
\(\mathrm{pairs}(P)\)), and \(\sum_{\text{low leaves}}1/\sqrt m\) stays within the spine
note's injection bound \(4\sqrt P(1+\tfrac12\log P)\) (e.g. \(n=10^{13}\): \(490\le1081\)).

---

## 3. The low-side rate is \(N^{3/10+o(1)}\) — verified, with an honest polylog

Low-branch counts on the real recursion at \(P=\lfloor n^{4/15}\rfloor\):

| \(n\) | \(10^9\) | \(10^{10}\) | \(10^{11}\) | \(10^{12}\) | \(10^{13}\) | \(10^{14}\) |
|---|---|---|---|---|---|---|
| low branch | 357 | 931 | 2351 | 5775 | 14096 | 33747 |

A **pure** power fit gives exponent \(0.395\) — alarmingly above \(3/10\). But this is a
substantial polylog, not a true power: the two-parameter fit
\(\text{low}=C\,n^{\alpha}(\log n)^{\beta}\) gives
\[
\boxed{\ \alpha=0.295\approx\tfrac3{10},\qquad \beta\approx2.6\ }
\]
with residuals within \(0.5\%\), and \(\text{low}/[n^{3/10}(\log n)^{2.5}]\) is constant to
\(\pm1\%\) across all six decades. So the real-recursion low side is
\(n^{3/10}(\log n)^{\approx2.6}=N^{3/10+o(1)}\), exactly the spine-note rate. The total
uncut recursion is likewise \(n^{1/3}(\log n)^{c}=N^{1/3+o(1)}\) (`tree_exponent.py`).

**Honest caveat on the \(o(1)\).** The \(o(1)\) hides \((\log n)^{\approx2.6}\), a
non-trivial factor at practical \(n\): the low side only drops cleanly below the full
\(N^{1/3}\) recursion because \(1/3-3/10=1/30\) eventually beats the extra logs, which
needs fairly large \(n\). This matches the proof's \(+o(1)\) but is worth stating.

---

## 4. The survival termination is automatic for \(m\le P\)

The spine charge assumes low spines terminate at the certified fallback \(D\le0.62t\)
(\(n=t^3\)). Adding that as a second cutoff (`survival_cutoff.py`) changes the low-branch
count by **nothing** at every tested \(n\): the \(m\le P\) frontier already implies
\(D\le0.62t\) in this recursion (consistent with spine note §5.2.1, \(D\le9P=o(t)\)). So the
\(m\le P\) low forest is exactly the survival-pruned object the spine charge applies to — it
is not running deeper than the certified fallback.

---

## 5. What this does and does not establish

Establishes, on the real recursion geometry:
- the low/high split is exact and prefix-closed (every \(m>P\) child counted once);
- low leaves inject into \(\mathrm{pairs}(P)\); the injection sum is within bound;
- the low-branch count is \(N^{3/10+o(1)}\) (with the polylog made explicit);
- the \(m\le P\) forest terminates at the certified fallback automatically.

Does **not** establish (still open — the genuinely structural part):
- **Proxy vs actual.** This cuts the *full* \(A_n\) recursion at \(m>P\). The actual
  \(3/10\) algorithm's low side is the *smoothed-correction* forest, a different (and
  intended thinner) object. The test shows the proxy already has the right rate and an exact
  split, which is strong evidence, but the correction's low traversal producing exactly this
  forest is `3-10_conditional_case.md` §5.1 and is not tested here.
- **Dual identification.** That the cut part \(\sum_{m>P}\) equals the analytic
  restricted-divisor dual sum (`4-15_cellwise_cutoff_transfer.md` §5) — the high-side
  identity — is a separate open item; here the cut part is evaluated by the recursion
  itself, not by the dual.
- **Survival certificates per head** (spine note §5.2) for the correction heads.

Net: the combinatorial heart of the transfer — exact prefix-closed partition and an
\(N^{3/10+o(1)}\) low forest — holds on the real recursion. The remaining risk is the
correction-specific partition and the cut \(\leftrightarrow\) dual identification, which are
structural and need the smoothed-correction traversal, not just the exact recursion.
No Lean was modified.
