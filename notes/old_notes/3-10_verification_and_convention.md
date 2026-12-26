# Verification of the \(N^{3/10}\) route, and the block-convention reconciliation

**Status: computational verification + convention reconciliation. Not a proof.**
This is a companion to [3-10_conditional_case.md](3-10_conditional_case.md). It does
three things that note's handoff asked for: (a) reconcile the block convention used in
[4-15_q1_q2_phase_aggregation.md](4-15_q1_q2_phase_aggregation.md) with Li's contiguous
normalized blocks; (b) check the load-bearing cost claims in exact/high-precision
arithmetic; (c) confirm that \(N^{4/15}\) remains blocked for the reason already recorded.
The conditional analytic obligations in `3-10_conditional_case.md` §5–6 are unchanged and
still open, so \(N^{3/10}\) stays conditional.

Scripts (in `notes/old_notes/q1_q2_scripts/`, raw outputs alongside):
`stride_curvature.py`, `r3_vs_r4.py`, `restricted_cubic.py`, `small_shells_and_balance.py`.
All quantizations use a certified half-integer guard; 0 ambiguities in every run.

---

## 1. Block convention: contiguous normalized blocks (the reconciliation)

`3-10_conditional_case.md` §4 uses Li's **contiguous** blocks with a **normalized**
parameter:
\[
b=B+j,\quad j=0,\dots,K-1,\qquad t=\tfrac jK\in[0,1),\qquad
\phi(t)=2\sqrt{Na(B+Kt)}=\sum_{\nu}\alpha_\nu t^\nu,\quad
\alpha_\nu=2\sqrt{NaB}\binom{1/2}{\nu}\Big(\tfrac KB\Big)^\nu.
\tag{1.1}
\]
The coefficients \(\alpha_\nu\) carry \((K/B)^\nu\), but **\(t\) runs over \([0,1)\)**, so the
dropped \((R{+}1)\)-th term is \(\le|\alpha_{R+1}|\) (its value at \(t\approx1\)), not
\(|\alpha_{R+1}|K^{R+1}\). For \(R=3\) this gives the curvature condition
\[
|\alpha_4|=\tfrac{5}{64}\sqrt{NaB}\,(K/B)^4\ll1
\iff \boxed{Na\,K^{8}\ll B^{7}}.
\tag{1.2}
\]

The prompt that launched `4-15_q1_q2_phase_aggregation.md` instead wrote the block as
\(S(a,B,K)=\sum_{t=0}^{K-1}W(a(B+Kt))\,e(2\sqrt{Na(B+Kt)})\) — i.e. an **integer index
\(t=0,\dots,K-1\) with stride \(K\)** (\(b=B+Kt\) increments by \(K\)). Read literally this
is a different, non-contiguous block whose expansion parameter reaches \((K/B)\cdot K=K^2/B\),
so the dropped quartic reaches \(|\alpha_4|K^4\) and the condition becomes the much stronger
\(Na\,K^{16}\ll B^7\). That is the convention `4-15_q1_q2_phase_aggregation.md` §4.4 used when
it reported "\(R=3\) invalid at \(K=N^{1/10}\)". **That was the artefact, not the operative
method.** Direct computation of \(\max_t|\phi_{\rm exact}-\phi_{\rm cubic}|\) (cycles) at the
balance \(K\asymp N^{1/10}\), top shell, settles it (`stride_curvature.py`):

| \(N\) | \(K\) | contiguous / normalized | literal stride-\(K\) integer |
|---|---|---|---|
| \(10^{12}\) | 16 | \(8\times10^{-5}\) | \(5.2\) |
| \(10^{14}\) | 25 | \(2.7\times10^{-5}\) | \(10.3\) |
| \(10^{18}\) | 63 | \(3.7\times10^{-6}\) | \(57.9\) |

So under the operative (contiguous/normalized) convention the \(R=3\) truncation is valid
with large margin at \(K=N^{1/10}\); the stride-\(K\) integer reading is not. The
\((q_1,q_2)\)-occupancy conclusion of `4-15_q1_q2_phase_aggregation.md` (keys fill \(K^3\))
is convention-robust — it depends only on equidistribution of the fractional parts of the
coefficients — and still holds (§5 below). Only that note's §4.4 curvature remark and its
finite-block *phase-vector / equivalence-lattice* detail were stride-\(K\)-specific; they
do not affect the fill conclusion.

---

## 2. \(R=3\) (cubic table) suffices; retaining \(q_4\) is a harmless choice

`3-10_conditional_case.md` §4.1 retains the quartic coordinate and states the cubic table
"should not be used at \(K=X^{1/4}\)." The direct truncation error says the cubic table **is**
valid: the dropped quartic \(|\alpha_4|\) is \(o(1)\) **throughout** the restricted shell range
\(Q\le X\le M\), at the tightest corner \(a\asymp\sqrt{X/Q},\,B\asymp\sqrt{XQ}\),
\(K=\lfloor X^{1/4}\rfloor\) (`r3_vs_r4.py`, \(N=10^{13}\)):

| \(X/M\) | \(K\) | \(R{=}3\) error | \(R{=}4\) error |
|---|---|---|---|
| 1.00 | 19 | \(3.9\times10^{-5}\) | \(2.2\times10^{-8}\) |
| 0.20 | 13 | \(7.3\times10^{-5}\) | \(5.8\times10^{-8}\) |
| 0.03 | 8 | \(8.0\times10^{-5}\) | \(8.2\times10^{-8}\) |
| 0.018 | 7 | \(2.3\times10^{-4}\) | \(3.4\times10^{-7}\) |

Since \(|\alpha_4|=o(1)\) uniformly, the quartic term is absorbable into the
Chebyshev-interpolated smooth weight \(V(t)\) (it is a bounded monomial on the Bernstein
ellipse), so \(R=3\) with coordinates \((q_1,q_2,q_3)\) is sound. This agrees with
`3-10_conditional_case.md` on cost: there the quartic coordinate has
\(A_4(X)=\sqrt N\,X^{-1/2}Q^{-2}\le N^{-1/6}=O(1)\) values, so retaining \(q_4\) adds only a
constant factor. **Either way the table is \(K^3(1+A_3(X))\) and the exponent is identical.**
The practical reading: \(R=3\) is enough; keeping \(q_4\) is a harmless conservative margin.

---

## 3. Restricted cubic coordinate: bound and collapse (verified)

On the cone \(b\ge Qa\), shell \(X\le aB<2X\): \(B\ge\sqrt{QX}\), and (contiguous blocks,
coeff of \(t^3\) in (1.1))
\[
|\alpha_3|=\tfrac18\sqrt{NaB}\,(K/B)^3\ \Longrightarrow\
\text{key range }A_3(X)=\tfrac{\sqrt N\,K^3}{XQ^{3/2}}\Big|_{K=X^{1/4}}
=\frac{\sqrt N}{X^{1/4}Q^{3/2}} .
\tag{3.1}
\]
`restricted_cubic.py` confirms \(|\alpha_3|\) obeys its bound and that the cubic **key**
\(q_3\) collapses to a single value near the top of the range (where \(A_3\to O(1)\)):

| \(X/M\) | \(K\) | \(\rho_XK^3\) | distinct \(q_3\) | \(|\alpha_3|_{\max}\le\rho_X/8\)? |
|---|---|---|---|---|
| 1.00 | 20 | 1.01 | 1 | yes |
| 0.25 | 14 | 1.38 | 1 | yes |
| 0.06 | 8 | 2.15 | 1 | yes |

(\(\rho_X=\sqrt N\,Q^{-3/2}X^{-1}\).) \(A_3(X)\) ranges from \(1\) at \(X=M\) up to
\(N^{1/30}\) at \(X\asymp Q\); the cubic table dimension is \(1+A_3(X)\). So the three-coordinate
table never reaches its unrestricted \(K^{1+2+3}=K^6\); the cone restriction is what keeps
it at \(K^3(1+A_3)\).

---

## 4. The joint balance: all four costs \(=N^{3/10}\) (verified exactly)

With \(Q=N^{4/15}\), \(L=N^{3/10}\): \(Y=\sqrt{N/Q}=N^{11/30}\), \(M=N(\log N)^2/L^2=N^{2/5}\),
and (`small_shells_and_balance.py`, exact in exponents):

| component | expression | exponent |
|---|---|---|
| high side, large shells | \(X^{3/4}\big|_{X=M}=M^{3/4}\) | \(3/10\) |
| high side, cubic-active | \(\sqrt N\,Q^{-3/2}X^{1/2}\big|_{X=M}\) | \(3/10\) |
| compact correction | \(L\) | \(3/10\) |
| paired low side | \(N^{1/6}\sqrt Q\) (frontier \(P=Q\)) | \(3/10\) |

Both high-side terms (3-10_conditional_case.md (4.8)) increase in \(X\), so the dyadic sum is
dominated by \(X=M\); both equal \(N^{3/10}\) there (its (4.11)). The balance closes.
For scale: Sladkey/cube-root \(N^{1/3}=0.333\); Li \(N^{9/28}=0.321\);
**this candidate \(N^{3/10}=0.300\)**; reach target \(N^{4/15}=0.267\). So \(3/10\) would
improve on Li's published exponent.

---

## 5. \(N^{4/15}\) stays blocked (unchanged)

\(N^{4/15}\) needs the high side improved from \(M^{3/4}\) to \(M^{4/7}\). The cubic
coordinate is already exhausted (collapsed, §3), so the only remaining table dimension is
\((q_1,q_2)\). Those keys fill their \(K^3\) table — verified here under the contiguous
convention too (`small_shells_and_balance.py`: at \(X=M\), distinct \((q_1,q_2)\) tracks the
coupon-collector fill of \(K^3\)), matching `4-15_q1_q2_phase_aggregation.md` and
`3-10_conditional_case.md`'s own statement that it budgets the full \(K^3\). The relation
\(\alpha_2=-\tfrac{1}{4B}\alpha_1\) is a real-coefficient identity that washes out mod the
key lattice. So \(M^{4/7}\) must come from cancellation in the dual shell sum (3.7) — a
restricted-divisor Voronoï/Sladkey transform — not from the phase-table key structure.

---

## 6. Open (3/10 remains conditional)

Unchanged from `3-10_conditional_case.md` §5–6 and the other high-side notes:
1. the finite-interval \(B\)-process with the \(a=Y\) incomplete-Fresnel endpoint, as a
   certified transformation with cost (not just the formal interior saddle (3.7));
2. the exact partial-Riesz \(\leftrightarrow\) low-forest split with frontier \(P=Q=N^{4/15}\),
   and exact-once coverage of every high child cut at \(m>P\);
3. the low-side survival-to-fallback hypotheses at \(P=N^{4/15}\)
   (`4-15_spine_length_charge.md` §5);
4. the global error / bit-precision ledger (box-spline moments, threshold rounding,
   \(\sum_j\tilde c_j\) cancellation, and the expected-time factorization in the correction).

---

## 7. Status

| Statement | Status |
|---|---|
| Operative blocks are contiguous + normalized \(t\in[0,1)\); curvature \(Na K^8\ll B^7\) | **[paper; num]** |
| Prompt's literal stride-\(K\) integer-\(t\) reading (→ \(NaK^{16}\)) is an artefact; corrects `q1_q2` §4.4 | **[num, decisive]** |
| \(R=3\) truncation \(o(1)\) throughout \([Q,M]\); cubic table suffices (quartic coord harmless) | **[num, certified]** |
| \(\lvert\alpha_3\rvert\le\tfrac18\rho_X\); cubic key collapses near \(X=M\); table \(K^3(1+A_3)\) | **[paper; num]** |
| High side \(=M^{3/4}=N^{3/10}\); all four costs \(=N^{3/10}\) | **[num, exact]** |
| \((q_1,q_2)\) fills \(K^3\) (contiguous too); \(N^{4/15}\) blocked | **[num; paper]** |
| Endpoint, split, low-side hypotheses, bit ledger | **[open]** |

No Lean proofs were modified; the build is untouched.
