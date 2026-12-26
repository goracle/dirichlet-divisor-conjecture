# Closing (4.8), and three corrections to the refinements

Status change: the upper endpoint's remaining obligations are now **algebraic, not analytic**.
(4.8) is verified with its hypotheses confirmed *necessary*, the shifted-lattice evaluator's
precision is pinned at \(O(\log N)\) digits, and the Cauchy statement is corrected. What is left
is the \(B_j\)/\(F_m\) gluing, which is blocked on a definition I cannot locate, not on an
estimate.

Script [`q1_q2_scripts/endpoint_l1_symbol.py`](q1_q2_scripts/endpoint_l1_symbol.py), output
[`endpoint_l1_symbol.out`](q1_q2_scripts/endpoint_l1_symbol.out). No Lean; `corrSum` and the
lens/R2 work untouched; no claim about the full \(3/10\) algorithm.

---

## 0. First, a bookkeeping correction about provenance

The proposed three-region proof of (4.8) **is already in the repository**: it is §4 of
[`3-10_incomplete_chirp_expansion.md`](3-10_incomplete_chirp_expansion.md), lines 176–215, with
the positive tail at (4.5), the negative tail at (4.6)–(4.7), the compact interval, and the
target stated at (4.8) as
\[
\int_{\mathbb R}|g_{\alpha,r}^{(m)}(v)|\,dv\le C_{m,C}r^m
\qquad(m\ge4,\ r\ge m,\ 0\le\alpha\le C).
\]
So the \(m\ge4\), \(r\ge m\) and bounded-\(\alpha\) hypotheses were **already** there — they did
not need adding, and the "bounded-\(\alpha\) cutoff" point of §2 below is the one piece of that
bookkeeping that was genuinely missing. That note's own closing sentence says the argument is
complete "once the stated tail differentiations are written out". What nobody had done is
**check it**, which is what §1 does.

## 1. (4.8): hypotheses confirmed necessary, and the bound verified

Derivatives are computed by **real** power-series composition — not by a complex Cauchy
integral, because \(S(u)^r\) grows like \(e^{r|\operatorname{Im}u|}\) off the real axis and the
negative tail has \(u\asymp\alpha R^2\), so a contour method would be computing a quantity of
size \(10^{-60}\) from values of size \(e^{40}\). Building the series of \(z,P,u\) and then
\(S(u_0+s)^r\) composed with \(u(v+t)-u_0\) keeps everything real and stable.

**\(m\ge4\) is necessary, not a convenience.** Since \(P(v)=2v^3+4v+O(v^{-1})\), the third
derivative tends to a nonzero constant:

| \(v\) | 20 | 60 | 200 |
|---|---|---|---|
| \(g'''(v)\) | 12.000095 | 12.000001 | **12.000000** |
| \(g^{(4)}(v)\) | \(-1.85\times10^{-5}\) | \(-8.16\times10^{-8}\) | \(-2.00\times10^{-10}\) |

So \(g'''\notin L^1\) at \(+\infty\) while \(g^{(4)}=O(v^{-5})\) is integrable. The threshold is
exactly where (4.8) places it, because \(\tfrac{d^4}{dv^4}(2v^3+4v)=0\) annihilates the
polynomial part.

**The bound holds with large margin.** \(\int_{\mathbb R}|g^{(m)}|\,dv/r^m\), by 40-point
Gauss–Legendre on a graded mesh over \((-10^6,10^6)\):

| \(m\) | \(\alpha\) | \(r=8\) | \(r=16\) | \(r=32\) | ratio \(r{=}32/r{=}8\) |
|---|---|---|---|---|---|
| 4 | 0.5 | 2.93e−3 | 1.83e−4 | 1.23e−5 | 0.0042 |
| 4 | 2 | 9.92e−3 | 9.36e−4 | 8.15e−5 | 0.0082 |
| 4 | \(\pi\) | 1.76e−2 | 1.46e−3 | 1.14e−4 | 0.0065 |
| 4 | 6 | 3.07e−2 | 2.22e−3 | 1.55e−4 | 0.0050 |
| 6 | \(\pi\) | 7.81e−3 | 1.33e−4 | 2.14e−6 | 0.0003 |
| 8 | \(\pi\) | 1.09e−2 | 3.13e−5 | 1.10e−7 | 0.0000 |
| 8 | 6 | 1.97e−2 | 2.90e−5 | 7.56e−8 | 0.0000 |

> The ratio is not merely bounded in \(r\) — it **decreases**, by three to five orders over
> \(r=8\to32\). So \(r^m\) is a very lossy majorant: the data are consistent with
> \(\int|g^{(m)}|=O_{m,C}(1)\) **uniformly in \(r\)**, because \(|S|\le1\) forces \(S^r\) to
> decay wherever \(|S|<1\), which is almost everywhere once \(\alpha\) is not tiny. As
> \(\alpha\to0\), \(H\to1\) and the integral tends to \(\int|P^{(m)}|<\infty\), which is
> \(r\)-free, so the supremum over \(r\ge m\) is attained at \(r=m\).
>
> **Stated as an observation, not a theorem** — the §4 argument proves \(r^m\) and that is what
> is used below. The improvement would change \(r^{16}\) to \(r^0\) in §2, which the ledger does
> not need.

**One misprint in (4.5).** The note's \(|(H-1)^{(j)}|\le C_{j,C}r^j\alpha^2v^{-4-j}\) is off by a
factor \(r\) at \(j=0\): \(S=1+u^2B\) gives \(H-1=(1+u^2B)^r-1\), so
\(|H-1|\ll\min(1,ru^2)\), i.e. the correct exponent is \(r^{\max(1,j)}\). Immaterial here —
Leibniz against \(P^{(m-i)}\) returns \(r^{\max(1,i)}\alpha^2v^{-1-m}\le r^mv^{-1-m}\) either
way, and only \(m\ge4\) is used — but it should be fixed in place.

## 2. The bounded-\(\alpha\) cutoff in (5.1)

This correction is right and is the only gap in the §4 bookkeeping. (4.8) needs
\(0\le\alpha\le C\), i.e. \(nk\le M_{\rm prod}\asymp N/h^2\), whereas (5.1) is displayed as
\(\sum_{n}n^{-2}\sum_{k\ge Qn}\). It must read
\[
\sum_{n\ge1}\frac1{n^2}\sum_{Qn\le k\le M_{\rm prod}/n}x_0^2\lambda^{-K}r^{2K}.
\]
**The exponent is unaffected:** the inner sum \(\sum k^{-1-K/2}\) converges at its *lower* limit,
so imposing an upper cutoff only decreases it, and (5.1)'s
\(O_K(r^{2K}N^{1-19K/30})\) stands. At \(K=8\):
\[
E_{\rm whole}=O\big(r^{16}N^{-61/15}\big)=N^{-61/15+o(1)}=N^{-4.0667+o(1)},
\]
with \(r\asymp\log N\). The \(K=8\) recurrence remainder is therefore no longer a constraint of
any kind, and (4.8) is no longer carried as a hypothesis.

## 3. The Cauchy supremum: both refinements were wrong, favourably

The previous note bounded the Taylor terms by \(M_\eta(\epsilon/\eta)^t\) with
\(M_\eta=\sup_{|k-k_0|=\eta k_0}|W|\) and did not pin \(M_\eta\)'s \(r\)-dependence. Two claims
were then made: that \(M_\eta\) is *polynomial in \(r\)*, and (in my own working) that it is
\(e^{\Theta(\eta r)}=N^{\Theta(\eta)}\), a power of \(N\). **Neither is right.** Measured
\(\max|{\rm sinc}(\alpha_0\sqrt z)^r|\) over \(|z-1|=\eta=\tfrac12\):

| \(\alpha_0\) | \(r=8\) | \(r=32\) | \(r=128\) | \(\log(\max)/(\eta r)\) |
|---|---|---|---|---|
| 0.01 | 0.9999333 | 0.9997334 | 0.9989339 | \(-0.00002\) |
| 1 | 5.08e−1 | 6.64e−2 | 1.94e−5 | \(-0.16954\) |
| 3 | 6.79e−4 | 2.12e−13 | 2.03e−51 | \(-1.82383\) |
| \(2\pi\) | 4.65e−4 | 4.69e−14 | 4.84e−54 | \(-1.91816\) |

\(\log(\max)/(\eta r)\) is constant in \(r\) at each \(\alpha_0\) and **negative throughout**:
\(\max|{\rm sinc}|\le1\) on the whole circle for every \(\alpha_0\in(0,2\pi]\) (the values are
\(0.999992,\,0.9185,\,0.4318,\,0.4142\)). The growth \(e^{|\operatorname{Im}w|}\) never beats
\(|w|\) in this range because \(|\operatorname{Im}w|\le\alpha_0\cdot0.26\lesssim1.6\) while
\(|w|\gtrsim0.7\alpha_0\).

> So \(M_\eta=O(1)\) **uniformly in \(r\)**, with no \(r\)-dependence to make explicit, and the
> bound \(M_\eta(\epsilon/\eta)^t\) is clean as written. \(J=O(\log N)\) holds with no
> \(r\)-correction. The refinement was a reasonable worry; the truth is better than either
> version of it.

## 4. The shifted-lattice evaluator as \(\vartheta\to0\), without setting \(\vartheta=0\)

\(\vartheta=\{nN/Y^2\}=(nN\bmod Y^2)/Y^2\) is a **nonzero multiple of \(Y^{-2}\)** whenever it
is nonzero, so rigorously
\[
\vartheta\ne0\ \Longrightarrow\ \vartheta\ \ge\ Y^{-2}=N^{-11/15},
\]
and the analytic removal of the nearest resonant term, whose size is \(\vartheta^{-p}\) at
\(p=2m+1\), costs at most \(p\cdot\tfrac{11}{15}\log_{10}N\) digits. No Diophantine assumption
and no "\(\vartheta\) bounded away from 0" hand-wave is needed. Measured, with the smallest
nonzero \(\vartheta\) over all active rows:

| \(N\) | smallest \(\vartheta\ne0\) (row) | \(\asymp N^{-1/15}\) | worst-case digits (\(p{=}17\)) | digits at the observed \(\vartheta\) |
|---|---|---|---|---|
| \(10^{20}\) | \(2.272\times10^{-1}\) (\(n=21\)) | \(4.6\times10^{-2}\) | 249 | 10 |
| \(10^{30}\) | \(0\) for every active \(n\) | \(1.0\times10^{-2}\) | 373 | — |
| \(10^{40}\) | \(9.890\times10^{-4}\) (\(n=211\)) | \(2.2\times10^{-3}\) | 498 | 51 |

The observed minima track \(N^{-1/15}\), which is the heuristic value for the least of
\(n_{\max}=N^{1/15}\) samples of \(nN\bmod Y^2\) in \([0,Y^2)\). Either figure is
\(O(\log N)\) digits, so the evaluator has **polylog bit complexity**. And it works at the worst
actual row: with \(J=6\) Taylor terms and the three-regime closed forms,
\[
N=10^{20},\ n=21:\ \text{rel err }1.43\times10^{-41};\qquad
N=10^{40},\ n=211:\ \text{rel err }3.75\times10^{-41}.
\]
The \(\vartheta=0\) branch (antisymmetry; all odd-\(p\) sums vanish) remains separate, and
\(N=10^{30}\) shows why: there \(\vartheta=0\) for *every* active row.

## 5. What is actually left

**Not analytic.** After §§1–4, the upper-endpoint component has no outstanding estimate: the
all-order cancellation (commit `0b713d9`), the Fresnel constant, the uniform coefficient lemma
(`e53db46` §1), (4.8), the lattice constant \(2-\sqrt2\), the exhaustive range split, the
Taylor/paired-sum evaluator and its precision are all in place.

**The \(B_j\)/\(F_m\) pairing is blocked on a definition, and I should say so plainly.** The
chirp-endpoint note specifies the pairing only by reference — "all ordinary \(B_j\) terms at
\(T=Y\) can be paired with their \(F_m\) partners by the cotangent-derivative sums from the
WP-B3 audit" (§3), and again at §5 and §6 — and I have not located an explicit \(F_m\) summand
anywhere in `notes/`. Assembling the pairing end-to-end, with its sign convention and the
sinc-weighted coefficients, requires that definition; it is an algebraic gluing task, exactly as
characterised, and it is not something to guess at. **This is the one thing to supply next**,
and it is a pointer, not a proof.

Secondary, both small: the resonant evaluator's 51-order \(B_j\)/\(R_j\) cancellation at \(j=7\)
is an implementation precision constraint (it compounds with §4's \(O(\log N)\) digits, so budget
both); and the \(\vartheta\ne0\) worst case of §4 was exercised at \(m=3\), not \(m=8\).

## 6. Verdict

**CONDITIONAL, on an algebraic obligation rather than an analytic one** — a real change of
kind from `e53db46`, where the condition was the unproved (4.8). The band exponent is unchanged:
\(13/96=0.135417\) at \(\delta=0\), \(0.136042\) at \(\delta=1/100\), with finite-\(N\) values
\(0.131881\) (\(10^{20}\)) to \(0.135348\) (\(10^{120}\)).

I would **not** call the upper-endpoint component proved, and the recommended order is right:
close the pairing, then audit, then update the status. The scope discipline is also right — this
is the upper-endpoint evaluator, not the algorithm, and lens/R2 is untouched.

## 7. Status of claims

- **Verified numerically here:** \(g'''\to12\) (so \(m\ge4\) is necessary); the
  \(\int|g^{(m)}|/r^m\) table at \(m=4,6,8\) and \(\alpha=0.5,2,\pi,6\); \(\max|{\rm sinc}|\le1\)
  on the \(\eta=1/2\) circle for \(\alpha_0\le2\pi\); the smallest nonzero \(\vartheta\) per
  scale and the evaluator's accuracy there.
- **Corrected here:** the \(j=0\) misprint in (4.5) (\(r^{\max(1,j)}\), not \(r^j\)); the missing
  bounded-\(\alpha\) cutoff in (5.1), with the exponent shown unaffected; the \(M_\eta\)
  characterisation (\(O(1)\) uniformly in \(r\), not polynomial in \(r\) and not
  \(e^{\Theta(\eta r)}\)).
- **Proved in the repo already, not by me:** the §4 three-region argument for (4.8), modulo the
  "tail differentiations written out" that its own text flags; I verified its conclusion and its
  hypotheses rather than reproving it.
- **Observation, not a theorem:** that \(\int|g^{(m)}|\) is \(O_{m,C}(1)\) uniformly in \(r\),
  i.e. the \(r^m\) is removable.
- **Not established:** the \(B_j\)/\(F_m\) assembly (§5), blocked on the \(F_m\) definition; the
  \(m=8\) worst-\(\vartheta\) test; the full \(3/10\) algorithm.
