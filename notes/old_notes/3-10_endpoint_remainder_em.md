# The upper-endpoint Fresnel remainder: lattice separation and order optimisation

**Verdict: CONDITIONAL.** The reduction is real and quantified. The direct-evaluation band drops
from \(N^{1/4+o(1)}\) to

| \(N\) | \(K=4\) (existing expansion) | \(K=8\) | \(K=16\) | optimum \(K\) | current |
|---|---|---|---|---|---|
| \(10^{20}\) | \(N^{0.2098}\) | \(N^{0.1333}\) | \(N^{0.0988}\) | \(N^{0.0824}\) (\(K=61\)) | \(N^{0.2412}\) |
| \(10^{30}\) | \(N^{0.2139}\) | \(N^{0.1342}\) | \(N^{0.0969}\) | \(N^{0.0746}\) (\(K=93\)) | \(N^{0.2441}\) |
| \(10^{40}\) | \(N^{0.2159}\) | \(N^{0.1347}\) | \(N^{0.0959}\) | \(N^{0.0700}\) (\(K=125\)) | \(N^{0.2456}\) |
| \(10^{60}\) | \(N^{0.2180}\) | \(N^{0.1351}\) | \(N^{0.0950}\) | \(N^{1/15}=N^{0.0667}\) (\(K=80\)) | \(N^{0.2471}\) |

Two findings worth separating, because they point opposite ways.

**The lattice separation (§2) is where all of the gain is, and it is verified exactly.** The
integer mesh in the \(u\)-coordinate has spacing \(\beta_n=\sqrt{Y/(Qn)}=N^{1/20}n^{-1/2}\),
from \(N^{1/20}\) at \(n=1\) down to \(N^{1/60}\) at \(n=n_{\max}\) — so the transition is wide
in \(u\) but holds **two or three integers per row**. Removing those by hand costs
\(\asymp3n_{\max}=N^{1/15+o(1)}\), and every other integer then satisfies
\(|u_n(k)|\gg\beta_n\).

**The paired/cotangent summation (§3A) is exact and cheap to evaluate, but it yields no
cancellation gain.** Measured \(|{\rm signed}|/\sum|{\rm terms}|\) rises to \(0.83\)–\(0.996\)
by \(s=9\): at the orders that matter, the nonresonant odd-power sum is dominated by its nearest
term and the absolute bound is already essentially tight. Approach A's value is that it
evaluates each extra Fresnel order in \(O(1)\) per row rather than by summing over \(k\) — a
cost reduction, not a size reduction. Claimed cancellation gains from signed summation should
not be assumed.

**Also: the current \(U=N^{1/5}\) is simply over-generous.** The four-term expansion already
needs only \(\theta\ge41/240\approx0.1708\) for the remainder to clear \(1/N\), so retightening
\(U\) alone — no lattice argument — moves the band from \(N^{1/4}\) to \(N^{0.210}\).

Script: [`q1_q2_scripts/endpoint_remainder_em.py`](q1_q2_scripts/endpoint_remainder_em.py);
raw output [`endpoint_remainder_em.out`](q1_q2_scripts/endpoint_remainder_em.out). No Lean
touched, `corrSum` audit untouched, and **no claim that the \(3/10\) theorem is proved**.

---

## 1. The exact object

From [§6 of the chirp-endpoint note](3-10_chirp_endpoint_accounting.md), with \(k_0=Qn\),
\(Q=N/Y^2\), \(Y=\lfloor N^{11/30}\rfloor\):
\[
u_n(k)=\sqrt{2Y}\,(\sqrt k-\sqrt{k_0}),\qquad
\Phi(w)=e^{-i\pi w^2}\sum_{m=0}^{K-1}a_mw^{-(2m+1)}+R_K(w),
\]
\[
a_m=(-1)^m\frac{(2m-1)!!}{(2\pi i)^{m+1}},\qquad
R_K(w)=(-1)^K\frac{(2K-1)!!}{(2\pi i)^K}\int_w^\infty e^{-i\pi s^2}s^{-2K}\,ds .
\]
The four coefficients of (6.5) are \(a_0,\dots,a_3\) ✓. By (6.7) the endpoint phase is
\(e(-nN/Y)\), **independent of \(k\)** — so every Fresnel-tail term is a non-oscillatory
function of \(k\). The \(a_m\) cancel the central corrections \(R_j\) through \(j=3\), leaving
the ordinary \(B_j\), which pair with the \(F_m\) half through derivatives of
\(\pi\cot(\pi x)-1/x\). Those cancellations are preserved untouched below; nothing singular at
\(u=0\) is estimated separately.

> **Remainder bound (rigorous, all \(w>0\)).** One further integration by parts gives
> \(\big|\int_w^\infty e^{-i\pi s^2}s^{-2K}ds\big|\le\frac{w^{-(2K+1)}}{2\pi}\big(1+\frac1{2\pi}\big)\),
> hence \(|R_K(w)|\le C\,|a_K|\,w^{-(2K+1)}\) with \(C=1+\frac1{2\pi}<1.16\) absorbed into
> \(|a_K|=\frac{(2K-1)!!}{(2\pi)^{K+1}}\). This is an identity plus a trivial bound, not an
> asymptotic statement, so it holds at the small \(w\) used below.

## 2. The integer lattice before Euler–Maclaurin

From \(u_n(k)=\sqrt{2Y}\,\dfrac{k-k_0}{\sqrt k+\sqrt{k_0}}\), on \(k\in[k_0/2,2k_0]\),
\[
|u_n(k)|=|d|\,\beta_n\big(1+O(d/k_0)\big),\qquad d=k-k_0,\qquad
\beta_n=\sqrt{\frac{Y}{k_0}}=\sqrt{\frac{Y}{Qn}}=N^{1/20}n^{-1/2}.
\]
Since \(n\le n_{\max}=N^{1/15}\), \(\beta_n\in[N^{1/60},\,N^{1/20}]\) — **measured**:

| \(N\) | \(\beta_1\) | \(\beta_{n_{\max}}\) | \(N^{1/60}\) | \(N^{1/20}\) |
|---|---|---|---|---|
| \(10^{20}\) | 10 | 2.154 | 2.154 | 10 |
| \(10^{30}\) | 31.62 | 3.162 | 3.162 | 31.62 |
| \(10^{40}\) | 100 | 4.642 | 4.642 | 100 |
| \(10^{60}\) | 1000 | 10 | 10 | 1000 |

So \(|u_n(k)|\gg\sqrt{Y/k_0}\gg N^{1/60-o(1)}\) for every integer with \(|d|>1\) ✓, exactly as
stated in the assignment. \(k_0=Qn=nN/Y^2\) is treated throughout as a **rational**, with
\(\{k_0\}\) a multiple of \(Y^{-2}\).

**Resonant set.** Take the exceptional integers to be those with \(|d|\le1\): at most three per
row (two generically, three when \(\{k_0\}=0\)). Their combined Fresnel-plus-central expression
is nonsingular at \(u=0\) and is evaluated directly, with no division by \(k-k_0\). Cost:

| \(N\) | \(|d|\le1\) count | current \(U=N^{1/5}\) band |
|---|---|---|
| \(10^{20}\) | \(N^{0.0905}\) | \(N^{0.2412}\) |
| \(10^{30}\) | \(N^{0.0826}\) | \(N^{0.2441}\) |
| \(10^{40}\) | \(N^{0.0786}\) | \(N^{0.2456}\) |
| \(10^{60}\) | \(N^{0.0746}\) | \(N^{0.2471}\) |

both tending to \(N^{1/15}\) and \(N^{1/4}\) respectively ✓ (the latter reproduces (6.4)).

\(k<k_0/2\) and \(k>2k_0\) are untouched: (6.9)'s far-left bound uses \(w\gg\sqrt{Yk_0}\), which
does not involve \(U\), so \(N^{-11/6}\) stands, and the mirror range likewise.

## 3. Evaluating the nonresonant sum

### 3A. Paired inverse-power summation — exact, and no cancellation gain
With \(x=\{k_0\}\) the nonresonant integers give \(d=j-x\), \(j\in\mathbb Z\), and
\[
\sum_{j\in\mathbb Z}(j+x)^{-s}
=\frac{(-1)^{s-1}}{(s-1)!}\frac{d^{\,s-1}}{dx^{\,s-1}}\big[\pi\cot(\pi x)\big],
\]
with the singular term removed analytically by using
\(\pi\cot(\pi x)-1/x\) — the same combination the \(B_j\) pairing already uses. **Verified**
against direct summation (\(2\times10^5\) terms, 60–80 digits):

| \(\{k_0\}\) | \(s=3\) | \(s=5\) | \(s=9\) |
|---|---|---|---|
| 0.3 | 2.5e−16 | 9.0e−27 | 1.4e−47 |
| 0.07 | 2.2e−17 | 6.2e−28 | 5.0e−49 |
| \(10^{-4}\) | 2.5e−20 | 6.3e−31 | 8.7e−46 |
| \(1-10^{-4}\) | 2.5e−16 | 6.3e−27 | 5.3e−46 |

(relative error of the paired closed form against the direct nonresonant sum). At
\(\{k_0\}=1/2\) the odd-power lattice sum **vanishes identically** by symmetry — both sides
below \(10^{-16}\), and exactly \(0\) at \(s=5\).

> **The negative part.** \(|{\rm signed}|/\sum|{\rm terms}|\) measured:
> \(s=3\): 0.33, 0.64, 0.71; \(s=5\): 0.57, 0.89, 0.93; \(s=9\): 0.83, 0.99, 0.996 (at
> \(\{k_0\}=0.3,\,0.07,\,10^{-4}\)). The ratio rises to 1 with \(s\): **there is no exploitable
> cancellation at the orders that matter.** Approach A buys \(O(1)\)-per-order evaluation, not a
> smaller remainder.

**Precision.** The naive route — compute the full lattice sum and numerically subtract the
nearest term — would need, at \(\{k_0\}=Y^{-2}=N^{-11/15}\), about \(\frac{11}{15}s\log_{10}N\)
digits: 133 digits at \(s=9,N=10^{20}\), and 3 610 at \(s=123,N=10^{40}\). Removing that term
**analytically** via \(\pi\cot(\pi x)-1/x\) avoids it entirely. This is the one place where a
naive implementation would silently lose the answer.

### 3B. Shifted Euler–Maclaurin
Not needed, and the assignment's warning is why: the mesh in \(u\) is \(\beta_n\ge N^{1/60}\gg1\),
so Euler–Maclaurin in \(k\) across \(k_0\) has no small parameter — the integral and the sum
differ at the same order as the terms themselves. The correct discrete tool here is the exact
lattice sum of §3A, not an EM approximation of it. Away from \(k_0\) (\(|d|\gtrsim\epsilon k_0\))
EM would apply, but that range is already handled by (6.9).

The expansion that is required is in \(d/k_0\): writing
\(u_n(k)^{-1}=\frac{\sqrt k+\sqrt{k_0}}{\sqrt{2Y}\,(k-k_0)}\) and expanding
\((\sqrt k+\sqrt{k_0})^{2m+1}\) to order \(J\) in \(d/k_0\) on \(|d|\le\epsilon k_0\) turns each
Fresnel order into \(J\) shifted inverse-power sums, each closed by §3A. With \(\epsilon\) fixed,
\(J=O(\log N)\) suffices, and \(|d|>\epsilon k_0\) goes to (6.9).

## 4. Exponent ledger

With \(w\ge U'=N^\theta\) for the nonresonant integers, the summed remainder over the cone is
(following (6.8)'s structure, with \(x_0^2\lambda^{-1/2}\ll N^{5/12}n^{-1/2}\) and
\(\beta_n^{-1}=N^{-1/20}n^{1/2}\))
\[
\sum_{n\ge1}\frac1{n^2}\sum_{\substack{k_0/2\le k\le2k_0\\ |u_n(k)|\ge U'}}
x_0^2\lambda^{-1/2}\,|R_K|
\;\ll\;|a_K|\;N^{11/30}\,U'^{\,-2K},
\]
which reproduces \(N^{11/30}U^{-8}=N^{-37/30}\) at \(K=4,\theta=1/5\) ✓. Requiring
\(\le N^{-1-\delta}\) gives
\[
\theta\ \ge\ \frac{41/30+\delta+\log_N|a_K|}{2K},
\qquad\text{band exponent}=\max\Big(\tfrac1{15},\ \theta+\tfrac1{20}\Big),
\]
subject to the expansion being in its decreasing regime, \(K<\pi N^{2\theta}\). Computed with
the exact \(|a_K|=(2K-1)!!/(2\pi)^{K+1}\) and \(\delta=1/100\) — the table at the head of this
note. Notes on it:

- \(K=64\) is **INVALID** at \(N=10^{20}\) (the validity constraint bites exactly where
  expected) and valid from \(10^{30}\) on.
- The \(N^{1/15}\) floor is the \(|d|\le1\) resonant count, reached at \(N\gtrsim10^{60}\).
- Coefficient growth is what stops \(K\to\infty\): pushing \(\theta\) to \(1/60\) (the pure
  \(|d|\le1\) separation) needs \(K\ge39+30\log_N|a_K|\), which has no solution below
  \(N\approx10^{52}\).
- \(\ell=1,2,3\) coefficient contributions carry \((r^2/\lambda)^\ell\le N^{-\ell/2+o(1)}\) and
  are unaffected.

**Resonant evaluation cost:** \(3n_{\max}=N^{1/15+o(1)}\) direct evaluations, plus
\(O(KJ\,\mathrm{polylog})\) closed forms per row, \(K=O(\log N)\) for the moderate settings and
\(J=O(\log N)\) — total \(N^{1/15+o(1)}\) ✓ the assignment's target.

**Other remainders, audited.** Global Morse \(N^{-23/15}\) and nonstationary \(F_m\)
\(N^{-16/15}\): both below \(1/N\), the latter only by \(\delta=1/15\), so it is the binding one
in the ledger. Neither is a discrete lattice sum — they are whole-interval integral remainders —
so no Euler–Maclaurin or lattice-separation treatment applies to them, and none is needed.

## 5. Verdict: CONDITIONAL

A genuine reduction below the \(N^{1/4+o(1)}\) direct band is established and quantified; it is
not yet a certified \(N^{3/10}\)-compatible endpoint evaluation. The missing obligations, in
order of risk:

1. **Unpaired high orders.** The \(a_m\leftrightarrow R_j\) cancellation runs through \(j=3\)
   because the stationary expansion stops at \(\ell\le3\). Extending the Fresnel order to
   \(K>4\) produces terms with no \(R_j\) partner. They are non-oscillatory in \(k\) by (6.7)
   and close by §3A, so they are cheap — but **I have not verified that they introduce nothing
   singular at \(u=0\) and need no new partner.** This is the main risk and the thing to check
   first.
2. **The double-expansion remainder.** Fresnel order \(\times\) Taylor order in \(d/k_0\) on
   \(|d|\le\epsilon k_0\), with the complement handed to (6.9); the joint remainder is sketched
   in §3B, not derived.
3. **The constant \(C\) in the \(R_K\) bound** — routine, stated in §1, not certified.
4. **Order budget.** Reaching the \(N^{1/15}\) floor needs \(K\approx50\)–\(125\), a real
   formalisation burden. \(K=8\) gives \(N^{0.134}\) for far less work and is the sensible
   target.

## 6. Status of claims

- **Proved:** the \(R_K\) identity and bound of §1 (modulo the explicit constant); the
  cotangent-derivative identity of §3A; the exact \(u_n(k)\) factorisation and the \(\beta_n\)
  formula of §2.
- **Verified numerically, high precision:** the cotangent identity to \(10^{-47}\) at
  \(\{k_0\}=0.3,0.07,10^{-4},1-10^{-4}\); the exact vanishing at \(\{k_0\}=1/2\); the
  \(\beta_n\) endpoints against \(N^{1/20}\) and \(N^{1/60}\) at four scales; the resonant and
  \(U=N^{1/5}\) band counts; the signed/absolute ratios.
- **Computed, not proved:** the exponent table — it is an optimisation over the stated
  inequality using the exact \(|a_K|\), with the \(\ll\) constants of (6.8) carried implicitly.
  Treat the exponents as a ledger, not as theorems.
- **Not established:** §5's four obligations; and no claim that the discrete remainder *cannot*
  be compressed further, nor any lower bound.
