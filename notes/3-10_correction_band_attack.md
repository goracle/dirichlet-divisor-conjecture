# The correction-band attack: a sublinear weighted-band evaluator

**Verdict: PARTIAL.** No complete evaluator. What is new: the \(4/15\) spine charge rescales to
general band width in a form that is legitimate (its \(N^{1/6}\) is width-independent), and doing
so exposes a single operating point \(L=Y=N^{11/30}\) at which three independent quantities
coincide at \(3/10\). The remaining obligation is the high side, which the spine note already
flags as open, so nothing here is claimed as closed.

## 1. The exact object, and the reduction that governs it

`SmoothDefect.partialRiesz_smoothing_correction` gives
\(\int\!\texttt{partialRieszBox}\,Y\,X\,(N{+}t)\,d\psi-\texttt{partialRieszBox}\,Y\,X\,N
=\texttt{corrSum}\,\psi\,L\,N\,Y\,X\), i.e. exactly

\[
\mathrm{Corr}=S-R_Y,\qquad R_Y(N)=\sum_{a\le Y,\,b\le X}(N-ab)_+ ,
\]

and `corrSum` is the band sum \(\sum_{|N-ab|<L}\mathrm{defect}_\psi(N-ab)\) over
\((a,b)\in[1,Y]\times[1,X]\), with \(\mathrm{defect}_\psi(u)=\int(u+t)_+d\psi(t)-u_+\),
supported on \(|u|<L\) by `defect_eq_zero_of_abs`. Grouping by the product
\(m=ab\) turns it into

\[
\mathrm{Corr}=\sum_{|N-m|<L}d_Y^{(X)}(m)\,\mathrm{defect}_\psi(N-m),
\qquad d_Y^{(X)}(m)=\#\{a\le Y:a\mid m,\ m/a\le X\},
\tag{1.1}
\]

so the multiplicity is a **restricted** divisor count, two-sided, and only the *weighted total*
is needed — not individual \(d_Y\) values (`3-10_and_4-15_correction_region_cost.md` §2.2).

**The governing reduction (§2.1 of that note).** Since \(R_Y=S-\mathrm{Corr}\) and
\(R=2R_Y-\mathrm{Box}+\mathrm{Mid}\), an evaluator for \(\mathrm{Corr}\) in time \(T\) yields one
for \(R\) in time \(T+T_{\rm dual}+T_{\rm elem}+T_{\rm low}\). So a sublinear band evaluator is
**equivalent to** a faster algorithm for the target, not a reduction to something easier. This is
not an impossibility — it is a statement that §8.2's reformulation reorganises the problem rather
than weakening it, and it should be read alongside everything below.

## 2. The rescaled low-side charge: the \(N^{1/6}\) is width-independent

`4-15_spine_length_charge.md` bounds a spine of smaller product \(m\) by
\(O(\sqrt t/\sqrt m)=O(n^{1/6}/\sqrt m)\), where \(t\) comes from the survival-to-fallback
theorem \(D\le\frac{62}{100}t\) **with \(n=t^3\)**. So

\[
n^{1/6}=\sqrt t=\sqrt{n^{1/3}}
\]

is the cube-root structure of the hyperbola at scale \(n\), **not** a function of the band width.
The total charge \(O(n^{1/6}\sqrt P\log 2P)\) therefore depends on the width only through the
frontier \(P\), and substituting \(P=N/H^2\) for a band of half-width \(H=N^\lambda\) is
legitimate in form:

\[
T_{\rm low}(\lambda)\;=\;N^{1/6}\sqrt{N^{1-2\lambda}}\;=\;N^{2/3-\lambda+o(1)} .
\tag{2.1}
\]

This is the audit the task asked for, and it passes: nothing in the spine-length derivation ties
\(t\) to \(H\). What does *not* pass to general width automatically are the theorem's three
hypotheses (same smaller-product spine structure, survival certification, fallback leaves with
\(m\le P\)); those are conditional at \(H=N^{2/5}\) already and remain so.

Enumeration costs \(N^\lambda\), so the correction costs
\(\min(\lambda,\,2/3-\lambda)\) in exponent, with the crossover at \(\lambda=1/3\): **the low-side
machinery only beats enumeration once the band is wider than \(N^{1/3}\).**

## 3. The operating point \(L=Y\): three coincidences at \(3/10\)

Combining (2.1) with the quartic dual \(E_{\rm dual}=\frac9{11}-\frac{17\lambda}{11}\) and the
\(3/10\) floors:

| \(\lambda\) | enumerate | \(T_{\rm low}\) | correction | dual | total |
|---|---|---|---|---|---|
| \(9/28\) | 0.32143 | 0.34524 | 0.32143 | 0.32143 | **0.32143** (current) |
| \(1/3\) | 0.33333 | 0.33333 | 0.33333 | 0.30303 | 0.33333 |
| \(7/20\) | 0.35000 | 0.31667 | 0.31667 | 0.27727 | **0.31667** |
| \(\mathbf{11/30}\) | 0.36667 | **0.30000** | 0.30000 | 0.25152 | **0.30000** |
| \(2/5\) | 0.40000 | 0.26667 | 0.26667 | 0.20000 | 0.30000 |

\(T_{\rm low}=3/10\) exactly when \(2/3-\lambda=3/10\), i.e. \(\lambda=11/30\) — and three
independent things happen there at once:

1. **\(\lambda=11/30=y\) exactly**, i.e. \(L=Y\): the smoothing width equals the column cutoff.
2. **\(P=N/L^2=N^{1-22/30}=N^{4/15}=Q\)**: the rescaled frontier lands on the architecture's
   existing \(P=Q=N^{4/15}\), not on a new scale. And then
   \(T_{\rm low}=N^{1/6}\sqrt{N^{4/15}}=N^{1/6+2/15}=N^{9/30}=N^{3/10}\) — the \(3/10\) is not
   imposed, it falls out of \(\tfrac16+\tfrac2{15}=\tfrac3{10}\).
3. **\(L\ge Y\) is precisely the regime in which the correction's smooth Fourier part is
   superpolynomially small** for Gevrey \(\psi\) — measured earlier in this session at relative
   \(5\times10^{-7}\) for \(L/Y=4\) and \(2\times10^{-8}\) for \(L/Y=8\), against
   \(9\times10^{-2}\) at \(L/Y=0.19\). At \(\lambda=11/30+\varepsilon\), \(L/Y=N^\varepsilon\to\infty\),
   so only the kink atom (mass one) survives.

So \(L=Y\) is the point at which the band evaluator's cost, the architecture's own frontier, and
the collapse of the correction's smooth part all coincide. That is a much more specific target
than "find any \(\delta>0\)".

## 4. The \(\delta\) obtained

With (2.1), the achieved band sublinearity is

\[
\delta(\lambda)=\lambda-(2/3-\lambda)=2\lambda-\tfrac23,
\]

positive exactly for \(\lambda>1/3\):

| \(\lambda\) | \(\delta\) | \(9/28-\tfrac{17}{28}\delta\) |
|---|---|---|
| \(7/20\) | \(1/30\) | 0.30119 |
| \(11/30\) | \(1/15\) | 0.28095 |
| \(2/5\) | \(2/15\) | 0.24048 |

Note \(\delta=1/30\) at \(\lambda=7/20\) already exceeds §8.2's \(3/10\) milestone of
\(3/85=0.0353\)… marginally not: \(1/30=0.0333<0.0353\). The honest reading is the §3 table, which
uses the actual costs rather than the \(\delta\)-formula: \(\lambda=7/20\) gives total \(0.31667\),
below \(9/28\) but above \(3/10\); \(\lambda=11/30\) gives exactly \(3/10\) because the \(3/10\)
floors bind.

## 5. Ledger at \(\lambda=11/30\)

| component | exponent | status |
|---|---|---|
| correction, low side (2.1) | \(3/10\) | **conditional** — spine hypotheses, at a new width |
| correction, high side (\(m>P\) subtrees) | **unknown** | **open** — see §6 |
| dual (quartic table) | \(83/330=0.2515\) | conditional on R2 |
| low-side forest \(2/3-y\) | \(3/10\) | as in the existing architecture |
| correction smooth Fourier part | superpoly small | measured, \(L/Y\to\infty\) |
| correction kink atom | polylog | mass one, single term |
| polynomial-moment evaluation per cell | polylog | `4-15_polynomial_weight_extension.md` |
| total | \(3/10\) **if** the high side fits | not established |

Not included because not estimated here: root/terminal work at the new width, coefficient and
bit complexity, boundary and transition terms. Per the task's §6 these must be in any final
count; their absence is why this is PARTIAL and not BREAKTHROUGH.

## 6. The remaining lemma

`4-15_spine_length_charge.md` §0 states it directly: *"the exact mapping of the omitted \(m>P\)
subtrees to the compact-bump dual expansion remains an end-to-end obligation."* At
\(\lambda=11/30\) that frontier is \(P=N^{4/15}\), so the obligation is:

> **High-side lemma.** For the band \(|N-ab|<L\), \(L=N^{11/30}\), evaluate the contribution of
> all Farey subtrees with smaller product \(m>P=N^{4/15}\) in \(N^{3/10+o(1)}\) operations.

This is **not** the same as the lens's R2 identity (which concerns the high lens cut residual at
\(a,b>Y\)), but it is the same *kind* of obligation — a cut-residual-to-dual transfer — and §4A's
mediant-line localization is the natural tool. On the aggregate count: the per-node line count
\(O(1+L\sqrt{D/N})\) summed over a forest with \(D\le P=N/L^2\) gives
\(\#F\cdot\big(1+L\sqrt{P/N}\big)=\#F\cdot O(1)\), since \(L\sqrt{P/N}=L\cdot(\sqrt N/L)/\sqrt N=1\)
— so the mediant-line device is *free* at this frontier, and the cost is the forest size itself,
which is exactly what (2.1) counts. That is encouraging for §4A but it does not supply the
high-side transfer.

## 7. Routes audited and rejected

* **Higher Riesz means** — closed in §8.1 of `3-10_sub_9_28_attack.md`: the dual amplitude
  \(N^{(2k+1)/4}(hm)^{-(2k+3)/4}\) has its relevance threshold \(N^{(2k+1)/(2k+3)}\) *rising*
  in \(k\). Per the task's §5 this is an individual-term crossover, not a summed tail estimate,
  so it is recorded as indicative rather than proved; it is not the main line either way.
* **Quotient grouping** — dead by injectivity: \(a\mapsto\lfloor N/a\rfloor\) is strictly
  decreasing for \(a\le\sqrt N\supseteq(T,Y]\), so classes are singletons (verified in the
  source note at \(N=10^{12}\): 17156 rows, 17156 distinct quotients). Not re-proposed.
* **Telescoping in \(L\)** — the barrier \(\max\{L,(N/L^2)^\beta\}\) is invariant under
  \(\mathrm{Corr}_L=S_L-S_{L'}+\mathrm{Corr}_{L'}\) (§2.1). No gain.
* **Recursion on the band** — the well-founded measure is the band width, and at
  \(\lambda<1/3\) the low-side machinery is *more* expensive than enumeration (§2), so the
  recursion does not decrease cost in the regime where it would be needed. This is why the
  operating point must be \(\lambda>1/3\), where a *non-recursive* evaluator (2.1) applies
  instead.

## 8. Status

**PARTIAL.** Established: the width-independence of the spine charge's \(N^{1/6}\), hence (2.1);
the crossover \(\lambda=1/3\) below which the low-side machinery loses to enumeration; and the
operating point \(\lambda=11/30\) where \(L=Y\), \(P=Q=N^{4/15}\), \(T_{\rm low}=3/10\) by
\(\tfrac16+\tfrac2{15}=\tfrac3{10}\), and the correction's smooth part collapses.

Not established: the high-side contribution at that width (§6), the spine hypotheses at a width
other than \(N^{2/5}\), and the omitted ledger rows of §5. And the §1 reduction stands over all
of it: a cheap \(\mathrm{Corr}\) *is* a fast algorithm for \(R\), so none of this is a shortcut —
it is a reorganisation that happens to put every known cost at \(3/10\) simultaneously, with one
named gap.

No Lean was modified; no axioms or `sorry`.
