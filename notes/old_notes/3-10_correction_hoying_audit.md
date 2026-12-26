# Correction path B: Hoying square-root audit

**Date:** 2026-12-10  
**Scope:** the short local correction in the first-Riesz architecture. This note compares the exact Hoying hyperbola formula with the weighted Sladkey recursion, derives the Bernoulli component of the correction, and records the best exponent target available from the current two-scale high-cone model. It is an audit and research target, not a completed \(N^{3/10+o(1)}\) algorithm.

## 1. The correction and the target cost

Write
\[
R_1(T)=\sum_{a,b\ge1}(T-ab)_+.
\]
For a compactly supported mean-zero probability measure \(\rho\), define
\[
E(u)=\int (u+t)_+\,d\rho(t)-u_+.
\]
Then the local correction is exactly
\[
C(T)=\sum_{a,b\ge1}E(T-ab),
\]
and \(E(u)=0\) outside the support interval of \(\rho\). If its support radius is \(L\), only products satisfying \(|T-ab|\le L\) contribute. The Lean statements in **ThreeTen/SmoothDefect.lean** and **ThreeTen/CorrWindow.lean** already formalize this finite-window identity and group the correction by product.

The earlier three-tenths balance with Li's balanced evaluator chose
\[
L=N^{57/170},\qquad M=N/L^2=N^{28/85}.
\]
The balanced term then costs
\[
N^{1/22}M^{17/22}=N^{3/10}.
\]
The correction must therefore be computed in \(N^{3/10+o(1)}\), although it contains \(N^{57/170+o(1)}\) possible integers. Equivalently, its exponent as a function of the window length must improve from \(1\) to at most \(17/19\).

## 2. What Hoying's square-root formula actually gives

The repository's exact reference implementation is **cuberoot/weighted_sladkey.py**, function **hoying_sqrt**. Put
\[
s=\lfloor\sqrt n\rfloor,\qquad q_a=\lfloor n/a\rfloor.
\]
For the integer Hoying sum
\[
A_n=\sum_{ab\le n}(n+1-ab),
\]
the formula is
\[
\boxed{
A_n=
2\sum_{a=1}^{s}
\left(q_a(n+1)-a\frac{q_a(q_a+1)}2\right)
-
\left(s^2(n+1)-\left(\frac{s(s+1)}2\right)^2\right).
}
\tag{2.1}
\]
This is exact. It sums the rows with \(a\le\sqrt n\), doubles by symmetry, and subtracts the square counted twice. Its cost is \(O(\sqrt n)\) arithmetic operations.

That is excellent as an exact reference formula, but it is not a faster correction algorithm. The correction is a *thin strip* around \(ab=N\), not a full hyperbola. Applying the same symmetry to that strip gives, with \(s=\lfloor\sqrt{N+L}\rfloor\),
\[
\begin{aligned}
C(N)
={}&2\sum_{a\le s}
 \sum_{\substack{b\ge a\\N-L\le ab\le N+L}}E(N-ab)\\
&-\sum_{\substack{a\le s\\N-L\le a^2\le N+L}}E(N-a^2).
\end{aligned}
\tag{2.2}
\]
For a spline defect \(E\), the inner row weight is piecewise polynomial, so each row can be summed by power-sum formulas in polylogarithmic bit cost. Its endpoints are
\[
b_{\min}(a)=
\max\!\left(a,\left\lceil\frac{N-L}{a}\right\rceil\right),
\qquad
b_{\max}(a)=\left\lfloor\frac{N+L}{a}\right\rfloor,
\]
with the strict/open endpoint convention adjusted to the support of \(E\).

But this still leaves at least \(L\) nonempty rows: for \(a\le L\), the real \(b\)-interval has length \(2L/a\ge2\), and \(a\ll\sqrt N\) keeps the row away from the diagonal. For \(a>2L\), there is at most one integer \(b\) per row; finding those sparse hits is the divisor-enumeration problem on the \(O(L)\) integers in the correction window. Thus the direct Hoying strip evaluator costs \(O(L\,\mathrm{polylog}\,N)\) by either side of the split.

The same obstruction appears in the partial first-Riesz sum. For \(A<\sqrt N\),
\[
\mathcal R_A(N)=\sum_{a\le A}\sum_{b\le N/a}(N-ab)
\]
is evaluated by the row formula in \(O(A)\) operations. There is no symmetric half-hyperbola to halve this prefix: all its \(A\) columns are on the short side.

### Why ordinary floor-quotient grouping does not help

For \(a\le A\), if \(A(A+1)<N\), then
\[
\frac Na-\frac N{a+1}=\frac{N}{a(a+1)}>1.
\]
Consequently the integers \(q_a=\lfloor N/a\rfloor\) are strictly decreasing throughout this range. The usual quotient-block optimization of the hyperbola formula groups repeated values of \(\lfloor N/a\rfloor\); here there are no repeats to group.

At the relevant scales \(A=N^{57/170}\), or \(A=N^{31/100}\) below, the inequality \(A(A+1)<N\) holds by a large power of \(N\). Hoying's formula therefore gives an exact \(O(A)\) computation of the troublesome partial Riesz prefix, but no sublinear-in-\(A\) shortcut.

## 3. The exact Bernoulli component of the correction

There is a sharper way to see what the row algorithm is being asked to sum. Use the Fourier convention
\[
\widehat f(\xi)=\int_{\mathbb R}f(u)e^{-2\pi i\xi u}\,du.
\]
The ramp \(r(u)=u_+\) satisfies \(r''=\delta_0\). Hence, in distributions,
\[
E''=\rho-\delta_0,
\qquad
\boxed{\widehat E(\xi)=\frac{1-\widehat\rho(\xi)}{4\pi^2\xi^2}\quad(\xi\ne0).}
\tag{3.1}
\]
Also
\[
\widehat E(0)=\int_{\mathbb R}E(u)\,du
=\frac12\int t^2\,d\rho(t)=\frac{m_2}{2}.
\tag{3.2}
\]
For an even smoothing density, Poisson summation in the row variable \(b\) gives, provided \(N>L\),
\[
\boxed{
\sum_{b\ge1}E(N-ab)
=
\frac{m_2}{2a}
+\frac{a}{2\pi^2}
 \sum_{h\ge1}
 \frac{\cos(2\pi hN/a)}{h^2}
 \left(1-\widehat\rho(h/a)\right).
}
\tag{3.3}
\]
There is no contribution from \(b\le0\), since then \(N-ab\ge N>L\) and \(E\) vanishes. Summing (3.3) over \(a\le Y\) gives the exact partial-column correction
\[
\boxed{
C_Y(N)=\frac{m_2}{2}H_Y+
\frac{1}{2\pi^2}
\sum_{a\le Y}a\sum_{h\ge1}
\frac{\cos(2\pi hN/a)}{h^2}
\left(1-\widehat\rho(h/a)\right).
}
\tag{3.4}
\]
This is the same identity as the existing Lean decomposition in **ThreeTen/BernoulliReal.lean** and **ThreeTen/FourierB2.lean**:
\[
C_Y(N)=\frac{m_2}{2}H_Y+
\frac12\sum_{a\le Y}a
\left[
B_2(\{N/a\})-
\int B_2(\{(N+t)/a\})\,d\rho(t)
\right].
\tag{3.5}
\]
Thus the local correction has a *universal sharp-ramp component*. For \(a\ll L\), \(\widehat\rho(h/a)\) is rapidly small for every nonzero integer \(h\), and the row is essentially
\[
\frac{m_2}{2a}+\frac a2 B_2(\{N/a\}).
\]
The smoothing profile changes the remaining filtered term, but it does not erase the \(1/\xi^2\) tail caused by the kink of the sharp ramp.

In particular, the concrete arithmetic core is a truncated reciprocal-Bernoulli sum
\[
\boxed{
\mathcal B_2(N;A)=\sum_{a\le A}aB_2(\{N/a\}),
\qquad A\lesssim L,
}
\tag{3.6}
\]
up to a rapidly small smoothing term when \(A/L\) is a negative power or a sufficiently small logarithmic ratio. The exact threshold and error depend on the chosen bump; (3.4), not this approximation, is the identity to use in a proof.

### Hoying's formula in floor-moment coordinates

Let \(q_a=\lfloor N/a\rfloor\), \(r_a=N-aq_a\), and \(H_A=\sum_{a\le A}1/a\). Since
\[
aB_2(r_a/a)=\frac{r_a^2}{a}-r_a+\frac a6,
\]
we obtain the exact finite identity
\[
\boxed{
\mathcal B_2(N;A)
=N^2H_A-2NQ_0+Q_2-NA+Q_1+\frac{A(A+1)}{12},
}
\tag{3.7}
\]
where
\[
Q_0=\sum_{a\le A}q_a,\qquad
Q_1=\sum_{a\le A}a q_a,\qquad
Q_2=\sum_{a\le A}a q_a^2.
\]
This is precisely the kind of expression that the Hoying row formula can evaluate. But it still requires the \(A\) distinct quotient values \(q_a\), so (3.7) is an exact reformulation, not a complexity improvement.

## 4. Comparison: Hoying versus Sladkey

| Evaluator | Relevant exact workload | Cost | Meets \(N^{3/10}\)? |
|---|---|---:|---|
| Hoying square-root | Full first Riesz sum | \(O(\sqrt N)\) | No |
| Hoying row formula | Partial Riesz prefix through \(A<\sqrt N\) | \(O(A)\) | No, when \(A=N^{31/100}\) |
| Hoying on the correction strip | \(O(L)\) nonempty small-factor rows, then sparse large-factor hits | \(O(L\,N^{o(1)})\) with the factorization baseline | No |
| Weighted Sladkey/Farey | Full global weighted first Riesz sum | \(N^{1/3+o(1)}\) | No |
| Li quartic table on a suitably smoothed finite dual | Finite, decaying dual region | \(N^{9/28+o(1)}\) in the established Li setup | No |
| Two-scale cubic high-cone plan | Conditional finite smoothed dual plus local correction | \(N^{26/85+o(1)}\) with individual correction factorizations | Not quite |

The Hoying formula remains valuable: it gives a short, exact, independent specification of the weighted sum, and its row identities are ideal for testing any new correction evaluator. But for this particular short strip, the square-root symmetry does not reduce the number of short-side rows. Globally, Sladkey is asymptotically better; locally, neither method by itself beats the length of the correction window.

## 5. A better quantified target from the two-scale high-cone plan

The repository's older audit **notes/old_notes/4-15_positive_quadrant_riesz_cone_audit.md**, §51, already contains a different architecture from the original \(17/19\) calculation. It smooths the first Riesz mean itself, so its dual weight decays and the undamped \(-1\) tail is avoided. It keeps the spatial cone boundary fixed at \(q_0=N^{1/5}\), and uses the cubic Li-table estimate
\[
T_{\rm high}=\widetilde O(N^{1/35}M^{5/7}),
\qquad M=N/H^2.
\]
With individual factorization of the \(H\)-integer correction, the balance is
\[
H=N^{26/85},\qquad T=N^{26/85+o(1)}.
\]
This is a conditional \(26/85\) route, not an unconditional theorem: the exact cone partition, selected-key table precision, endpoint terms, and rounding ledger remain open in §51.

It nevertheless gives a more useful target for correction algorithm B. Suppose a new correction evaluator costs \(N^{ch+o(1)}\) for \(H=N^h\). The high-cone exponent is
\[
\frac1{35}+\frac57(1-2h)=\frac{26}{35}-\frac{10h}{7}.
\]
Requiring both the high-cone cost and the correction cost to be at most \(N^{3/10+o(1)}\) gives
\[
h\ge\frac{31}{100},\qquad ch\le\frac3{10}.
\]
The cheapest admissible window is \(H=N^{31/100}\), and then
\[
\boxed{c\le\frac{30}{31}.}
\tag{5.1}
\]
So within this conditional two-scale architecture, we do **not** need the more aggressive \(17/19\) speedup from the original Li-balanced route. We need a correction evaluator taking
\[
\boxed{
N^{3/10+o(1)}
=H^{30/31+o(1)}
\quad\text{at}\quad H=N^{31/100}.
}
\tag{5.2}
\]
This is a saving of only \(1/31\) in the exponent relative to scanning the \(H\) correction values. That is a more focused and potentially more approachable problem.

It does not make the row enumeration disappear: Hoying still gives \(H\) rows. The concrete target is now to aggregate those rows, or the reciprocal-Bernoulli core (3.6), in \(H^{30/31+o(1)}\) time while retaining the smoothing-dependent part and all endpoint terms.

## 6. What has already been ruled out, and what remains open

The older positive-quadrant audit has tested several apparent escapes:

- A Poisson transform of the sharp-ramp component returns a partial Riesz/Bernoulli sum. Its exact normalization is recorded in §§25–26.
- Reapplying the one-dimensional B-process to the complementary reciprocal cone returns the original high-product kink kernel (§28).
- GCD/Farey and dilogarithm reorganizations do not, by themselves, compress the reciprocal sum (§§31–46).
- The higher-order spline identity has an exact same-cutoff matching with the partial Riesz block (§54), but the signs do not give a free cancellation.
- The proposed growing-order spline shortcut to \(N^{1/6+o(1)}\) was later falsified at the head columns: the local correction still contains the unsmoothed partial Riesz sum, as detailed in §60 and **notes/old_notes/4-15_cellwise_cutoff_transfer.md**.

These are obstructions to those specific transformations, not lower bounds for arbitrary algorithms.

The next useful mathematical lemma is therefore not another smoothing identity. It is an algorithmic theorem for one of the equivalent finite objects:
\[
\mathcal B_2(N;A)=\sum_{a\le A}aB_2(\{N/a\}),
\]
or the three floor moments \(Q_0,Q_1,Q_2\) in (3.7), or the full weighted strip with the filtered multiplier retained. At \(A=N^{31/100}\), ordinary quotient-block grouping is unavailable because the \(q_a\) are distinct. A successful method must use cancellation, a nontrivial reciprocal/Farey transform with a provable key-count saving, or a coupling to the existing cut-cell evaluator that avoids evaluating the partial Riesz block separately.

**Verdict on Hoying:** it does not beat Sladkey or the factorization baseline for Path B. It does give the cleanest exact row decomposition and the sharp reciprocal-Bernoulli subproblem. The new actionable target is the \(30/31\)-power correction algorithm in (5.2), conditional on closing the two-scale high-cone architecture.
