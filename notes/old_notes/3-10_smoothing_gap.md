# Smoothing gap between OscFastLink and the repo's hS (found 2026-12-14)

## What is proved (OscFastLink, once green)
Per shift x = N+t, the UNSMOOTHED Osc integrand
  -(1/2) sum_{a<=Y} a B2({x/a}) = -(1/(2 pi^2)) sum_a a sum_n n^-2 cos(2 pi n x/a)
is evaluated by (middle part) + (J dyadic bands, colFast) with error errBound, and
oscS_fast_error averages a uniform pointwise error against psi.
Truncation is the unsmoothed one: M must be >= N Y^2 -> J ~ log2(M/H) bands (still O(log N)).

## What is NOT proved
cS (the evaluator output) = elem + integral_psi oscG(N+t) dt.  That t-average has no closed form
and no quadrature theorem yet.  The repo's route instead puts the smoothing in FREQUENCY space:
  Osc_trunc = -(1/(2 pi^2)) sum_{n<=M} n^-2 sum_a a cos(2 pi n N/a) sinc(2 pi n h/a)^r
with the dual tail (a/(2 pi h M))^r / M (box_tail_le), so M can be only ~ r H * polylog.
My band kernels have no column-dependent factor sinc^r(2 pi n h/a).

## Three ways to close it
1. Quadrature in t: oscG(N+t) is piecewise polynomial in t (colDist is piecewise linear in x,
   colFast polynomial in colDist, hiF a trig polynomial); integrate against the box spline
   exactly (piecewise polynomial density) or by a theorem-backed rule.  Cost: the number of
   breakpoints of colDist(N+t, a) for t in [-L, L], a<=Y.  Probably too many (~L/a * Y).
2. Finite-difference form of the box spline: sinc(s)^r = (2 i s)^-r sum_k (-1)^k C(r,k) e^{i(r-2k)s}
   turns the smoothing into r+1 SHIFTS N + (r-2k)h with weights (a/(2 pi h))^r n^-r (a-dependence is
   a constant only).  Then the same band machinery applies at r+1 shifts with weight n^{-2-r}.
   Cancellation is severe (C(r,k) (a/(h n))^r), so working precision grows by r log r bits
   (polylog).  This seems the most promising and is exact algebra.
3. Taylor-expand sigma_a(n) = sinc^r in n inside each band (needs a width/period check:
   period of the oscillation in n is a/(2h) <= r H / 2, comparable to the lowest band width).

## Consequence for the parameters
With smoothing in frequency, M ~ r H polylog, so only O(log r) bands are needed (not log N).
