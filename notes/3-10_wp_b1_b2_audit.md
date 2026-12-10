# WP-B1/B2 audit: exact finite-sum and Poisson interfaces

**Status: design-only companion note, 2026-12-09.** This records the exact interfaces and
edge cases visible from `SmoothSBox.lean`, `ColumnPoisson.lean`, and
`PoissonInterval.lean`. It deliberately adds no Lean source while the newly written
ThreeTen modules are awaiting their first build.

## 1. WP-B1: the frequency-regrouping identity

The useful pointwise bridge is the all-frequency identity
[
 a,operatorname{oscInner}(h,r,N,a,n)
 = rac{1}{n^2},gcolR(h,r,N,n,a),
 	ag{1.1}
]
where `1 / (n : ℝ)^2` is interpreted in `ℝ), exactly as in the existing definitions.
It holds for every natural `n), including zero.

For `n ≥ 1), (1.1) is precisely `oscInner_eq_gcol` followed by cancellation of
`(n : ℝ)^2 ≠ 0`:
[
 aigl(n^2operatorname{oscInner}(h,r,N,a,n)igr)=gcolR(h,r,N,n,a).
]
For `n = 0), both sides of (1.1) vanish because `1 / 0^2 = 0`.

**Do not** try to prove `gcolR h r N 0 a = 0` in the zero-frequency case. When
`r = 0), the definition gives `gcolR h 0 N 0 a = a` (the sinc factor is raised to
the zeroth power). The zero is supplied by the separate outer factor `1 / 0^2`.
This is the only subtlety in the regrouping.

The exact target for the new `OscRegroup.lean` is:
[
egin{aligned}
operatorname{oscTrunc}(h,r,N,Y,M)
= -rac{1}{2pi^2}
sum_{ninoperatorname{range}(M+1)}
 rac{1}{n^2}
 sum_{ain Ioc(0,Y)}gcolR(h,r,N,n,a).
end{aligned}
	ag{1.2}
]
Here the finset variable `a` is natural and is coerced to `ℝ` at the call to
`gcolR`.

Proof skeleton:

1. Unfold `oscTrunc`.
2. Push the factor `(a : ℝ)` through the inner finite sum with
   `Finset.mul_sum`.
3. Swap the finite sums with `Finset.sum_comm`.
4. Apply (1.1) pointwise in `a` and `n`.
5. Pull `1 / (n : ℝ)^2` outside the inner `a)-sum with
   `Finset.mul_sum`.

There is no convergence or summability argument in WP-B1: both sums are finite.
No positivity assumptions on `h`, `r), `N`, or `Y` are needed for (1.2), since
the proof only uses the definitions and the positive-frequency bridge. If the bridge
lemma is stated with the existing `hh` and `ha` assumptions, use the zero-frequency
case separately and supply those hypotheses only in the positive-frequency branch.

## 2. WP-B2: isolate the first column, then apply Poisson

For `1 ≤ Y`, the finite-set partition is
[
 Ioc(0,Y)={1}sqcup Ioc(1,Y),
]
so for `n ≥ 1`:
[
sum_{ain Ioc(0,Y)}gcol(h,r,N,n,a)
=
gcol(h,r,N,n,1)+
sum_{ain Ioc(1,Y)}gcol(h,r,N,n,a).
	ag{2.1}
]
The complex-valued `gcol` is the right interface for Poisson; the real-valued
`gcolR` is the right interface for the finite real sum in (1.2).

Now instantiate the existing theorem
`gcol_poisson hh r N hn 1 Y h1 h1Y`. It gives
[
egin{aligned}
operatorname{HasSum}Bigl(
 kmapsto 2int_1^Y
   cosW(k+1,t),gcol(h,r,N,n,t),quad
 &sum_{ain Ioc(1,Y)}gcol(h,r,N,n,a)\
 &-int_1^Y gcol(h,r,N,n,t),dt
 -rac{gcol(h,r,N,n,Y)-gcol(h,r,N,n,1)}2
Bigr).
end{aligned}
	ag{2.2}
]
Combining (2.1) and (2.2), the exact endpoint form is
[
sum_{ain Ioc(0,Y)}gcol(h,r,N,n,a)
=
int_1^Y gcol(h,r,N,n,t),dt
+rac{gcol(h,r,N,n,1)+gcol(h,r,N,n,Y)}2
+sum_{kgeq0}^{!*}2int_1^Y
 cosW(k+1,t)gcol(h,r,N,n,t),dt,
	ag{2.3}
]
where the starred sum is represented by the `HasSum` in (2.2). In particular, after
splitting off `a = 1`, the lower endpoint terms combine to the half-weight
`gcol(...,1)/2`; they do not remain as a full `gcol(...,1)` plus an independent
unpaired boundary term.

## 3. The first-column bound and its parameter dependency

For `h > 0`, `n ≥ 1`, and every natural spline order `r`, the pointwise estimate is
[
left|gcolR(h,r,N,n,1)ight|
leq left(rac{1}{2pi n h}ight)^r.
	ag{3.1}
]
This follows directly from `gcolR`, `|cos| ≤ 1`, and
`|sin x| ≤ 1`; the denominator `2πnh` is positive. The estimate is valid at
`r = 0), where it only says `|gcolR| ≤ 1`.

To call the term negligible, the parameter choice matters. In the conditional
(3/10) balance, the spline order is (r=lceil Clog Nceil) and
(h=2L/r), with (L=N^{3/10}). Hence the base (1/(2pi h)) tends to zero while
the exponent grows like (log N), giving super-polynomial decay. The Lean lemma
should prove (3.1) independently of this asymptotic parameter substitution; the
later parameter lemma should discharge the required (1/N) budget.

Since the regrouped Fourier sum also carries (1/n^2), summing the first-column
contribution over (ngeq1) costs at most
[
left(rac1{2pi h}ight)^rsum_{ngeq1}n^{-2},
]
so no extra factor (M) is needed.

## 4. Scope boundary

WP-B1 is an exact finite rearrangement. WP-B2 is an exact finite partition plus the
already-proved `gcol_poisson` theorem. The analytic remainder is not discharged by
either package: the (a=1) decay must be combined with the actual (h,r) choice,
and the (k)-row series still needs the endpoint/nonstationary analysis assigned to
WP-B3 and later packages.
