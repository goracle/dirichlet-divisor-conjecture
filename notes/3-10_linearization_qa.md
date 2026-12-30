# Q&A: why not linearize the lens (segments + curvature correction), or use phase-corrected Euler-Maclaurin on a parabola?

Status: research Q&A, priced from the notes' own cost model plus a brute-force check (below). Not a theorem. Companion to
`3-10_lens_barrier_picture.md` and the OPEN-BARRIER item in `3-10_roadmap.md`.

## Q1. Approximate the lens by straight segments, count points under each, correct for curvature on the next segment

Diagonal e-fold: x in [sqrt N, 2 sqrt N], y = N/x, curvature y'' ~ 2/sqrt N.
- A segment of length L deviates from its chord by L^2/(4 sqrt N). The sliver between chord and curve has area ~ L^3/(6 sqrt N).
- Chord count is a floor sum, polylog per segment. Segments: sqrt N / L.
- Sliver points (the "curvature correction") must be found one by one. Checked by brute force: sliver points ~ 0.062 L^2 per
  e-fold (N=1e10 and 1e12, L from N^{1/6}/2 to 8 N^{1/6}; e.g. N=1e12, L=799: 39491 = 0.0619 L^2).
- Total cost sqrt N / L + L^2/16, optimum L ~ N^{1/6}, cost N^{1/3} per e-fold. This IS the Sladkey/convex-hull method
  (Balog-Barany vertex count, `3-10_lens_barrier_picture.md` section 1). Already ruled out as a route to 3/10.
- Generalize: use degree-d polynomial pieces and assume exact point-counting under a degree-d polynomial costs polylog.
  Deviation L^{d+1} N^{-d/2}, one point per piece when L = N^{d/(2(d+2))}, pieces N^{1/(d+2)}: d=1: 1/3, d=2: 1/4, d=3: 1/5.
  d=2 would give N^{1/4+o(1)}, i.e. the full Dirichlet conjecture. So exact counting under a general parabola cannot be known
  polylog (it is the circle/divisor problem in miniature). For 3/10 one would need "degree 4/3": pieces L = N^{1/5}, with a sliver
  of N^{1/10} points per piece to be compressed, i.e. the same N^{1/10} compression the roadmap already names.
- Genuinely new content: the closed form 1/(d+2) and the "d=2 would prove DDC" sanity check. Everything else is the hull count.

## Q2. Phase-corrected Euler-Maclaurin / linearize under a parabola

Euler-Maclaurin: sum floor(f) = integral(f) - sum psi(f). psi has Fourier coefficients 1/h, so one needs H harmonics, and
truncation leaves ~ sqrt N / H boundary points (lattice points within 1/H of the curve), so H >= N^{1/2-theta} for error N^theta.
For each harmonic h the phase hN/x is a quadratic on a piece of length L with h L^3/N <= 1, and a quadratic exponential sum is
polylog (theta / Gauss reciprocity, `Cubic*`/theta machinery). Degree-d phase pieces: L = (N^{d/2}/h)^{1/(d+1)}, pieces
N^{1/(2(d+1))} h^{1/(d+1)}, total N^{1/(2(d+1))} H^{(d+2)/(d+1)} against error sqrt N / H. Balanced exponent (d+3)/(2(2d+3)):

| phase degree d | exponent | H |
|---|---|---|
| 1 (linear, geometric sums) | 2/5 = 0.400 | N^{1/10} |
| 2 (parabola, Gauss sums) | 5/14 = 0.357 | N^{1/7} |
| 3 (cubic, Hiary) | 1/3 = 0.333 | N^{1/6} |
| 4 | 7/22 = 0.318 | N^{2/11} |
| 5 | 4/13 = 0.308 | N^{5/26} |
| 6 | 3/10 exactly | N^{1/5} |

This reproduces the `w_nu` table of the roadmap (nu = d+1) and the 5/14 of the barrier note. So the parabola version of the idea is
priced: 5/14, worse than the plain linear segments (1/3). The cost is not the quadratic sums themselves but that the sawtooth needs
~N^{1/7} harmonics and each harmonic needs its own N^{1/6} h^{1/3} pieces. "Linearizing" a quadratic phase (completing the square,
Taylor-expanding e(h alpha x^2) around a linear phase) gives nothing: it keeps h alpha L^2 = O(1), i.e. the d=1 row (0.4).
Reciprocity (B-process) maps the quadratic phase to another quadratic with 1/alpha, which is the iteration already studied
(`4.13`-`4.16` threads); it does not reduce the harmonic count.

## Summary
- Q1 = Sladkey hull method: 1/3, tight for lines. New: polylog exact degree-2 counting would give 1/4 (impossible to expect).
- Q2 = harmonic EM: parabola 5/14. Needs polylog degree-6 phase sums for 3/10 (target lemma T6 in the roadmap).
- Nothing here beats the table-based 9/28 (Li).

## Addendum: do the cut cells with w >= p aggregate? (measured 2026-12-29)
Script `old_notes/correction_region_scripts/offs_wp_split.c` (offs.c plus a w/p bucket tally; D-frontier cut cells, window H=N^{2/5}).
Share of band mass (points in cut cells) by w/p, N = 1e10 / 1e12 / 1e14:
w/p < 1: 14.6% / 15.1% / 14.0%; [1,2): 14.3 / 14.4 / 15.0; [2,4): 22.7 / 19.8 / 19.4; [4,16): 33.8 / 36.3 / 34.9; >= 16: 14.6 / 14.5 / 16.7.
So w >= p cells carry ~86% of the mass (about 72% of the cells), and the w < p share does not decay with N. The arithmetic membership
count C_p is multiplicative only; even for w >= p this removes the congruence work, not the geometric per-cell band sum, and a
constant 14% remainder leaves the N^{2/15} deficit untouched. No exponent gain.

Why the w < p share is stable: w ~ sqrt(n)/D^{3/2} and D ~ P = N^{1/5}, so w/p ~ (P/D)^{3/2} (P/p) depends only on the ratios D/P and p/P,
which are N-free (the Farey measure in units of P). The 14-15% is a fixed Farey-geometry fraction, not a finite-N effect.
By omega(p) (N=1e16): fraction of mass with w<p is 14.2 / 13.0 / 13.8 / 16.6% for omega = 1,2,3,4 (cells 278/1544/1921/432; mass 7.5/37.4/44.9/10.2%).
No prime-factor class is rich in w<p cells. Script: `offs_wp_omega.c`.

## Addendum: do unimodular images of a cut cell help? (2026-12-29)
Lattice hull complexity of a region is GL2(Z)-invariant, so sampling group elements cannot lower it; measured how much the invariant compresses.
Per cut cell (D-frontier, window N^{2/5}), band points vs convex-hull vertices of the band point set
(`offs_dump_cells.c` dumps cells, `cell_hull_stats.py` computes):
| N | cells | mean band pts | mean hull verts | pts/verts |
|---|---|---|---|---|
| 1e10 | 180 | 218 | 18.7 | 11.7 |
| 1e12 | 524 | 605 | 35.9 | 16.9 |
| 1e14 | 1488 | 1631 | 68.9 | 23.7 |
Growth exponents (rough, polylog contaminated): pts ~ N^0.22, verts ~ N^0.14, so compression ~ N^0.08. Required: N^{1/10} for the 3/10 budget (N^{2/5} cut points in N^{3/10} time; equivalently N^{2/15} points per cell in N^{1/30}), N^{2/15} only for the 4/15 budget. The gap (0.08 vs 0.10) is within polylog/finite-N error: inconclusive.
Min lattice width over small directions at N=1e12 is ~238 against ~515 points: no thin direction to exploit.
Conclusion (corrected): hull-walk compresses about N^0.08 against N^0.10 needed for 3/10; close, but not distinguishable at N<=1e14. Group sampling cannot beat the invariant either way.

## Addendum: one-sided hull per cut cell to N=1e20 (2026-12-29)
`cell_hull_fast.c` (lower hull of lattice points just above the n1 and n0 curves inside each cell; points = band points).
N: cells / mean pts / mean hull vertices per curve / total hull vertices (both curves):
1e10: 180 / 218 / 18.8 / 6.8e3; 1e12: 524 / 606 / 36.2 / 3.8e4; 1e14: 1488 / 1631 / 69.3 / 2.06e5; 1e16: 4175 / 4279 / 131.3 / 1.10e6;
1e18: 11601 / 11090 / 247.2 / 5.74e6; 1e20: 31935 / 28465 / 463.1 / 2.96e7.
Total hull vertices / N^{1/3}: 3.14, 3.80, 4.44, 5.09, 5.74, 6.37: linear in ln N (+0.65 per two decades), i.e. N^{1/3} ln N. totV/N^{0.3} grows 6.8 -> 29.6.
Local exponent of total vertices per two decades: 0.3745, 0.367, 0.363, 0.359, 0.356 -> 1/3. Compression (pts / total vertices) local exponent 0.079 -> 0.068 -> 1/15.
So hull-walking compresses by N^{1/15} asymptotically (N^{2/5} cut points over N^{1/3} work), not the N^{1/10} needed for 3/10. This supersedes the "inconclusive" 0.08-vs-0.10 remark above.

## Addendum: ray-grouping idea (primitive dual direction) and the termwise cell-to-ray test (2026-12-29)
Grouping dual pairs (h,m) = g(u,v), gcd(u,v)=1 makes the phase 2 g sqrt(N uv) linear in g, and the smooth multiple-sum along a ray is polylog
(Poisson, Gevrey cutoff). But it compresses only the multiples: #rays with uv <= M is sum 2^{omega(n)} ~ (6/pi^2) M ln M vs sum d(n) ~ M ln M
(numerically 19,214,187 vs 29,326,296 at M = 2e6, ratio 0.655), i.e. a constant factor, since typical rays have D ~ M and only g = 1 in range.
The N^{4/15} claim therefore needs the unproved identity cell sum = one ray contribution.
Test (`cell_ray_phase_test.py`, D-frontier cells, D = (a1+a2)(b1+b2)): deviation e of each cell's exact weighted sum from its smooth integral, correlated with cos/sin(2 pi * 2 g sqrt(N D)).
N=1e12: weighted |corr| <= 0.054 (null +-0.044); N=1e14: <= 0.040 (null +-0.026). Plain count deviation is one-signed (98-99% negative) with weak corr 0.09-0.15, r^2 < 2%.
No termwise cell-to-ray identity is visible (first-order test only: constant phase offsets covered by cos+sin, other D-parametrizations not tried).

## Addendum: spine-slice parametrization V = mA + nB0 and Taylor-block count (2026-12-29)
GPT-derived coordinates: 4pD(m,n) = (2pm+Kn)^2 - n^2 (checked algebraically; discriminant 1), slices (A,n) with q n^2 <= D* = N^{1/3}.
`spine_slice_blocks.py` enumerates them (p = ab <= P = N^{1/5}, B0 = first spine vector with q > P):
N = 1e12..1e18: slices 3.8e3, 1.6e4, 6.4e4, 2.5e5 (N^{4/15} times slowly decaying logs); total terms 2.2e4 .. 3.8e6 = 2.2 .. 3.8 x N^{1/3} (log growth).
Blocks per slice for degree-d Taylor pieces (residual < 1): local exponent 0.089 (d=2), 0.067 (d=3), 0.053 (d=4), 0.033 (d=7), matching 4/(15(d+1)) exactly.
So the count model E_d = 4/15 + 4/(15(d+1)) is right as a block count, but each block needs a polylog degree-d evaluator; with degree <= 2 (only one available) E_2 = 0.3556 > 1/3.
Under 9/28 = 0.3214 needs a polylog degree >= 4 block evaluator (E_4 = 0.3200, thin margin), degree 7 for exactly 3/10. No such evaluator exists (Li tables cost K^{d(d-1)/2}).
Also still needs the cell-to-dual identity (negative ray-phase test above).

## Addendum: cubic Hiary on the spine slices (2026-12-29)
`spine_slice_hiary_cubic.py`. Cubic evaluator constraints taken from `3-10_cubic_balance.md` (not re-derived from Hiary Thm 2.2): quartic remainder <= 1, cubic range Q3 <= K (terms per block),
precomputation Q3^4 <= N^{3/10}. On the (A,n) slices, N = 1e12..1e18:
total terms 2.2e4 .. 3.8e6; blocks if a polylog cubic evaluator had no Q3 constraint 1.0e4 .. 1.7e6; blocks with Q3 <= K 1.3e4 .. 2.7e6 (Q3 <= N^{3/40} not binding).
Local exponents: terms 0.382, 0.372, 0.366; cubic-polylog 0.376, 0.368, 0.362; Hiary with Q3<=K 0.394, 0.385, 0.377.
Compression vs direct summation only ~1.4x at 1e18 and the block exponent is not below the direct one: consistent with the notes' 5/14 for cubic FL pushed to the diagonal.

## Addendum: dual (S,j) coordinates per cut cell (GPT's CRT reduction), measured 2026-12-29
`cell_dual_sj_test.py`. Per D-frontier cut cell: dual strip |UV - N| <= N^{1/3}, U over the cell's primal x-extent; sigma = a1+a2, tau = b1+b2, D = sigma tau,
lambda = CRT root (-1 mod 2 sigma, +1 mod 2 tau), S = sigma U + tau V, T = sigma U - tau V, j = (T - lambda S)/(2D). The congruence T = lambda S mod 2D held for all points (0 failures), so the algebra is right.
N = 1e10 / 1e12 / 1e14: dual points per cell 57 / 107 / 202 (exponent 0.137 ~ 2/15); distinct j 48 / 95 / 187 (exponent 0.146); mean S per j 1.13 / 1.09 (max-per-j mean 6.5 / 8).
So the strip is essentially one point per j: no compression available from a one-dimensional sum over j (would need ~N^{1/10} j-values with several S each). The N^{1/10} per-cell target is not reached by this structure.

## Addendum: Kloosterman-structure diagnostic on cut-cell residuals (GPT proposal), measured 2026-12-29
`cell_kloosterman_diag.py` (needs ray.py's exact-vs-smooth cell sums). Cells grouped by (sigma = a+c, k = floor(tau/sigma)), sorted by r = tau mod sigma, residual E(r) = exact cell contribution minus smooth integral
(weighted sum of N-xy, and plain count), group mean removed, then max over (u,v) != 0 of |sum_r E(r) e(-(u r + v rbar)/sigma)| / ||E||_2, against a shuffled-E null.
Groups with >= 8 cells: 3 (N=1e12), 17 (1e14), 87 (1e16, 994 cells; mean size 11.4, max 26: the alpha-range restriction keeps groups small).
Observed / null: 1.006, 0.943 (1e12); 0.994, 0.999 (1e14); 1.004, 0.997 (1e16) (weighted, count).
So E has no sparse/low-frequency expansion in the Kloosterman characters (observed = shuffled null to ~0.5%): nothing for Weil-type cancellation to act on. Caveats: small groups (power limited), residual means not removed by a refined smooth term.

## Addendum: position-space view of the dual sum (block sums of psi(N/m))
Test (N=1e12, m near sqrt N, `block_sawtooth_sums.py`): rms of S(L)=sum_{m in block of length L} psi(N/m).
- L=10..300: rms ~ 0.29*sqrt(L) (= sqrt(1/12 L), pure random-walk, no coherence).
- L>=1000: rms ~ 0.48*sqrt(L) (extra correlation from the curve's smooth phase), still sqrt(L) scaling to L=1e5.
- max |S| saturates ~ 440-460 for L>=1000: rare coherent stretches (near-rational slope = the long hull pieces); typical blocks are square-root-cancelling.
Reading: hull walk pays ~L per block for the sliver; dual sum sees sqrt(L) size sums, i.e. it uses the cancellation. The gap 1/3 vs 9/28 is how much of this sqrt(L) cancellation can be evaluated (not merely bounded) with cubic-phase pieces. Not a proof, no 1/84 accounting verified.

## Addendum: how much is left after removing the quadratic phase (block of N/m, N=1e12, m~1e6)
`block_quadratic_residual.py`: S=sum e(N/m) over a block of length L vs S_quad (phase replaced by its degree-2 Taylor poly at block centre; that sum is polylog-evaluable).
L<=1000: error ~0. L=3000: rms err 1.4 vs |S|~25 (6%). L=1e4: err ~ |S| (cubic term matters). L>=2e4: err 1.1-1.4x|S|.
Threshold L* ~ N^{1/3} (cubic phase N L^3/(8m^4) ~ 1 cycle at m~sqrt N). |S| ~ sqrt(L) to ~L^{0.6}: the quadratic model captures the block until L~N^{1/3}, then the cubic part is the whole answer.

## Addendum: oscillatory hull recovery test (GPT proposal), N=1e12, 1e5 columns near x=1e6
`hull_oscillatory_resolution.py`: true hull V=651. Column ambiguous at harmonic cutoff H if dist(f,Z)<1/H. Violators = ambiguous columns whose point lies below the hull of resolved columns.
H=4..65536: ambiguous 50235/12645/3250/874/233/67/24/13; ambiguous hull vertices 650/649/648/354/95/25/7/5; violators 24831/6196/1531/402/95/24/6/4.
Unresolved set collapses onto hull vertices (violators ~ ambiguous hull vertices) but only once H>~1e3, costing >= H harmonics >= V; at H=1024 still 95 of 651 corners unresolved. No compression: hull corners ARE the near-integer columns, so resolving them costs their own count.

## Addendum: is the hull walk's edge sequence a plain Gauss-Kuzmin chain? (N=1e12, 1e6 columns near x=1e6)
`hull_edge_chain_stats.py`: 4765 corners. Edge multiplicity g: P(1)=.571,P(2)=.166,P(3)=.078,P(>=4)=.185 vs Gauss-Kuzmin .415,.170,.093,.322 (not GK: g=1 over-represented, tail thinner). det of consecutive primitive edges: 1 for 3491/4763 (73%), 2:588, 3:303, 4:128, ... (curvature breaks the pure Klein-sail det=1). lag-1 corr of log g = -0.19, lag-2 = -0.03: real short-range anticorrelation. Structure exists; whether it is exploitable is untested.

## Addendum: fit of a next-edge predictor (N=1e12; train x in [1e6,3e6), test x in [4e6,6e6))
`hull_edge_predictor_fit.py`: symbol = (a,b,g) with next primitive edge = a*e_i + b*e_{i-1}, multiplicity g (523 distinct symbols in a 1e6-column arc; ~77% have integer a,b). Held-out hit rate (top-1/5/20): order-0 9.6/25/52%; order-1 (659 contexts) 20/55/77%; order-2 (2460 contexts) 19/44/51% (sparse). In-sample H(next|prev)=3.1 bits vs H0=6.8 is mostly estimator bias. So the previous edge doubles top-1 accuracy but the sequence is far from predictable from edge history alone; exact prediction needs the geometric state (position vs curve) = the arithmetic itself.

## Addendum: ML fit of next hull-edge length from cheap local state (N=1e12; train x in [1e6,4e6), test x in [4e6,7e6))
`hull_edge_nn_fit.py`: target log(next dx). Features: previous two edges, gap d of current corner to the curve, sagitta scales sqrt(2d/kappa), sqrt(2(1-d)/kappa), slope. rms log error: predict-train-mean 1.08; prev dx 0.67; GBM prev edges 0.61; +gap 0.58; +all 0.67. Exact-dx hit <=0.2%; within 10%: 15-16% at best. MLP 64x64 diverged on test (feature range shift; not informative). No cheap local state predicts the next corner beyond a ~1.8x factor; exact prediction needs the arithmetic.

## Addendum: large neural fit of next hull-edge length (scripts in correction_region_scripts/nn_hull)
Data: lower hull of (x, floor(N/x)+1), x in [sqrtN/4, sqrtN], N=1e12..1e18 (corners 9.5k/44k/207k/960k; ~N^{1/3}). Target log(dx_next)-(1/6)ln N. Features: previous 16 edges, gap, curvature, slope, sagitta scales.
Train N=1e16+1e18 (80% of x, 933k edges), 6.3M-param residual MLP (1024x6), 8 epochs, CPU:
- held-out x block, N=1e18: rms log err 0.315 vs const 0.464 (R2 0.54; within10% 33%; within1% 3.6%); N=1e16: 0.336 vs 0.466 (R2 0.48).
- extrapolation: N=1e14 0.430 (GBM 0.453, const 0.608); N=1e12 0.546 (GBM 0.469) -> signal does not transfer downward in N.
- GBM baseline on held-out blocks R2 0.02-0.03. Small-data runs (200k edges, 2.4M params) showed no signal; 64-column residue lookahead overfit and was worse.
Reading: real learnable structure in edge sequence given enough data, but typical miss ~37% in edge length, exact edges not predicted, and transfer across N is poor. No compression claim.
