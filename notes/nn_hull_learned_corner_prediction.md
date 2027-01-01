# Learned prediction of hull-walk corners (nn_hull/)

Question: can a network trained on spatial hull-walk data support an exponent below the walk's N^{1/3} ln N, in particular 9/28?

## Setup
- Data: lower hull of lattice points (x, floor(N/x)+1), x in [0.7 sqrt N, sqrt N], random N from 1e13 to 1e21, up to 400k corners per N (`nn_hull/rs`, Rust `hullgen`, byte-identical to the C version).
- Coding: edge e_{k+1} = a p_k + b g_k in the lattice basis (p_k = primitive part of e_k, g_k with det(p_k,g_k)=1, 0<=g_k.x<p_k.x). (a,b) are small integers; the 512 most common pairs are classes. The marginal law of (a,b) is the same at every N (5.55 bits).
- Trained on N <= 1e19 (2.2M corners), tested on N ~ 5e20 (e20) and 3e21 (e21), never seen in training.
- Model: 5x1024 GELU MLP, softmax over 512 classes, AdamW, 6 epochs. Trained by the hand-written wgpu trainer `nn_hull/rs/src/bin/gputrain.rs` (gradients match an f64 CPU reference to 4e-7).

## Results (test, extrapolated N)
| features | CE bits/corner (e20 / e21) | exact next edge (e20 / e21) |
|---|---|---|
| none (marginal) | 5.55 | 13% |
| order-2 n-gram on codes | 3.65 | - |
| last 12 (a,b,gcd) codes | 1.58 / 1.57 | 54.3% / 54.3% |
| + exact gap of the corner to the curve, curvature-normalised scale | 0.52 / 0.68 | 85.3% / 81.3% |
| + feasibility heights of 48 candidate next corners (exact integer arithmetic) | 0.15 / 0.19 | 96.1% / 94.9% |

Miss rate grows from e20 to e21 in every row with the gap features (14.7 -> 18.7%, 3.9 -> 5.1%): the model does not transfer perfectly to larger N.

## Cost accounting
- A per-corner predictor, however accurate, still produces and verifies every corner: cost >= (number of corners) = N^{1/3} ln N. Exponent stays 1/3 for any accuracy p < 1 or p = 1.
- The most accurate model needs 48 exact candidate evaluations per corner as input, more than the O(log) Stern-Brocot step that finds the next corner directly. It is not competitive as an algorithm.
- To reach 9/28 one needs a block predictor resolving about N^{1/3 - 9/28} = N^{1/84} corners per unit of verified work. At N = 1e21 that is 1.8 (1.45 at 1e14), comparable to the ln N factor and to constants: exponents 1/3 and 9/28 cannot be told apart empirically on N <= 1e21.
- If misses were independent, a block of m corners is exact with probability p^m; with p = 0.95 (best model) m = 8 gives 0.66. No multi-corner block predictor was trained here.

## Block prediction from compact state (state = last 12 codes + gap + scale; one network per offset j, trained on N <= 1e19, 4 epochs)
Exact (a,b) code j corners ahead, tested at e20 / e21: j=1 83% / 79%, j=2 52% / 51%, j=3 38% / 38%, j=4 33% / 32%, j=6 26% / 26%, j=8 22% / 22% (marginal baseline 13%). Cross-entropy rises from 0.76 bits (j=1) to 3.95 bits (j=8), i.e. toward the unconditional 5.5 bits.
Joint exactness of whole blocks (all offsets right at once, e21): 2 corners 43%, 3 corners 20%, 4 corners 8%, checkpoints {1,2,3,4,6,8} 0.85%. Errors are positively correlated (joint above the independent product), but exact blocks beyond 2 to 3 corners essentially never happen.
Reading: the compact state carries information about only the next 1 to 2 corners; beyond that the arithmetic of N must be consulted again. This is the evidence against exact block jumps from a learned compact state.

## Block aggregate: sawtooth sum S(v0,g) = sum_{j<g} psi(N/(v0+j)) (N < 9.2e18, v0 in [0.5,1] sqrt N)
Target binned into 256 equal-count bins (blind guess = 8 bits). Information gained, in bits, on held-out blocks and on larger unseen N (5e18..9e18):
| g | local Taylor data of N/v only | + continued-fraction structure of the slope (quotients, convergent denominators relative to g, offset of alpha in each convergent lattice) |
|---|---|---|
| 4 | 6.0 | 6.0 |
| 16 | 1.3 | 3.3 |
| 64 | 0.49 | 1.66 |
| 256 | 0.27 | 1.35 |
| 1024 | 0.20 | 1.0 |
Reading: the block sum is not learnable from raw slope and offset, but adding the Euclidean (continued-fraction) structure of the slope multiplies the information by 3 to 5 at every block length, and the decay with g becomes slow. This is the structure the analytic reciprocity recursion uses. Still far from the accuracy needed (the count needs absolute error well below 1; a 1-bit gain at g=1024 leaves error of order the standard deviation of S, about 10). Not yet tried: Ostrowski digits of alpha, the quadratic term beta j^2 through the recursion, Fourier-side targets e(hS), regression instead of bins, longer training.

## Fourier-side block sums (the quantity the analytic method evaluates)
Targets T_h = g^{-1/2} sum_{j<g} e(h N/(v0+j)), h=1..4 (Re, Im) and the sawtooth sum, regressed jointly (MSE). Features: local Taylor data + continued-fraction structure of the slope (quotients, q_k/g, delta_k g, q_k alpha mod 1) + log(beta q_k^2) at each convergent scale (is the quadratic term negligible at that scale). 1024-wide x 4 hidden, 4 epochs, trained on N in [1e16, 4e18], tested on unseen blocks and on unseen larger N in [5e18, 9e18]:
| g | train blocks | R^2 unseen N (5e18..9e18) | R^2 unseen blocks |
|---|---|---|---|
| 16 | 1.2M | 0.992 | 0.992 |
| 64 | 1.2M | 0.963 | 0.965 |
| 256 | 0.8M | 0.892 | 0.896 |
| 1024 | 0.6M | 0.404 | 0.404 |
Unlike the binned sawtooth sum (previous section) the exponential sums are learned well, and identically on larger N. R^2 0.99 still means about 10% relative error per block, and g = 1024 is data- and capacity-limited (fewest training blocks, hardest function).
g = 1024 with 3.0M training blocks, lr 5e-4, 1024x(3+1) MLP, 6 epochs: R^2 0.908 (unseen N) / 0.915 (unseen blocks). The earlier 0.40 was data and optimisation limited (a 5-hidden-layer lr 2e-3 run diverged to R^2 0). Heavy-tailed targets: |T_h|/sqrt(g) reaches sqrt(g) when the local phase is nearly constant, and these blocks dominate the MSE.
g = 4096 with the same budget (3.0M blocks, same model, 6 epochs): R^2 0.614 (unseen N) / 0.580 (unseen blocks). Accuracy at fixed budget falls with g (0.99, 0.96, 0.89, 0.91 with 5x data, 0.61); whether more data and capacity restore it at 4096 is untested.
With recursion features and a long schedule (30 epochs, 5 hidden layers, 3.0M blocks): g=1024 R^2 0.975/0.976 (unseen N e20/e21); g=4096 R^2 0.852/0.849 (train-set 0.927). The earlier gaps were underfitting; longer training closes much of it, and 4096 still has a train/test gap of ~0.08, so more data now helps.
With 10.0M training blocks (streamed from disk), recursion features, 30 epochs, 5 hidden layers: g=4096 R^2 0.949 (e20) / 0.941 (e21) on unseen larger N, train-set 0.966. Gap train-test 0.02, so data scaling largely closed the overfit; still about 24% amplitude error per block (sqrt(1-R^2)), not exact.
g = 16384 (4.0M train blocks, same model, 30 epochs, gradient clip at residual 3, lr 3e-4; an unclipped lr 5e-4 run diverged to R^2 0 because blocks with |target| up to ~sqrt(g)=128 dominate the squared error): train-set R^2 0.906, unseen N R^2 0.389 (e20) / 0.235 (e21). Versus g=4096 with 3M blocks (test 0.85, train 0.93): at fixed data scale accuracy on unseen N does not hold as g grows; the generalization gap widens sharply. Brute-force data scaling (3M to 10M took g=4096 from 0.85 to 0.94) would need far more data at 16384, so the next step is analytic-main-term-plus-learned-residual, not more blocks.
Cost reality: one network evaluation is ~1e7 flops, a direct block sum at g=1024 about 5e3 flops, so at these N the network is ~2000x slower than summing the block; it only wins asymptotically if accuracy holds up to g >~ 1e7 (N^{1/6} = 1e7 at N = 1e42).
Block length needed: the column range is ~ sqrt N, so a block length g gives sqrt(N)/g blocks. g = N^{1/6} reproduces the N^{1/3} baseline (g ~ 1e3 at N = 1e18, exactly the hardest case above); 9/28 needs g = N^{5/28} (about 1.6e3 at N = 1e18), i.e. the same g scale, so what matters is exactness at g ~ 1e3 to 1e4, not growth in g that these N can resolve.

## Verdict
Predictability: yes, strongly, from compact state plus exact local arithmetic. Compressibility: constant rate, residual 0.5 bits/corner without lookahead, 0.15 with, so information grows like the corner count. Fast evaluation by composing transition operators: not shown; the (a,b) sequence is not periodic or grammar-like at the measured depth. Nothing here supports an exponent below 1/3, and the 9/28 route stays the dual-sum/table machinery.

## Exactness requirement and exact-evaluator findings (current state)
- Block targets are exactly a quadratic exponential sum (cubic phase error ~1e-11 cycles at g=16384); nn_hull/exact/proto.py evaluates one by Poisson + Fresnel, 41 terms, ~3e-6 abs error vs brute force, cost independent of g.
- Cost models (nn_hull/rs/src/bin/exactcost.rs, measured on 20 cores): one-level scheme log_N cost 0.43 (N=1e14) -> 0.355 (1e26), falling toward 1/3; adding a Poisson-dual stage does not lower it (0.369 at 1e26). Exact smooth-block evaluation stays at the 1/3 barrier.
- Weyl/van der Corput differencing bound (weyl.rs, g=4096): true |S|^2/g ~0 near v0~N^0.5, ~0.7 at N^0.4; bound/g is 27-4000x larger. The proven-style bound is far looser than the truth.
- Tolerance: with independent per-block errors of rms e (in units of the T targets, rms ~0.7), the error on the full sum is e*N^(1/4). To pin Delta(N) to O(1) needs e <~ 0.5 N^(-1/4) (1.6e-5 at N=1e18), i.e. R^2 ~ 1 - 5e-10. Current best R^2 0.94 (g=4096) gives e ~0.2, error ~6e3 at N=1e18.
- Strip-count objective (strip.rs, g=4096, 6000 blocks/setting): C = sum_j f(frac(N/v_j)), f = indicator[0,w) smoothed by a box of width delta. Variance of the normalised block count explained by Fourier harmonics h<=H (exact coefficients): sharp w=0.5: H=4 0.89, H=16 0.97; w=0.1: H=4 0.66-0.71, H=16 0.92-0.94. Smoothed delta=0.25: w=0.5 H=4 0.998; w=0.1 H=2 0.92, H=4 0.977, H=8 0.999. Smoothing across the boundary makes a handful of harmonics sufficient; the sharp boundary needs many.
- Smoothing-layer error (strip.rs, g=4096, w=0.25, v0~N^0.40): rms block error of smooth-vs-sharp count = 0.40*sqrt(delta) (0.040 at delta=0.01, 0.071 at 0.03, 0.127 at 0.1, 0.202 at 0.25), independent of g. Harmonics needed for a smoothed edge ~ 1/delta.
- Heuristic exponent ladder (NOT a proof; ignores low-v region and per-block evaluator cost): if blocks are evaluated exactly for a phase polynomial of degree d, validity needs g <~ N^(d/(2(d+1))) at v~sqrt N, and with layer width delta~g^(-1/2) the cost is sqrt(N)/sqrt(g) = N^(1/2 - d/(4(d+1))): d=2 -> 1/3, d=3 -> 5/16, d=4 -> 3/10, d=5 -> 7/24; 9/28 corresponds to d=2.5.
- Cubic-phase Poisson evaluator (nn_hull/exact/cubic.py): centred block, exact frac(N/vc^2), near-stationary Poisson term by quadrature, other terms by boundary-term series; error 1e-5 of sqrt(g) vs brute force at g up to 2e5 (stationary blocks |S|~4.8 sqrt g), 9e-7 at g=2e6 (no stationary point). Near term costs O(p2 g^2 + qwin g) quadrature nodes, so per-block cost is O(g) not O(1) until the near term has a closed form (Airy-type for d=3).
- Total-cost model with that quadrature profile (exactcost2.rs, d=2): log_N cost 0.45 and rising, i.e. worse than the 1/3 of the O(1)-Fresnel model; the ladder exponents (1/3, 5/16, 3/10) require a closed-form near term, not yet built. d=3 and 4 runs timed out at 500 s.
- cubic2.py: the near-stationary Poisson term is now O(1): a window of K=6 chirp cycles around the stationary point by 360-node Gauss-Legendre quadrature, remainder by boundary series; same accuracy as full quadrature (1e-5 of sqrt(g)), flat 360 nodes from g=1e5 to 2e5.
- exactcost2 with the flat block profile (100 + 360 max(1, 2 qwin) units): degrees 2, 3 and 4 all give local exponent -> 1/3 (0.326/0.333/0.334 at N=1e32). Raising the degree shrinks the block count but not the floor: the number of near-stationary Poisson terms summed over all blocks is ~ N/A^2, which with direct cost A gives N^(1/3) for every d. Going below 1/3 needs the near terms at small v to be handled in bulk (a second dual/B-process step on those terms), not a better per-block evaluator.
- Block-error accumulation (growth.rs, g=1024, w=0.25, delta=0.05, 400 trials, N=1e14..1e17): rms of the running sum of block errors over B consecutive blocks grows as B^0.5 (slopes 0.46-0.55) up to B~256 at v0~N^0.36/0.40/0.45, for both the raw strip-count fluctuation (B=1: 13, ~0.41 sqrt(columns)) and the smoothing-layer error (B=1: 2.8). Beyond B~1000 the slope rises to 0.6 at v0~N^0.36-0.40 (0.5 at N^0.45); that range spans a wide v interval, so it is not a clean constant-v test. No coherent drift seen: block errors add like a random walk.
- Error budget (budget.rs, N=1e16..1e18, v0~N^0.40, 512 blocks, g=256/1024/4096, delta=0.01/0.05/0.2): total smoothing-layer error = 0.04/0.09/0.18 sqrt(columns) for delta=0.01/0.05/0.2, independent of g (= 0.4 sqrt(delta) sqrt(columns)). Independent per-block estimation noise e adds in quadrature; equal budget at e = 0.4 sqrt(delta) sqrt(g) counts per block (e.g. g=1024, delta=0.05: 2.9 against natural block rms ~13, i.e. ~22% of it, R^2 ~ 0.95). Consequence: an N^theta-type target (error N^(9/28)) is far looser than pinning Delta to +-0.5; total error ~ c sqrt(columns) ~ N^(1/4) leaves N^(1/14) slack. The earlier 'R^2 1-5e-10' requirement applies only to exact Delta, not to a bound-type exponent.
- Bad-block census (bad.rs, 40000 random (N in 1e16..1e18, v0) per cell): for v0 <= N^0.40, |S|/sqrt(g) is Rayleigh-distributed for g=1024..16384 (P(>3) ~1e-4, max 3.4-4.6): no heavy tail. At v0 ~ N^0.45 a heavy tail appears: 0.3-1.2% of blocks exceed 8 sqrt(g)-units (max 31, 21, 10 at g=1024, 4096, 16384); at g=16384, 4.5% exceed 2. The quadratic-phase flag (frac distance q of N/vc^2 to an integer < p2 g) has recall 0.87-1.00 and precision 0.89-0.98 for |S|>3 sqrt(g) at N^0.45 (flags 0.6-4.5% of blocks), so the coherent blocks are predicted by the Poisson/stationary-point geometry alone; the flag is uninformative below N^0.40 (p2 g >~ 0.5 flags everything but the amplitude 1/sqrt(2 p2) < sqrt(g) there).
- Mixed model (flag + exact on coherent blocks, random-sign elsewhere): a block is coherent (|S|>3 sqrt g) when g < v^3/(18 N); against the validity length g=(0.1 v^4/N)^(1/3) this first holds at v > N^(2/5), matching the measured onset (N^0.40-0.45). Scanning blocks from A=N^0.40 to sqrt N costs ~ N^(1/3-0.4/3)=N^(1/5) block flags (measured 0.224 at N=1e32, drifting to 0.2; A=N^0.45 gives 0.204); flagged blocks number 2.6e6 at N=1e32 for A=N^0.40 and 1.2e4 for A=N^0.45. Caveat: this is a typical-case cost. It assumes no coherent blocks below A and the skipped region contributes only random-sign error sqrt(A) <= N^(1/4)-scale; neither is certified, and that unproved step is exactly what a worst-case 9/28 bound must supply. The 1/3 floor reappears if those small-v near-stationary terms must be evaluated individually.
- Adversarial search (adv.rs, g=1024, N~1e17-1e18, 1200 restarts x 1500 hill-climbing steps over (N, v0)): max |S|/sqrt(g) = 4.30 (v0~N^0.30), 4.90 (N^0.36), 2.27 (N^0.40) versus Rayleigh max 3.8 for the same number of samples; at N^0.45 the climb reaches 31.2 (fully coherent, sqrt(g)=32). So below N^0.40 this search finds no coherent block, only a 1.1-1.3x excess over random maxima. The landscape in N is rugged and the climb is a weak adversary; a structured search (choose N so frac(N/vc^2) sits at 0 for a chosen v0) would test the flagged-block mechanism directly, but below N^0.40 the stationary amplitude 1/sqrt(2 p2) < sqrt(g) bounds |S|/sqrt(g) for that term.
- Small-v dyadic sums (smallv.rs, S(V)=sum_{V<=v<2V} e(N/v), N~1e17-1e19, 3000 trials each): rms|S|/sqrt(V) = 1.00 at V=N^0.18,0.22,0.26,0.30,0.33, max 2.6-3.2 (Rayleigh max 2.83): pure random-sign behaviour, no heavy tail. The one-step van der Corput A-process bound (N^(1/2)V^(-1/2)+V^(3/2)N^(-1/2)) is looser than the truth by a factor 6e5, 1e5, 2e4, 4e3, 1.2e3 (relative to sqrt(V)) at those V. The truth over the whole small-v range is ~N^(1/4); every cost/bound above that comes from proof loss, not from structure in the data. A model cannot compress these sums (no structure to learn): the lever is certified bounds, not prediction.
