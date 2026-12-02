# Stage 0–1 findings: plain Sladkey vs Polymath §2.1

Reproduce: `python3 plain_sladkey.py`, `python3 polymath_blocks.py`, `python3 compare_experiment.py 12 15`.
All numbers below are from those runs. t = n^(1/3). Q(x) = x / ⌊n^(1/3)⌋ at a column x.
Polymath constant: the paper's "A > 100 x^(1/3)" is replaced by 2 in `compare_experiment.py`
(with 100, no block exists below x ≈ 10¹²). The correctness tests use 2, 4, 8, 100.

## 1. Correctness
- `plain_sladkey.py`: 0 mismatches vs Σ⌊n/k⌋ on all n < 3000, 300 random n ∈ [10⁴, 10⁹), 40 random n ∈ [10⁹, 10¹²).
- `polymath_blocks.py`: 0 mismatches on 36 random x up to 10¹² plus 10¹³+7, for each constant in {2, 4, 8, 100}.
  The closed form for Σ_{r<q}⌊x/n0 − a l − a r/q⌋ was asserted equal to the direct sum on every sub-block.
  Max exceptional r per sub-block (model floor ≠ true floor): 2.

## 2. Sladkey cost (plain)
| n | nodes | nodes/(t ln n) |
|---|---|---|
| 1e9 | 1338 | 0.065 |
| 1e12 | 17919 | 0.065 |
| 1e15 | 223094 | 0.065 |
| 1e18 | 2672096 | 0.064 |

Same control flow as `weighted_sladkey.py`: SR node counts differ by exactly 1 at n = 1e9+7, 1e11+3, 1e12+12345, 1e13+99
(one extra top-level region in plain: exit on `x4 < x_min` vs `x4 <= x_min`); fallback counts identical.

## 3. Per dyadic column range (n = 1e15, t = 1e5)
| range start A | Polymath blocks | blocks/t | Polymath sub-blocks / t | Sladkey nodes / t |
|---|---|---|---|---|
| 2.0e5 | 100000 | 1.000 | 1.67 | 0.220 |
| 4.0e5 | 107234 | 1.072 | 2.48 | 0.220 |
| 8.0e5 | 116493 | 1.165 | 3.33 | 0.262 |
| 1.6e6 | 118395 | 1.184 | 4.23 | 0.268 |
| 3.2e6 | 123300 | 1.233 | 5.07 | 0.267 |
| 6.4e6 | 123333 | 1.233 | 5.86 | 0.267 |
| 1.28e7 | 124203 | 1.242 | 6.74 | 0.267 |

(The last, partial range is omitted.) Both block count and node count are flat per range ⇒ Θ(t) per range, Θ(t log n) total.
Totals / (t ln n): Polymath blocks 0.2298 (1e12), 0.2438 (1e15); Sladkey nodes 0.0649, 0.0646.

## 4. Dictionary: denominators vs Q(x)
10 / 50 / 90 percentiles, n = 1e12 | n = 1e15:
| quantity | 1e12 | 1e15 |
|---|---|---|
| Sladkey fallback leaf (b1+b2)/Q | 0.573 0.613 0.649 | 0.560 0.608 0.653 |
| Sladkey all non-empty leaves (b1+b2)/Q | 0.592 0.731 0.950 | 0.591 0.727 0.952 |
| Polymath q/Q | 0.105 0.359 0.674 | 0.094 0.350 0.662 |
| Sladkey leaf x-width / Q | 1.579 3.598 7.237 | 1.571 3.642 7.359 |
| Polymath block width / Q | 0.413 0.597 0.849 | 0.398 0.579 0.838 |

Reading: fallback denominators sit tightly at ≈ 0.6·Q(x), consistent with the derivation
D = a3·b3 ≳ n^(1/3) ⇔ b3 ≳ x·n^(-1/3). Polymath's q is spread over (0, Q]. Sladkey leaves are about 6× wider than
Polymath blocks, matching the ≈ 0.22 node/block ratio per range.

## 5. Cost-model finding (changes T2)
- Euclid steps per block: 4.15 (1e12), 4.65 (1e15).
- Mean k = ⌊Q/q⌋ per block: 3.19 (1e12), 3.72 (1e15). Sub-blocks per range grow by ≈ 0.85·t per range (table above).
- So: unit cost per **block** ⇒ Θ(t log n) (matches Sladkey in order). Literal per-**sub-block** cost ⇒ one more log on these data
  (7 ranges only; treat as consistent with, not proof of, Θ(t log² n)).
- Mechanism: a single approximant a/q can have q ≪ Q (large partial quotient), forcing k = Q/q sub-blocks. Sladkey brackets with both
  Farey neighbors, so an unbalanced pair costs no extra.

## 6. Not yet checked
- That Sladkey leaf columns form a partition equivalent (up to boundary effects) to a coarsening of Polymath blocks.
- Behavior beyond n = 1e18 for Sladkey and beyond 1e15 for Polymath structure.
- Whether the sub-block growth is exactly logarithmic in Q (needs larger x or the heavy-tail argument).
