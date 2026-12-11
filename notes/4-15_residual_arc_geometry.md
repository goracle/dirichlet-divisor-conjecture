# The geometry of the \(N^{2/5}\) residual, and why re-charting cannot reduce it

Measurement note, no new algorithm. Scripts:
[`correction_region_scripts/geo.c`](correction_region_scripts/geo.c) (per-cell arc geometry),
[`glob.c`](correction_region_scripts/glob.c) (global hull), [`one.c`](correction_region_scripts/one.c)
(single-cell dump).

## 1. What it is

A two-point-thick ribbon of lattice points running along a curved arc inside each cut cell.

| \(N\) | \(P\) | cells | band pts | occupied cols | pts/col | mean sagitta | arcs straight (\(<1\)) | hull pieces |
|---|---|---|---|---|---|---|---|---|
| \(10^{10}\) | 100  | 180   | 39 242     | 18 045    | 2.17 | 50.2   | **0** | 3 577   |
| \(10^{12}\) | 252  | 524   | 317 293    | 143 948   | 2.20 | 150.6  | **0** | 19 699  |
| \(10^{14}\) | 631  | 1 488 | 2 427 403  | 1 094 865 | 2.22 | 442.4  | **0** | 105 129 |
| \(10^{16}\) | 1 585| 4 175 | 17 863 686 | 8 068 842 | 2.21 | 1 244.5| **0** | 554 456 |

"Hull pieces" = vertices of the lattice convex hull of each cell's upper band edge, summed over
cells: the minimum number of straight pieces any Euclidean/floor-sum evaluator needs.

Two facts worth keeping.

- **The ribbon is 2.2 points thick at every scale.** So per occupied column there are two or three
  admissible \(s\), and the residual is essentially the lattice points between two nearby conic
  arcs. The thickness is stable across six decades.
- **Not one arc of 6 367 is straight.** Sagitta (max deviation of the arc from its own chord)
  grows like \(N^{0.24}\), from a *minimum* of 172 lattice units at \(10^{16}\). The hope that
  some cells degenerate to linear floor sums — which the Euclidean algorithm would do in
  \(O(\log)\) — is dead.

Per-cell hull pieces are 19.9 / 37.6 / 70.7 / 132.8 against \(P^{2/3}=\) 21.5 / 39.9 / 73.6 /
135.9: a 2–7 % match. The per-cell budget is \(P^{1/3}=\) 4.6 / 6.3 / 8.6 / 11.7, so the deficit
is \(P^{1/3}=N^{1/15}\) — the same \(N^{1/15}\) as the global ledger, now measured per cell.

## 2. Hull complexity is a unimodular invariant, and the cells are already aligned to it

Compare the sum of per-cell hull pieces against the hull pieces of the **whole** forest arc
\(\{(x,\lfloor n_1/x\rfloor)\}\), \(x\in[\sqrt{n_1/P},\sqrt{n_1/2}]\), computed in one pass:

| \(N\) | global hull | \(\sum\) per-cell | ratio | global\(/N^{1/3}\) |
|---|---|---|---|---|
| \(10^{10}\) | 2 897   | 3 577   | 1.235 | 1.345 |
| \(10^{12}\) | 16 795  | 19 699  | 1.173 | 1.680 |
| \(10^{14}\) | 92 565  | 105 129 | 1.136 | 1.994 |
| \(10^{16}\) | 498 583 | 554 456 | **1.112** | 2.314 |

> **The cell decomposition is essentially lossless.** It costs 11 % more than the undivided
> curve, and the overhead is falling. Lattice-hull vertex count is invariant under unimodular
> maps, and each cell's chart is unimodular, so the per-cell counts can only sum to the arc's
> own complexity plus a per-cell endpoint overhead. The cells are already hull-aligned.

This is the structural reason every reorganisation in this sequence failed — three-direction
slicing, CRT aggregation, fixed-\(p\) batching, the \(K\)-free scan, the tangent-cap intervals.
All of them change the chart, the partition or the index. None can change a unimodular
invariant of the curve. The \(N^{1/3}\) is not an artifact of the architecture; it is the hull
complexity of a hyperbola arc of length \(\sqrt N\), and it is tight.

## 3. Where the cost sits

Cell widths at \(10^{16}\) are heavy-tailed: deciles 395, 560, 726, 908, 1 113, 1 380, 1 694,
2 088, 2 618, 4 067, with one cell of width 632 936. But

> the widest 5 % of cells hold **43.3 %** of the columns and only **13.5 %** of the points and
> **13.1 %** of the hull cost.

So the cost sits in the many typical cells of width \(\approx P\), not in the few giants, and
splitting the family by width buys nothing. The within-family fit is hull \(\sim w^{0.54}\),
flatter than the generic \(w^{2/3}\) because wide cells sit where the band is flatter; the
aggregate still tracks \(N^{1/3+o(1)}\) (measured per-decade-pair exponents 0.371, 0.364, 0.361,
drifting down toward \(1/3\) with the log).

## 4. The same barrier as the frequency side

The hull/curvature piece count measured here is the **same quantity** as the curvature-limited
Taylor block count of [`3-10_balanced_1d.md`](3-10_balanced_1d.md), whose §D already records
that "block size set by curvature … is exactly where the \(1/3\to9/28\) exponents come from".
Position space and frequency space bottom out on one invariant, so the ledger composes:

| route | exponent | status |
|---|---|---|
| enumerate the band | \(2/5\) | worse than not truncating |
| hull / curvature pieces | \(1/3\) | **achieved**, and measured tight (§2) |
| Li table | \(9/28\approx0.3214\) | saturates (§G of that note) |
| degree-6 "ideal" blocks | \(3/10\) | needs a polylog multipoint evaluator for degree \(\ge4\) polynomial exponential sums — not available |
| budget | \(4/15\approx0.2667\) | one further \(N^{1/30}\) beyond that |

\(N^{1/3}\to N^{3/10}\) and \(N^{3/10}\to N^{4/15}\) are each exactly \(N^{1/30}\). The
\(N^{1/15}\) gap is two equal steps, and only the first has a named missing primitive.

## 5. Status

- **Measured, four scales:** everything in the tables.
- **Proved:** unimodular invariance of lattice-hull vertex count (standard); hence §2's upper
  bound on what any re-charting can save.
- **Not proved:** that the hull vertex count is a lower bound on the work of *any* evaluator. It
  bounds Euclidean/floor-sum/polygonal methods, which is every method tried here. It is not a
  lower bound against exponential-sum methods — §4 is exactly where those live.
- **Unchanged ledger:** low side \(N^{4/15+o(1)}\) conditional; initial strip and high side
  unresolved; full \(N^{4/15}\) not established.
