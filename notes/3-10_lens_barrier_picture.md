# The lens barrier: an intuitive picture and the exact cost accounting

Current-state note (supports the OPEN-BARRIER item in `3-10_roadmap.md`). Status: the architecture-level
claim in section 3 is derived from the notes' own cost model and is a computation, not a theorem; section 1 is a
clean calculation checked against the measured node counts.

## 1. Scale invariance: every e-fold of the lens costs the same N^{1/3}

The lens boundary is the hyperbola arc ab = N, Y < a < N/Y. The map (a,b) -> (λa, b/λ) preserves the arc and the
lattice structure up to the Farey rescaling, so slope bands s = N/a^2 in [S, 2S] are all "the same problem".
Quantitatively, the number of vertices of the lattice hull under an arc of curvature κ is ≍ ∫ κ^{1/3} ds
(Balog–Bárány). For y = N/a:

    κ = (2N/a^3)/(1+N^2/a^4)^{3/2},   ds = sqrt(1+N^2/a^4) da   =>   κ^{1/3} ds = (2N)^{1/3} da/a.

So the arc carries ≍ (2N)^{1/3} · ln(N/Y^2) = (2N)^{1/3} ln Q hull vertices (Q = N/Y^2 = N^{4/15}): N^{1/3} per
e-fold of the column scale, **independent of where on the arc**, and the total grows only logarithmically in the
width of the lens. This is the Sladkey N^{1/3} barrier, one copy per e-fold.

Check against `old_notes/3-10_lens_partition.md` §9 (full uncut lens recursion, Y = N^{11/30}):

| N | nodes / N^{1/3} | ln Q = (4/15) ln N | ratio |
|---|---|---|---|
| 1e9 | 0.96 | 5.53 | 0.174 |
| 1e11 | 1.20 | 6.76 | 0.178 |
| 1e13 | 1.44 | 7.98 | 0.180 |
| 1e14 | 1.57 | 8.60 | 0.183 |
| 1e15 | 1.70 | 9.21 | 0.185 |
| 1e16 | 1.83 | 9.82 | 0.186 |

The ratio is flat to 7 percent over 7 decades, so the growth that the old note read as "N^{1/3} polylog" is the
predicted ln Q, with constant ≈ 0.18. It also explains why a larger Y does not help: the cost N^{1/3} ln Q only
vanishes at the diagonal, where ln Q -> 0, i.e. it is ≤ N^{3/10} only for sqrt N − Y ≲ N^{7/15}.

## 2. What the pruned forest and the Fourier side each buy

- The pruned forest (m ≤ P = N/Y^2) charges N^{1/6} sqrt P = N^{2/3−y} (the 2/3−y row of `3-10_cubic_balance.md`).
  It sees the part of each e-fold with Farey product ≤ P. Its complement, the cells with m > P, is the same N^{1/3}
  per e-fold, concentrated near the diagonal (slope ≈ 1, deep Farey nodes, product up to ≈ N^{1/3}).
- The Fourier side (low, mid, high band) acts on columns a ≤ Y. By the Poisson picture of
  `3-10_band_identity_plan.md` §0, the band h ≈ T sees the bump of the column sum at width a/T in the position N−ab,
  so it is cheap exactly when a is small. Its reach is set by the balance y ≤ θ + η with 1 + 3η ≤ 4θ, i.e.
  y ≤ (7θ − 1)/3 (θ = 3/10 gives y = 11/30; this is the same arithmetic as `cubic_balance_exponents`).

## 3. The architecture-level obstruction (computation from the notes' own cost model)

The 3/10 table prices the lens at the pruned charge 2/3 − y. Replace that by the true unpruned lens cost
(2N)^{1/3} ln Q ≍ N^{1/3} for every y < 1/2. Then exponent(y) = max(θ_FL(y), 1/3), with θ_FL(y) = (3y+1)/7 from
the cubic constraint above. At y = 1/2 (no lens at all) θ_FL = 5/14 = 0.357 > 1/3. So within {Sladkey tree for the
lens, Hiary-cubic frequency localization for columns ≤ Y} the best exponent is 1/3: the Fourier side buys nothing on
the lens, and pushing it to the diagonal costs 5/14. The 3/10 value is the sum of two true statements (FL reaches
y = 11/30 at cost 3/10; the m ≤ P part of the lens costs 3/10) and one missing one (who pays for the m > P part).

This does not prove that 3/10 is impossible. No lower bound is known or plausible here. It says: the diagonal
scale (a ≈ b ≈ sqrt N, balanced dual pairs, hm up to N^{5/14}) is where every priced method exceeds 3/10:

| method at the diagonal scale | exponent |
|---|---|
| Sladkey tree, unpruned | 1/3 = 0.3333 |
| Hiary cubic FL pushed to y = 1/2 | 5/14 = 0.3571 |
| Li-type degree-4/5 dual tables, widened sector (`3-10_lens_partition.md` §10, conditional on the R2 identity, which `R2_high_cut_to_dual_audit.md` shows false as stated) | 9/28 = 0.3214 |

The last row can be re-derived: with shell X = N^ξ, block K = N^κ, degree d, the balance κ = (ξ(d+1) − 1)/(d^2+d+2)
gives cost ξ − κ; at ξ = 5/14 it is 9/28 for both d = 4 and d = 5 and worse for d = 3 (0.3265) and d = 6 (0.3231).
So raising the degree does not close the 0.0214 gap with this table family.

## 4. Why "frequency localization should handle it" does not carry over (and what could)

Frequency localization is localization in the harmonic h for a fixed column a, with the Poisson window |N−ab| ≲ a/T.
It resolves the columns a ≤ Y because there the window is short and the phase hN/a is smooth over blocks. The lens is
the opposite regime: a, b > Y both large, so the integers ab near N form a window of length a/T ≥ Y/T on every
band, and both factors are free. In the dual, the pair (h, m) with phase 2 sqrt(N hm) depends on the product hm only:
the lens is the sum over n = hm of d_balanced(n) e(2 sqrt(Nn)) for n up to N^{5/14}, which is the Voronoi/divisor
problem itself at its balanced point. A resolution has to do one of:

1. a per-cell evaluator for the cut Farey cells at cost N^{1/15+o(1)} each (`3-10_roadmap.md` OPEN-BARRIER), using the
   offsets (c1, c2), since the form is constant (disc 1);
2. a dual evaluator for the balanced sector with a degree-ν table whose exponent at ξ = 5/14 is ≤ 3/10 (the current
   family bottoms out at 9/28), or a way to cap ξ below N^{5/14} (the cap at N^{1/3} is false);
3. a genuinely different decomposition of the diagonal e-folds (e.g. exploit that the phase depends only on hm, so
   the sum over (h, m) with hm = n is a divisor sum over a short interval of n, and use the existing high-band
   "factor each integer once" machinery on n instead of on m near N);
4. accept a weaker theorem (9/28 conditional, 1/3 unconditional).

Route 3 first look (2026-12-28, back-of-envelope, not a theorem): blocking n-space with a polynomial-phase Taylor needs
A_nu = sqrt(N) n^{1/2-nu} K^nu <= 1; at n = N^{5/14} and nu = 2 this gives K <= N^{1/56}, so there are N^{5/14-1/56}
blocks, far more than N^{3/10}. The n-space phase has slope sqrt(N/n) = N^{9/28}, so blocking in n loses to blocking in
m at fixed h (which is what the Li tables already do, giving 9/28). Route 3 in this form is therefore not promising;
it would need a short-interval divisor-moment evaluator below the n^{1/3} curvature count, which is the same barrier
one level down. Remaining live routes: 1 (per-cell evaluator, N^{1/15} each), 2 (better balanced-sector table), 4.
