import DirichletDivisor.FrequencyLocalized.SchedOpsPolylog

/-!
# Polylog schedule op count (explicit polynomial in `w = lgu δ + lgu σ`)
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Per-window-polynomial node count bound as a polynomial in `w = lgu δ + lgu σ`. -/
noncomputable def nrPoly (w : ℝ) : ℝ :=
  2356 * (50100 + 17 * w) ^ 2 * (130 * (w + 800) ^ 2) + 2356 * (50100 + 17 * w) ^ 2

theorem nr_le_nrPoly (σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ) (nr : ℕ)
    (hR : nr ≤ max (oracleNodeTerms (σ / 2) δ) (edgeNodeTerms σ δ * edgeQuadStar σ δ)) :
    (nr : ℝ) ≤ nrPoly (lgu δ + lgu σ) := by
  have hD := lgu_nonneg δ
  have hS := lgu_nonneg σ
  have h1 := oracleNodeTerms_poly (σ / 2) δ hδ (by linarith)
  have h2 := edgeNodeTerms_poly σ δ hσ hσ1 hδ
  have h3 := edgeQuadStar_le σ δ hσ hσ1 hδ
  rw [show 2 * (σ / 2) = σ by ring] at h1
  have hw : 0 ≤ lgu δ + lgu σ := by linarith
  have o : (oracleNodeTerms (σ / 2) δ : ℝ) ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 := by
    refine h1.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) ?_ 2) (by norm_num))
    linarith
  have e : ((edgeNodeTerms σ δ * edgeQuadStar σ δ : ℕ) : ℝ) ≤
      2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 * (130 * (lgu δ + lgu σ + 800) ^ 2) := by
    push_cast
    exact mul_le_mul h2 h3 (by positivity) (by positivity)
  have hnr : (nr : ℝ) ≤ max (oracleNodeTerms (σ / 2) δ : ℝ) ((edgeNodeTerms σ δ * edgeQuadStar σ δ : ℕ) : ℝ) := by
    rcases max_cases (oracleNodeTerms (σ / 2) δ) (edgeNodeTerms σ δ * edgeQuadStar σ δ) with ⟨h, _⟩ | ⟨h, _⟩
    · exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_left _ _)
    · exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_right _ _)
  refine hnr.trans (max_le ?_ ?_)
  · unfold nrPoly; have : 0 ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 * (130 * (lgu δ + lgu σ + 800) ^ 2) := by positivity
    linarith
  · unfold nrPoly; have : 0 ≤ 2356 * (50100 + 17 * (lgu δ + lgu σ)) ^ 2 := by positivity
    linarith

/-- **Polylog schedule ops** at `σ = 1/n0`, any `δ` with `0<δ≤1`: the count is
`2L(P(Db(20(nrPoly w+1)+44)+10)+10)+10` with `Db = 200000(w+1)`, `w = lgu δ + lgu σ`. -/
theorem schedOps_polylog (L W N Nd nr : ℕ) (P σ δ : ℝ) (hσ : 0 < σ) (hσ1 : σ ≤ 1) (hδ : 0 < δ)
    (hP : ((W * N : ℕ) : ℝ) ≤ P)
    (hD : Nd ≤ mordellNmax σ δ)
    (hR : nr ≤ max (oracleNodeTerms (σ / 2) δ) (edgeNodeTerms σ δ * edgeQuadStar σ δ)) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (P * (200000 * (lgu δ + lgu σ + 1) * (20 * (nrPoly (lgu δ + lgu σ) + 1) + 44) + 10) + 10) + 10 := by
  have hDb : (Nd : ℝ) ≤ 200000 * (lgu δ + lgu σ + 1) :=
    (Nat.cast_le.2 hD).trans (mordellNmax_le_w σ δ hσ hσ1 hδ)
  exact schedOps_win_le L W N Nd nr P _ _ hP hDb (nr_le_nrPoly σ δ hσ hσ1 hδ nr hR)

end ThreeTen
end DirichletDivisor
