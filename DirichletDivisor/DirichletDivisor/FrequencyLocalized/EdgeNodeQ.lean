import DirichletDivisor.FrequencyLocalized.EdgeQuadPolylog
import DirichletDivisor.FrequencyLocalized.CostAnti

/-!
# Schedule cost with the edge singular-part quadrature factor

Each edge Chebyshev sample evaluates the singular part by a composite quadrature of
`(edgeCPn + 1) · edgeCnq ≤ edgeQuadStar` integrand evaluations, so the per-node term count of the
edge oracle is `edgeNodeTerms · edgeQuadStar`.  This file restates `schedOps_closed_lo` and
`schedOps_closed_rem` with that factor, all bounds polylog.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The quadrature-factor bound `130 (lgu δ + lgu σ + 800)²`. -/
noncomputable def edgeQb (σ δ : ℝ) : ℝ := 130 * (lgu δ + lgu σ + 800) ^ 2

theorem edgeQb_anti (σ δ δ' : ℝ) (hδ : 0 < δ) (h : δ ≤ δ') : edgeQb σ δ' ≤ edgeQb σ δ := by
  unfold edgeQb
  have hl : lgu δ' ≤ lgu δ := by
    unfold lgu
    apply max_le_max le_rfl
    apply Real.logb_le_logb_of_le (by norm_num) (by have := lt_of_lt_of_le hδ h; positivity)
    exact one_div_le_one_div_of_le hδ h
  have h0 := lgu_nonneg δ'
  have h1 := lgu_nonneg σ
  have : lgu δ' + lgu σ + 800 ≤ lgu δ + lgu σ + 800 := by linarith
  have := pow_le_pow_left₀ (by linarith) this 2
  linarith

theorem edgeQb_nonneg (σ δ : ℝ) : 0 ≤ edgeQb σ δ := by unfold edgeQb; positivity

/-- **Schedule cost at a lower bound `δlo ≤ δ`, edge quadrature factor included.** -/
theorem schedOps_closed_loQ (L W N Nd nr : ℕ) (τ β xa xb δ δlo : ℝ)
    (hP : ((W * N : ℕ) : ℝ) ≤ winCount τ β xa xb) (hτ : 0 < τ) (hδlo : 0 < δlo) (hlo : δlo ≤ δ)
    (hD : Nd ≤ mordellNmax (2 * τ) δ)
    (hR : nr ≤ max (oracleNodeTerms τ δ) (edgeNodeTerms (2 * τ) δ * edgeQuadStar (2 * τ) δ))
    (h2 : 2 * τ ≤ 1 / 2) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (winCount τ β xa xb * (mordellDegBoundE (2 * τ) δlo *
        (20 * (max (oracleNodeBound τ δlo) (edgeNodeBoundE (2 * τ) δlo * edgeQb (2 * τ) δlo) + 1) + 44) + 10) + 10) + 10 := by
  have hδ : 0 < δ := lt_of_lt_of_le hδlo hlo
  have hσ : 0 < 2 * τ := by linarith
  have h1 := oracleNodeTerms_le τ δ hδ
  have h2' := edgeNodeTerms_le (2 * τ) δ hδ hσ
  have hq := edgeQuadStar_le (2 * τ) δ hσ (by linarith) hδ
  have hEnb : (edgeNodeTerms (2 * τ) δ : ℝ) ≤ edgeNodeBound (2 * τ) δ := by
    unfold edgeNodeBound; convert h2' using 3
  have hR' : (nr : ℝ) ≤ max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ) := by
    have : (nr : ℝ) ≤ max (oracleNodeTerms τ δ : ℝ) ((edgeNodeTerms (2 * τ) δ * edgeQuadStar (2 * τ) δ : ℕ) : ℝ) := by
      rcases max_cases (oracleNodeTerms τ δ) (edgeNodeTerms (2 * τ) δ * edgeQuadStar (2 * τ) δ) with ⟨h, _⟩ | ⟨h, _⟩ <;>
        [exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_left _ _); exact (Nat.cast_le.2 (h ▸ hR)).trans (le_max_right _ _)]
    refine this.trans (max_le_max h1 ?_)
    push_cast
    unfold edgeQb
    exact mul_le_mul hEnb hq (by positivity) (le_trans (Nat.cast_nonneg _) hEnb)
  have hDb : (Nd : ℝ) ≤ mordellDegBound (2 * τ) δ :=
    (Nat.cast_le.2 hD).trans (mordellNmax_le (2 * τ) δ hσ hδ)
  have h := schedOps_win_le L W N Nd nr (winCount τ β xa xb) (mordellDegBound (2 * τ) δ)
    (max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ)) hP hDb hR'
  refine h.trans ?_
  have d1 : mordellDegBound (2 * τ) δ ≤ mordellDegBoundE (2 * τ) δlo :=
    (mordellDegBound_le_E _ δ hσ hδ).trans (mordellDegBoundE_anti _ δlo δ hσ hδlo hlo)
  have d2 : edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ ≤ edgeNodeBoundE (2 * τ) δlo * edgeQb (2 * τ) δlo :=
    mul_le_mul ((edgeNodeBound_le _ δ hδ hσ).trans (edgeNodeBoundE_anti _ δlo δ hσ hδlo hlo))
      (edgeQb_anti _ δlo δ hδlo hlo) (edgeQb_nonneg _ _)
      (by have : 0 ≤ edgeNodeBound (2 * τ) δ := by unfold edgeNodeBound; positivity
          exact this.trans ((edgeNodeBound_le _ δ hδ hσ).trans (edgeNodeBoundE_anti _ δlo δ hσ hδlo hlo)))
  have d3 := oracleNodeBound_anti τ δlo δ hδlo hlo
  have hm : max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ) ≤
      max (oracleNodeBound τ δlo) (edgeNodeBoundE (2 * τ) δlo * edgeQb (2 * τ) δlo) := max_le_max d3 d2
  have hw : 0 ≤ winCount τ β xa xb := by
    have := Nat.cast_nonneg (α := ℝ) (W * N)
    linarith
  have hm0 : 0 ≤ max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ) + 1 := by
    have : 0 ≤ oracleNodeBound τ δ := by unfold oracleNodeBound; positivity
    have := le_max_left (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ)
    linarith
  have hdeg0 : 0 ≤ mordellDegBoundE (2 * τ) δlo := by
    have := poleCnBound_pos δlo
    have h3 : 0 ≤ edgeNstarBound (2 * τ) δlo := by unfold edgeNstarBound; positivity
    unfold mordellDegBoundE poleSelBoundE
    positivity
  have s1 : mordellDegBound (2 * τ) δ *
      (20 * (max (oracleNodeBound τ δ) (edgeNodeBound (2 * τ) δ * edgeQb (2 * τ) δ) + 1) + 44) ≤
      mordellDegBoundE (2 * τ) δlo *
        (20 * (max (oracleNodeBound τ δlo) (edgeNodeBoundE (2 * τ) δlo * edgeQb (2 * τ) δlo) + 1) + 44) :=
    mul_le_mul d1 (by linarith) (by linarith) hdeg0
  have s2 := mul_le_mul_of_nonneg_left (add_le_add_right s1 10) hw
  have s3 := add_le_add_right s2 10
  have s4 := mul_le_mul_of_nonneg_left s3 (by positivity : (0 : ℝ) ≤ 2 * L)
  have s5 := add_le_add_right s4 10
  linarith [s5]

/-- **WP5 polylog schedule cost at `δ = remParDelta`, edge quadrature factor included.** -/
theorem schedOps_closed_remQ (s0 : RecipState) (n0 L W N Nd nr : ℕ) (K xa xb β : ℝ) (j : ℕ) (T : ℝ)
    (hT : 0 < T) (hK : 0 ≤ K) (hxab : xa ≤ xb) (hL : 0 < schedLens s0 n0 L) (hn : 2 ≤ n0)
    (hP : ((W * N : ℕ) : ℝ) ≤ winCount (1 / (2 * n0)) β xa xb)
    (hD : Nd ≤ mordellNmax (2 * (1 / (2 * (n0 : ℝ)))) (remParDelta s0 n0 L K xa xb j T))
    (hR : nr ≤ max (oracleNodeTerms (1 / (2 * (n0 : ℝ))) (remParDelta s0 n0 L K xa xb j T))
      (edgeNodeTerms (2 * (1 / (2 * (n0 : ℝ)))) (remParDelta s0 n0 L K xa xb j T) *
        edgeQuadStar (2 * (1 / (2 * (n0 : ℝ)))) (remParDelta s0 n0 L K xa xb j T))) :
    (schedOps L W N Nd nr : ℝ) ≤
      2 * L * (winCount (1 / (2 * n0)) β xa xb *
        (mordellDegBoundE (2 * (1 / (2 * (n0 : ℝ))))
            (T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1))) *
          (20 * (max (oracleNodeBound (1 / (2 * (n0 : ℝ)))
              (T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1))))
            (edgeNodeBoundE (2 * (1 / (2 * (n0 : ℝ))))
              (T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1))) *
             edgeQb (2 * (1 / (2 * (n0 : ℝ))))
              (T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1)))) + 1) + 44) + 10) +
        10) + 10 := by
  have hn' : (2 : ℝ) ≤ n0 := by exact_mod_cast hn
  have hxw : 0 ≤ xb - xa := by linarith
  have hlo := remParDelta_ge_poly' s0 n0 L K xa xb j T hT hK hxab hL
  have hpos : 0 < T / (4 * (L * (2 * (K ^ j * K * ((xb - xa) * (Real.sqrt n0 / 2)))) + 1)) := by
    have := Real.sqrt_nonneg (n0 : ℝ)
    positivity
  exact schedOps_closed_loQ L W N Nd nr (1 / (2 * n0)) β xa xb _ _ hP (by positivity) hpos hlo hD hR
    (by rw [show 2 * (1 / (2 * (n0 : ℝ))) = 1 / n0 by field_simp]; rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith)

end ThreeTen
end DirichletDivisor
