module

public import DirichletDivisor.FrequencyLocalized.QuadErrAff

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the accuracy-free floor coefficient

The floor coefficient `lvFloorA` of a level telescopes over its `20 N` windows, so it is at most
`K^(j+1) ‖γ‖ (xb − xa)`, independently of `N`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem pClamp_mem (u β xa xb : ℝ) (n0 : ℤ) (k : ℕ) (hx : xa ≤ xb) :
    xa ≤ pClamp u β xa xb n0 k ∧ pClamp u β xa xb n0 k ≤ xb := by
  unfold pClamp
  exact ⟨le_max_left _ _, max_le hx (min_le_left _ _)⟩

theorem lvFloorA_le (τ : ℝ) (γ : ℂ) (u β K xa xb : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ) (hβ : 0 < β) (hK : 0 ≤ K)
    (hx : xa ≤ xb) :
    lvFloorA τ γ u β K xa xb j n0 N ≤ K ^ j * K * ((xb - xa) * ‖γ‖) := by
  unfold lvFloorA kwinFloorA
  have hc : 0 ≤ K ^ j * K := by positivity
  have e : ∀ i ∈ range ((csOf τ).W * N), K ^ j * K * ((rSub (csOf τ) u β xa xb n0 (i + 1) - rSub (csOf τ) u β xa xb n0 i) * ‖γ‖)
      = (K ^ j * K * ‖γ‖) * (rSub (csOf τ) u β xa xb n0 (i + 1) - rSub (csOf τ) u β xa xb n0 i) := by
    intro i _; ring
  rw [Finset.sum_congr rfl e, ← Finset.mul_sum, Finset.sum_range_sub (fun i => rSub (csOf τ) u β xa xb n0 i)]
  have h0 := rSub_zero_eq (csOf τ) u β xa xb n0
  have hN := rSub_last_eq (csOf τ) u β xa xb n0 N
  rw [h0, hN]
  have a := pClamp_mem u β xa xb n0 0 hx
  have b := pClamp_mem u β xa xb n0 N hx
  have hg : 0 ≤ K ^ j * K * ‖γ‖ := by positivity
  calc K ^ j * K * ‖γ‖ * (pClamp u β xa xb n0 N - pClamp u β xa xb n0 0)
      ≤ K ^ j * K * ‖γ‖ * (xb - xa) := mul_le_mul_of_nonneg_left (by linarith [a.1, b.2]) hg
    _ = _ := by ring

theorem ktFloorA_le (τ : ℝ) (t : KTd) (K xa xb : ℝ) (j : ℕ) (hK : 0 ≤ K) (hx : xa ≤ xb) :
    ktFloorA τ t K xa xb j ≤ K ^ j * K * ((xb - xa) * ‖t.γ‖) := by
  unfold ktFloorA
  split_ifs with h1 h2
  · exact lvFloorA_le _ _ _ _ _ _ _ _ _ _ h1 hK hx
  · exact lvFloorA_le _ _ _ _ _ _ _ _ _ _ (by linarith) hK hx
  · exact le_rfl

/-- The floor coefficient of the whole remainder is at most `L` levels times the term sizes. -/
theorem schedFloorA_le (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (Γ : ℝ)
    (hK : 0 ≤ K) (hx : xa ≤ xb)
    (hΓ : ∀ l < L, ‖(lvTerm1 s0 n0 l).γ‖ ≤ Γ ∧ ‖(lvTerm2 s0 l).γ‖ ≤ Γ) :
    schedFloorA s0 n0 L K xa xb j ≤ L * (2 * (K ^ j * K * ((xb - xa) * Γ))) := by
  unfold schedFloorA
  have hc : 0 ≤ K ^ j * K * (xb - xa) := by
    have : 0 ≤ xb - xa := by linarith
    positivity
  calc _ ≤ ∑ _l ∈ Finset.range L, 2 * (K ^ j * K * ((xb - xa) * Γ)) := by
        apply Finset.sum_le_sum; intro l hl
        have h := hΓ l (Finset.mem_range.1 hl)
        have a := ktFloorA_le |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l) K xa xb j hK hx
        have b := ktFloorA_le |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l) K xa xb j hK hx
        have a2 : K ^ j * K * ((xb - xa) * ‖(lvTerm1 s0 n0 l).γ‖) ≤ K ^ j * K * ((xb - xa) * Γ) := by
          have : K ^ j * K * ((xb - xa) * ‖(lvTerm1 s0 n0 l).γ‖) = K ^ j * K * (xb - xa) * ‖(lvTerm1 s0 n0 l).γ‖ := by ring
          have h2 : K ^ j * K * ((xb - xa) * Γ) = K ^ j * K * (xb - xa) * Γ := by ring
          rw [this, h2]; exact mul_le_mul_of_nonneg_left h.1 hc
        have b2 : K ^ j * K * ((xb - xa) * ‖(lvTerm2 s0 l).γ‖) ≤ K ^ j * K * ((xb - xa) * Γ) := by
          have : K ^ j * K * ((xb - xa) * ‖(lvTerm2 s0 l).γ‖) = K ^ j * K * (xb - xa) * ‖(lvTerm2 s0 l).γ‖ := by ring
          have h2 : K ^ j * K * ((xb - xa) * Γ) = K ^ j * K * (xb - xa) * Γ := by ring
          rw [this, h2]; exact mul_le_mul_of_nonneg_left h.2 hc
        linarith
    _ = _ := by simp

theorem btPos_gamma_norm (z α τ m n : ℝ) : ‖(btPos z α τ m n).γ‖ = 1 / 2 := by
  unfold btPos; simp

theorem btNeg_gamma_norm (z α τ m n : ℝ) : ‖(btNeg z α τ m n).γ‖ = 1 / 2 := by
  unfold btNeg; simp

theorem lvKT1_gamma_norm (d : RecipLevel) (s : RecipState) (m n : ℕ) :
    ‖(lvKT1 d s m n).γ‖ = 1 / 2 := by
  unfold lvKT1; split_ifs
  · exact btPos_gamma_norm _ _ _ _ _
  · exact btNeg_gamma_norm _ _ _ _ _

/-- Term coefficients are `½ ∏ λ`, bounded by the prefix-product bound `Λ`. -/
theorem lvTerm_gamma_le (s0 : RecipState) (n0 l : ℕ) (Λ : ℝ) (hΛ : |(pfxQ s0 l).1| ≤ Λ) :
    ‖(lvTerm1 s0 n0 l).γ‖ ≤ Λ / 2 ∧ ‖(lvTerm2 s0 l).γ‖ ≤ Λ / 2 := by
  have e1 : ‖(lvTerm1 s0 n0 l).γ‖ = |(pfxQ s0 l).1| * (1 / 2) := by
    unfold lvTerm1 KTd.mulPhase
    simp only [norm_mul, lvKT1_gamma_norm, Complex.norm_real, Real.norm_eq_abs]
  have e2 : ‖(lvTerm2 s0 l).γ‖ = |(pfxQ s0 l).1| * (1 / 2) := by
    unfold lvTerm2 KTd.mulPhase
    simp only [norm_mul, Complex.norm_real, Real.norm_eq_abs]
    have : ‖(lvKT2 (schedLevel (schedStates s0 l)) (schedStates s0 l)).γ‖ = 1 / 2 := by
      unfold lvKT2 KTd.scale
      simp only [norm_mul, lvKT1_gamma_norm, norm_neg, norm_one]; ring
    rw [this]
  rw [e1, e2]
  constructor <;> linarith

/-- **Floor coefficient bound** from a bound `Λ` on the prefix products `|∏ λ|`. -/
theorem schedFloorA_le_prefix (s0 : RecipState) (n0 L : ℕ) (K xa xb : ℝ) (j : ℕ) (Λ : ℝ)
    (hK : 0 ≤ K) (hx : xa ≤ xb) (hΛ : ∀ l < L, |(pfxQ s0 l).1| ≤ Λ) :
    schedFloorA s0 n0 L K xa xb j ≤ L * (2 * (K ^ j * K * ((xb - xa) * (Λ / 2)))) :=
  schedFloorA_le s0 n0 L K xa xb j (Λ / 2) hK hx (fun l hl => lvTerm_gamma_le s0 n0 l Λ (hΛ l hl))

end ThreeTen
end DirichletDivisor
