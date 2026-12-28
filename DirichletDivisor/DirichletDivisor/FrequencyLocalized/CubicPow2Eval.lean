module

public import DirichletDivisor.FrequencyLocalized.CubicPhase1StopMain
public import DirichletDivisor.FrequencyLocalized.ThetaEvalFixedPointConcreteStep

@[expose] public section

set_option linter.style.whitespace false

/-!
# Power-of-two block evaluator: parameter choice (WP5 part (c3'))

`large_K`: the `Λ`-largeness condition `32 log(K/ε) + 8 + j ≤ K/4` holds for all
`K ≥ 8(154 + 32 log(1/ε) + j)`, so `Λ` polylog suffices.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem large_K (ε : ℝ) (j : ℕ) (hε0 : 0 < ε) (K : ℝ) (hKpos : 0 < K)
    (hK : 8 * (154 + 32 * Real.log (1 / ε) + j) ≤ K) :
    32 * Real.log (K / ε) + 8 + j ≤ K / 4 := by
  have h256 : Real.log K ≤ K / 256 + 4.55 := by
    have h := Real.log_le_sub_one_of_pos (show 0 < K / 256 by positivity)
    rw [Real.log_div hKpos.ne' (by norm_num)] at h
    have h2 : Real.log 256 ≤ 5.546 := by
      have : (256 : ℝ) = 2 ^ 8 := by norm_num
      rw [this, Real.log_pow]
      have := Real.log_two_lt_d9
      push_cast; linarith
    linarith
  have e1 : Real.log (K / ε) = Real.log K + Real.log (1 / ε) := by
    rw [show K / ε = K * (1 / ε) by ring, Real.log_mul hKpos.ne' (by positivity)]
  rw [e1]
  nlinarith [Nat.cast_nonneg (α := ℝ) j]

theorem pow2_mul_K_le (R i K : ℕ) (hi : i ≤ R) (hK : 2 ^ (R - i) = K + 1) :
    (2 : ℝ) ^ i * (K : ℝ) ≤ (2 : ℝ) ^ R := by
  have h : (2 : ℝ) ^ (R - i) = (K : ℝ) + 1 := by exact_mod_cast hK
  have hR : (2 : ℝ) ^ R = 2 ^ i * 2 ^ (R - i) := by rw [← pow_add]; congr 1; omega
  rw [hR, h]
  have : (0 : ℝ) < 2 ^ i := by positivity
  nlinarith

/-- **Error collapse.**  Each level term of `cubic_pow2_assembly` is at most `N^j` times the
per-piece error, `N = 2^R`, so the total is `≤ (R+1)·N^j·(Bε + 3ξ/2)`. -/
theorem err_collapse (R j m : ℕ) (hm : m ≤ R) (Kc : ℕ → ℕ) (K0 : ℕ) (B ε ξ : ℝ) (hB : 0 ≤ B)
    (hε : 0 ≤ ε) (hξ : 0 ≤ ξ) (hKc : ∀ i ≤ m, 2 ^ (R - i) = Kc i + 1) (hK0 : 2 ^ R = K0 + 1) :
    (K0 : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ) +
        (2 ^ (m * j) * ((Kc m : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) +
          ∑ i ∈ Finset.range m, 2 ^ (i * j) *
            (2 ^ j * ((Kc (i + 1) : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ)) +
              (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2))) ≤
      ((R : ℝ) + 1) * ((2 : ℝ) ^ R) ^ j * (B * ε + 3 / 2 * ξ) := by
  set N : ℝ := (2 : ℝ) ^ R with hN
  have hN0 : 0 ≤ N := by positivity
  have hNj : 0 ≤ N ^ j := by positivity
  have p0 : (K0 : ℝ) ^ j ≤ N ^ j := by
    have : (K0 : ℝ) ≤ N := by
      have h : N = (K0 : ℝ) + 1 := by rw [hN]; exact_mod_cast hK0
      linarith
    exact pow_le_pow_left₀ (by positivity) this j
  have pm : (2 : ℝ) ^ (m * j) * (Kc m : ℝ) ^ j ≤ N ^ j := by
    have := pow_le_pow_left₀ (by positivity) (pow2_mul_K_le R m (Kc m) hm (hKc m le_rfl)) j
    rw [mul_pow, ← pow_mul] at this
    exact this
  have pi : ∀ i < m, 2 ^ (i * j) * (2 ^ j * ((Kc (i + 1) : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ)) +
              (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) ≤ N ^ j * (B * ε + 3 / 2 * ξ) := by
    intro i hi
    have a1 : (2 : ℝ) ^ (i * j) * 2 ^ j * (Kc (i + 1) : ℝ) ^ j ≤ N ^ j := by
      have := pow_le_pow_left₀ (by positivity)
        (pow2_mul_K_le R (i + 1) (Kc (i + 1)) (by omega) (hKc (i + 1) (by omega))) j
      rw [mul_pow, ← pow_mul] at this
      calc (2 : ℝ) ^ (i * j) * 2 ^ j * (Kc (i + 1) : ℝ) ^ j = 2 ^ ((i + 1) * j) * (Kc (i + 1) : ℝ) ^ j := by
            rw [← pow_add]; congr 2; ring
        _ ≤ N ^ j := this
    have a2 : (2 : ℝ) ^ (i * j) * (Kc i : ℝ) ^ j ≤ N ^ j := by
      have := pow_le_pow_left₀ (by positivity)
        (pow2_mul_K_le R i (Kc i) (by omega) (hKc i (by omega))) j
      rw [mul_pow, ← pow_mul] at this
      exact this
    have q1 : 0 ≤ 2 * (B * ε * (1 / 4)) + ξ := by positivity
    have q2 : 0 ≤ B * ε * (1 / 2) + ξ / 2 := by positivity
    calc _ = ((2 : ℝ) ^ (i * j) * 2 ^ j * (Kc (i + 1) : ℝ) ^ j) * (2 * (B * ε * (1 / 4)) + ξ) +
          ((2 : ℝ) ^ (i * j) * (Kc i : ℝ) ^ j) * (B * ε * (1 / 2) + ξ / 2) := by ring
      _ ≤ N ^ j * (2 * (B * ε * (1 / 4)) + ξ) + N ^ j * (B * ε * (1 / 2) + ξ / 2) :=
          add_le_add (mul_le_mul_of_nonneg_right a1 q1) (mul_le_mul_of_nonneg_right a2 q2)
      _ = N ^ j * (B * ε + 3 / 2 * ξ) := by ring
  have hsum : ∑ i ∈ Finset.range m, (2 : ℝ) ^ (i * j) *
      (2 ^ j * ((Kc (i + 1) : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ)) +
        (Kc i : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) ≤ (m : ℝ) * (N ^ j * (B * ε + 3 / 2 * ξ)) := by
    calc _ ≤ ∑ _i ∈ Finset.range m, N ^ j * (B * ε + 3 / 2 * ξ) :=
          Finset.sum_le_sum (fun i hi => pi i (Finset.mem_range.1 hi))
      _ = _ := by simp
  have hmR : (m : ℝ) ≤ R := by exact_mod_cast hm
  have q1 : 0 ≤ 2 * (B * ε * (1 / 4)) + ξ := by positivity
  have q2 : 0 ≤ B * ε * (1 / 2) + ξ / 2 := by positivity
  have s0 : (K0 : ℝ) ^ j * (2 * (B * ε * (1 / 4)) + ξ) ≤ N ^ j * (B * ε / 2 + ξ) := by
    calc _ ≤ N ^ j * (2 * (B * ε * (1 / 4)) + ξ) := mul_le_mul_of_nonneg_right p0 q1
      _ = _ := by ring
  have s1 : (2 : ℝ) ^ (m * j) * ((Kc m : ℝ) ^ j * (B * ε * (1 / 2) + ξ / 2)) ≤
      N ^ j * (B * ε / 2 + ξ / 2) := by
    calc _ = ((2 : ℝ) ^ (m * j) * (Kc m : ℝ) ^ j) * (B * ε * (1 / 2) + ξ / 2) := by ring
      _ ≤ N ^ j * (B * ε * (1 / 2) + ξ / 2) := mul_le_mul_of_nonneg_right pm q2
      _ = _ := by ring
  have hpos : 0 ≤ N ^ j * (B * ε + 3 / 2 * ξ) := by positivity
  have : (m : ℝ) * (N ^ j * (B * ε + 3 / 2 * ξ)) ≤ (R : ℝ) * (N ^ j * (B * ε + 3 / 2 * ξ)) :=
    mul_le_mul_of_nonneg_right hmR hpos
  nlinarith [s0, s1, hsum, this, hpos]

/-- The polylog threshold `Λ` for accuracy `η` at block length `2^R`, moment `j`. -/
noncomputable def pow2Lambda (R j : ℕ) (η : ℝ) : ℝ :=
  max 192 (2 * (8 * (154 + 32 * Real.log (1 / (η / (4 * ((R : ℝ) + 1) * (2 : ℝ) ^ R))) + j)) + 2)

/-- **Power-of-two evaluator exists with relative accuracy `η`** (c3').  For `Λ ≥ pow2Lambda`, either
the block is shorter than `Λ` (direct summation, exact) or the assembly of `cubic_pow2_assembly`
applies with `ε = η/(4(R+1)2^R)`, `ξ = η/(4(R+1))`. -/
theorem pow2_eval_exists (R j : ℕ) (hR : 1 ≤ R) (a b c : ℝ) (hc : 0 ≤ c) (η : ℝ) (hη0 : 0 < η)
    (hη1 : η ≤ 1) (Λ : ℝ) (hΛ : pow2Lambda R j η ≤ Λ) (h0 : c * ((2 : ℝ) ^ R) ^ 2 ≤ 1 / Λ) :
    ∃ V : ℂ, ‖V - cubicSumW (2 ^ R) j a b c‖ ≤ η * ((2 : ℝ) ^ R) ^ j := by
  have hΛ192 : 192 ≤ Λ := le_trans (le_max_left _ _) hΛ
  by_cases hlt : (2 : ℝ) ^ R < Λ
  · exact ⟨cubicSumW (2 ^ R) j a b c, by simp; positivity⟩
  · rw [not_lt] at hlt
    set N : ℝ := (2 : ℝ) ^ R with hN
    have hN1 : (1 : ℝ) ≤ N := one_le_pow₀ (by norm_num)
    have hR1 : (0 : ℝ) < (R : ℝ) + 1 := by positivity
    set ε : ℝ := η / (4 * ((R : ℝ) + 1) * N) with hε
    set ξ : ℝ := η / (4 * ((R : ℝ) + 1)) with hξ
    have hε0 : 0 < ε := by positivity
    have hξ0 : 0 < ξ := by positivity
    have hε1 : ε < Real.exp (-1) := by
      have h1 : ε ≤ 1 / 4 := by
        rw [hε, div_le_div_iff₀ (by positivity) (by norm_num)]
        nlinarith
      have h2 : (1 : ℝ) / 4 < Real.exp (-1) := by
        rw [Real.exp_neg]
        have := Real.exp_one_lt_d9
        rw [show (1 : ℝ) / 4 = (4 : ℝ)⁻¹ by norm_num]
        exact inv_strictAnti₀ (Real.exp_pos 1) (by linarith)
      linarith
    have hn : ∀ x, ‖thetaG0 (2 ^ R) a (-1) b x‖ ≤ N := fun x => by
      unfold thetaG0
      simpa using thetaSum_norm_le_length (2 ^ R) (a + -1 * x) b
    have hlarge : ∀ K : ℕ, Λ / 2 ≤ (K : ℝ) + 1 →
        32 * Real.log ((K : ℝ) / ε) + 8 + j ≤ (K : ℝ) / 4 := by
      intro K hK
      have hΛ' : 2 * (8 * (154 + 32 * Real.log (1 / ε) + j)) + 2 ≤ Λ :=
        le_trans (le_max_right _ _) hΛ
      have hKr : 8 * (154 + 32 * Real.log (1 / ε) + j) ≤ (K : ℝ) := by linarith
      exact large_K ε j hε0 K (by linarith) hKr
    obtain ⟨m, hmR, Kc, Mf, Me, T, Te₁, Te₃, L, Le₁, Le₃, K0, M0, Ms, T₁, T₃, Ts, L₁, L₃, Ls,
      hKc, hK0, herr⟩ := cubic_pow2_assembly R j hR a b c N hn Λ hΛ192 hc hlt h0 ε ξ hε0 hε1 hξ0 0
        hlarge
    have hc' := err_collapse R j m hmR Kc K0 N ε ξ (by positivity) hε0.le hξ0.le hKc hK0
    obtain ⟨V, hV⟩ : ∃ V : ℂ, ‖cubicSumW (2 ^ R) j a b c - V‖ ≤
        ((R : ℝ) + 1) * N ^ j * (N * ε + 3 / 2 * ξ) := ⟨_, herr.trans hc'⟩
    refine ⟨V, ?_⟩
    rw [norm_sub_rev]
    refine hV.trans ?_
    have e1 : ((R : ℝ) + 1) * (N * ε) = η / 4 := by
      rw [hε]; field_simp
    have e2 : ((R : ℝ) + 1) * ξ = η / 4 := by
      rw [hξ]; field_simp
    have hNj : 0 ≤ N ^ j := by positivity
    calc ((R : ℝ) + 1) * N ^ j * (N * ε + 3 / 2 * ξ)
        = N ^ j * (((R : ℝ) + 1) * (N * ε) + 3 / 2 * (((R : ℝ) + 1) * ξ)) := by ring
      _ = N ^ j * (5 / 8 * η) := by rw [e1, e2]; ring
      _ ≤ η * N ^ j := by nlinarith [mul_nonneg hNj hη0.le]

end ThreeTen
end DirichletDivisor
