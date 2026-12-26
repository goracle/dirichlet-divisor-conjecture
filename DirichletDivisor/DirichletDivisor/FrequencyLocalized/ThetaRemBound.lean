module

public import DirichletDivisor.FrequencyLocalized.MordellKernelBase
public import DirichletDivisor.FrequencyLocalized.MordellBoundarySignedConcreteFixedPoint
public import DirichletDivisor.FrequencyLocalized.ThetaIterKernel
public import DirichletDivisor.FrequencyLocalized.ThetaIterLemma55Match
public import DirichletDivisor.FrequencyLocalized.ThetaPhase1Wrapper

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP1: the accumulated remainder `rem` of the scheduled reciprocity iteration is `O(√(n₀/n_L))`

* `norm_mordellK_le_all`: `‖K_τ(v)‖ ≤ (4 + 2|v|)/√(2τ)` for every real `v` (round `v` to an integer
  `j`, apply the base bound `norm_mordellK_base` at `v - j` and the integer shift estimates).
* `bd2_norm_le`: a level's boundary correction is `≤ 10/√(2|τ'|)` while both kernel arguments have
  modulus `≤ 3`.
* `sched_rem_norm_le`: with `n_L > 0` and every level's kernel arguments in `[-3,3]`
  (guaranteed by `sched_boundary_arg` when `|α_l x| ≤ 1/2`), `‖schedRem‖ ≤ 35 √(n₀/n_L)`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem norm_mordellK_le_all (τ v : ℝ) (hτ : 0 < τ) :
    ‖mordellK τ v‖ ≤ (4 + 2 * |v|) / Real.sqrt (2 * τ) := by
  have hs : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.mpr (by linarith)
  set j : ℤ := round v with hj
  have hw : |v - j| ≤ 1 / 2 := abs_sub_round v
  have hjv : |(j : ℝ)| ≤ |v| + 1 / 2 := by
    have := abs_sub_abs_le_abs_sub (j : ℝ) v
    rw [abs_sub_comm] at hw
    linarith
  have hbase := norm_mordellK_base τ (v - j) hτ hw
  have hd : (0 : ℝ) ≤ 2 / Real.sqrt (2 * τ) := by positivity
  have key : ‖mordellK τ v‖ ≤ 3 / Real.sqrt (2 * τ) + |(j : ℝ)| * (2 / Real.sqrt (2 * τ)) := by
    rcases le_or_gt 0 j with h0 | h0
    · obtain ⟨b, hb⟩ := Int.eq_ofNat_of_zero_le h0
      have hv : v = (v - j) + (b : ℝ) := by
        have : (j : ℝ) = b := by exact_mod_cast hb
        rw [this]; ring
      have := mordellK_integerShift_norm_le τ (v - j) hτ b
      rw [← hv] at this
      have hb' : |(j : ℝ)| = b := by
        have : (j : ℝ) = b := by exact_mod_cast hb
        rw [this, abs_of_nonneg (Nat.cast_nonneg _)]
      rw [hb']
      linarith
    · obtain ⟨b, hb⟩ := Int.eq_ofNat_of_zero_le (by omega : 0 ≤ -j)
      have hjb : (j : ℝ) = -(b : ℝ) := by
        have : ((-j : ℤ) : ℝ) = b := by exact_mod_cast hb
        push_cast at this; linarith
      have hv : v = (v - j) - (b : ℝ) := by rw [hjb]; ring
      have := mordellK_integerShift_sub_norm_le τ (v - j) hτ b
      rw [← hv] at this
      have hb' : |(j : ℝ)| = b := by
        rw [hjb, abs_neg, abs_of_nonneg (Nat.cast_nonneg _)]
      rw [hb']
      linarith
  calc ‖mordellK τ v‖ ≤ 3 / Real.sqrt (2 * τ) + |(j : ℝ)| * (2 / Real.sqrt (2 * τ)) := key
    _ ≤ 3 / Real.sqrt (2 * τ) + (|v| + 1 / 2) * (2 / Real.sqrt (2 * τ)) := by gcongr
    _ = (4 + 2 * |v|) / Real.sqrt (2 * τ) := by ring

theorem norm_thetaBoundary_le (K : ℝ → ℂ) (z τ : ℝ) (m n : ℕ) :
    ‖thetaBoundary K z τ m n‖ ≤ 1 / 2 * ‖K (z + (2 * (n : ℝ) - 1) * τ - m + 1 / 2)‖ := by
  unfold thetaBoundary thetaBoundaryR
  rw [norm_mul, norm_mul, unitPhase_norm]
  have hI : ‖(Complex.I / 2 : ℂ)‖ = 1 / 2 := by simp
  rw [hI]; simp

/-- A level's boundary correction, with the exact kernel. -/
theorem bd2_norm_le (d : RecipLevel) (s : RecipState) (x : ℝ) (m n : ℕ) (hτ : d.τ' s ≠ 0)
    (h1 : |d.kArg s x m n| ≤ 3) (h2 : |d.kArg s x 0 0| ≤ 3) :
    ‖d.bd2 (mordellK |d.τ' s|) s x m n‖ ≤ 10 / Real.sqrt (2 * |d.τ' s|) := by
  have hpos : 0 < |d.τ' s| := abs_pos.mpr hτ
  have hK : ∀ v : ℝ, |v| ≤ 3 → ‖mordellK |d.τ' s| v‖ ≤ 10 / Real.sqrt (2 * |d.τ' s|) := by
    intro v hv
    have := norm_mordellK_le_all _ v hpos
    refine this.trans ?_
    gcongr
    linarith [abs_nonneg v]
  unfold RecipLevel.kArg at h1 h2
  unfold RecipLevel.bd2
  by_cases hp : 0 < d.τ' s
  · simp only [if_pos hp, abs_of_pos hp] at h1 h2 ⊢
    refine (norm_sub_le _ _).trans ?_
    have a := norm_thetaBoundary_le (mordellK (d.τ' s)) (d.z' s + s.2.1 * x) (d.τ' s) m n
    have b := norm_thetaBoundary_le (mordellK (d.τ' s)) (d.z' s + s.2.1 * x) (d.τ' s) 0 0
    have ha := hK (d.z' s + s.2.1 * x + (2 * (n : ℝ) - 1) * d.τ' s - m + 1 / 2) h1
    have hb := hK (d.z' s + s.2.1 * x + (2 * ((0 : ℕ) : ℝ) - 1) * d.τ' s - ((0 : ℕ) : ℝ) + 1 / 2)
      (by simpa using h2)
    rw [abs_of_pos hp] at ha hb
    push_cast at a b hb ⊢
    nlinarith
  · simp only [if_neg hp] at h1 h2 ⊢
    have hq : |d.τ' s| = -d.τ' s := abs_of_nonpos (not_lt.mp hp)
    rw [hq] at h1 h2 ⊢
    rw [RCLike.norm_conj]
    refine (norm_sub_le _ _).trans ?_
    have a := norm_thetaBoundary_le (mordellK (-d.τ' s)) (-(d.z' s + s.2.1 * x)) (-d.τ' s) m n
    have b := norm_thetaBoundary_le (mordellK (-d.τ' s)) (-(d.z' s + s.2.1 * x)) (-d.τ' s) 0 0
    have ha := hK (-(d.z' s + s.2.1 * x) + (2 * (n : ℝ) - 1) * -d.τ' s - m + 1 / 2) (by simpa [hq] using h1)
    have hb := hK (-(d.z' s + s.2.1 * x) + (2 * ((0 : ℕ) : ℝ) - 1) * -d.τ' s - ((0 : ℕ) : ℝ) + 1 / 2)
      (by simpa [hq] using h2)
    rw [hq] at ha hb
    push_cast at a b hb ⊢
    nlinarith

/-- Lengths at least halve per level. -/
theorem sched_len_pow (s0 : RecipState) (n0 l k : ℕ) :
    2 ^ k * schedLens s0 n0 (l + k) ≤ schedLens s0 n0 l := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h := schedLen_le_half (schedStates s0 (l + k)) (schedLens s0 n0 (l + k))
    have : schedLens s0 n0 (l + (k + 1)) = schedLen (schedStates s0 (l + k)) (schedLens s0 n0 (l + k)) := rfl
    rw [this, pow_succ]
    calc 2 ^ k * 2 * schedLen (schedStates s0 (l + k)) (schedLens s0 n0 (l + k))
        = 2 ^ k * (2 * schedLen (schedStates s0 (l + k)) (schedLens s0 n0 (l + k))) := by ring
      _ ≤ 2 ^ k * schedLens s0 n0 (l + k) := Nat.mul_le_mul_left _ h
      _ ≤ _ := ih

/-- One level of the remainder: `‖prod_l * bd2_l‖ ≤ 10 √(n₀/n_{l+1})`. -/
theorem sched_term_le (s0 : RecipState) (n0 l : ℕ) (x : ℝ)
    (hpos : 0 < schedLens s0 n0 (l + 1))
    (hx : |(schedStates s0 l).2.1 * x| ≤ 1 / 2) :
    ‖(∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
        (schedLevel (schedStates s0 l)).bd2 (schedKExact s0 l) (schedStates s0 l) x
          (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l)‖ ≤
      10 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 (l + 1) : ℝ)) := by
  have hτ := sched_tau_ne s0 n0 l hpos
  have hl : 0 < schedLens s0 n0 l := lt_of_lt_of_le hpos (schedLens_le_pred s0 n0 l)
  have hbd := sched_boundary_arg (schedStates s0 l) (schedLens s0 n0 l) x (1 / 2) hτ hx
  have e : schedLens s0 n0 (l + 1) = schedLen (schedStates s0 l) (schedLens s0 n0 l) := rfl
  rw [← e] at hbd
  have hb := bd2_norm_le (schedLevel (schedStates s0 l)) (schedStates s0 l) x
    (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l) hτ
    (by rw [abs_le]; constructor <;> linarith [hbd.1.1, hbd.1.2])
    (by rw [abs_le]; constructor <;> linarith [hbd.2.1, hbd.2.2])
  have hprod := sched_prod_le s0 n0 x l hl
  rw [norm_mul, norm_prod]
  have hτpos : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := abs_pos.mpr hτ
  have hfl := schedLens_succ_le (schedStates s0 l) (schedLens s0 n0 l)
  have hnl : (0 : ℝ) < schedLens s0 n0 l := by exact_mod_cast hl
  have hn1 : (0 : ℝ) < schedLens s0 n0 (l + 1) := by exact_mod_cast hpos
  -- 1/√(2|τ'|) ≤ √(n_l / n_{l+1})
  have h2 : 10 / Real.sqrt (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) ≤
      10 * Real.sqrt ((schedLens s0 n0 l : ℝ) / (schedLens s0 n0 (l + 1) : ℝ)) := by
    rw [div_eq_mul_inv]
    gcongr
    rw [← Real.sqrt_inv]
    apply Real.sqrt_le_sqrt
    rw [inv_le_comm₀ (by positivity) (by positivity), inv_div, div_le_iff₀ hnl]
    have : (schedLens s0 n0 (l + 1) : ℝ) ≤ 2 * (schedLens s0 n0 l : ℝ) *
        |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := hfl
    nlinarith
  calc _ ≤ Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 l : ℝ)) *
        (10 * Real.sqrt ((schedLens s0 n0 l : ℝ) / (schedLens s0 n0 (l + 1) : ℝ))) :=
        mul_le_mul hprod (hb.trans h2) (norm_nonneg _) (Real.sqrt_nonneg _)
    _ = 10 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 (l + 1) : ℝ)) := by
        rw [← mul_assoc, mul_comm _ 10, mul_assoc, ← Real.sqrt_mul (by positivity)]
        congr 2
        field_simp

/-- **The remainder is `O(√(n₀/n_L))`**, for every `x` with `|α_l x| ≤ 1/2` at all levels. -/
theorem sched_rem_norm_le (s0 : RecipState) (n0 L : ℕ) (x : ℝ)
    (hL : 0 < schedLens s0 n0 L)
    (hx : ∀ l < L, |(schedStates s0 l).2.1 * x| ≤ 1 / 2) :
    ‖schedRem s0 n0 (schedKExact s0) L x‖ ≤ 35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) := by
  set r : ℝ := Real.sqrt 2 / 2 with hr
  have hr0 : 0 ≤ r := by positivity
  have hr1 : r ≤ 5 / 7 := by
    have : Real.sqrt 2 < 1.42 := by
      rw [Real.sqrt_lt' (by norm_num)]; norm_num
    rw [hr]; linarith
  have hnL : (0 : ℝ) < schedLens s0 n0 L := by exact_mod_cast hL
  -- termwise: √(n₀/n_{l+1}) ≤ √(n₀/n_L) r^{L-1-l}
  have hterm : ∀ l ∈ range L, ‖(∏ j ∈ range l, (schedLevel (schedStates s0 j)).coeff2 (schedStates s0 j) x) *
        (schedLevel (schedStates s0 l)).bd2 (schedKExact s0 l) (schedStates s0 l) x
          (schedLens s0 n0 (l + 1)) (schedLens s0 n0 l)‖ ≤
      10 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * r ^ (L - 1 - l) := by
    intro l hl
    have hl' := mem_range.mp hl
    have hpos : 0 < schedLens s0 n0 (l + 1) := lt_of_lt_of_le hL (schedLens_anti s0 n0 (by omega))
    refine (sched_term_le s0 n0 l x hpos (hx l hl')).trans ?_
    have hk := sched_len_pow s0 n0 (l + 1) (L - 1 - l)
    have hidx : l + 1 + (L - 1 - l) = L := by omega
    rw [hidx] at hk
    have hkR : (2 : ℝ) ^ (L - 1 - l) * (schedLens s0 n0 L : ℝ) ≤ (schedLens s0 n0 (l + 1) : ℝ) := by
      exact_mod_cast hk
    have hn1 : (0 : ℝ) < schedLens s0 n0 (l + 1) := by exact_mod_cast hpos
    have hr2 : r ^ 2 = 1 / 2 := by
      rw [hr, div_pow, Real.sq_sqrt (by norm_num)]; norm_num
    have hrk : (r ^ (L - 1 - l)) ^ 2 = 1 / 2 ^ (L - 1 - l) := by
      rw [← pow_mul, mul_comm, pow_mul, hr2, one_div, inv_pow, one_div]
    have key : Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 (l + 1) : ℝ)) ≤
        Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * r ^ (L - 1 - l) := by
      have : Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * r ^ (L - 1 - l) =
          Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ) * (r ^ (L - 1 - l)) ^ 2) := by
        rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
      rw [this]
      apply Real.sqrt_le_sqrt
      rw [hrk, div_mul_div_comm, div_le_div_iff₀ hn1 (by positivity)]
      have h2 : (0 : ℝ) < 2 ^ (L - 1 - l) := by positivity
      have : (n0 : ℝ) * (2 ^ (L - 1 - l) * (schedLens s0 n0 L : ℝ)) ≤
          (n0 : ℝ) * (schedLens s0 n0 (l + 1) : ℝ) := by
        gcongr
      nlinarith [this]
    linarith
  calc _ ≤ ∑ l ∈ range L, 10 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * r ^ (L - 1 - l) :=
        (norm_sum_le _ _).trans (sum_le_sum hterm)
    _ = 10 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * ∑ k ∈ range L, r ^ k := by
        rw [← mul_sum, ← sum_range_reflect (fun k => r ^ k) L]
    _ ≤ 10 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) * (7 / 2) := by
        gcongr
        have h1 : (1 - r) * ∑ k ∈ range L, r ^ k ≤ 1 := by
          rw [mul_comm, geom_sum_mul_neg]
          have : 0 ≤ r ^ L := by positivity
          linarith
        nlinarith [Finset.sum_nonneg (fun k (_ : k ∈ range L) => pow_nonneg hr0 k)]
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
