module

public import DirichletDivisor.FrequencyLocalized.RayMomentValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# Explicit ray-moment evaluator parameters
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem gInc_tail_le (a : ℝ) (ha : 0 < a) (k : ℕ) (T : ℝ) (hT : 0 ≤ T) :
    (k.factorial : ℝ) / a ^ (k + 1) - gInc a T k ≤
      (k.factorial : ℝ) * (2 / a) ^ (k + 1) * Real.exp (-(a * T) / 2) := by
  set f : ℝ → ℝ := fun t => t ^ k * Real.exp (-(a * t)) with hf
  have hint := integrableOn_pow_mul_exp k a ha
  have hsplit : (k.factorial : ℝ) / a ^ (k + 1) - gInc a T k = ∫ t in Set.Ioi T, f t := by
    rw [← integral_pow_exp_neg_Ioi k a ha, ← gInc_eq a T ha k, intervalIntegral.integral_of_le hT,
      ← Set.Ioc_union_Ioi_eq_Ioi hT]
    rw [MeasureTheory.setIntegral_union (Set.disjoint_left.2 (fun t (h1 : t ∈ Set.Ioc (0:ℝ) T)
      (h2 : t ∈ Set.Ioi T) => absurd h1.2 (not_le.2 h2))) measurableSet_Ioi
      (hint.mono_set Set.Ioc_subset_Ioi_self) (hint.mono_set (Set.Ioi_subset_Ioi hT))]
    ring
  rw [hsplit]
  have hb : ∀ t ∈ Set.Ioi T, f t ≤ (k.factorial : ℝ) * (2 / a) ^ k * Real.exp (-(a / 2) * t) := by
    intro t ht
    have ht0 : 0 ≤ t := hT.trans (le_of_lt ht)
    have h1 := Real.pow_div_factorial_le_exp (a * t / 2) (by positivity) k
    have h2 : t ^ k ≤ (k.factorial : ℝ) * (2 / a) ^ k * Real.exp (a * t / 2) := by
      have : (a * t / 2) ^ k = (a / 2) ^ k * t ^ k := by rw [← mul_pow]; ring_nf
      rw [this] at h1
      have hk : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
      have h3 : (a / 2) ^ k * t ^ k ≤ Real.exp (a * t / 2) * k.factorial := by
        rwa [div_le_iff₀ hk] at h1
      have h4 : (2 / a) ^ k * (a / 2) ^ k = 1 := by rw [← mul_pow]; field_simp; simp
      calc t ^ k = (2 / a) ^ k * ((a / 2) ^ k * t ^ k) := by rw [← mul_assoc, h4, one_mul]
        _ ≤ (2 / a) ^ k * (Real.exp (a * t / 2) * k.factorial) :=
            mul_le_mul_of_nonneg_left h3 (by positivity)
        _ = _ := by ring
    calc f t = t ^ k * Real.exp (-(a * t)) := rfl
      _ ≤ ((k.factorial : ℝ) * (2 / a) ^ k * Real.exp (a * t / 2)) * Real.exp (-(a * t)) :=
          mul_le_mul_of_nonneg_right h2 (Real.exp_nonneg _)
      _ = (k.factorial : ℝ) * (2 / a) ^ k * Real.exp (-(a / 2) * t) := by
          rw [mul_assoc, ← Real.exp_add]; congr 2; ring
  have hgi : IntegrableOn (fun t : ℝ => (k.factorial : ℝ) * (2 / a) ^ k * Real.exp (-(a / 2) * t))
      (Set.Ioi T) :=
    (integrableOn_exp_mul_Ioi (by linarith : -(a / 2) < 0) T).const_mul _
  calc ∫ t in Set.Ioi T, f t ≤ ∫ t in Set.Ioi T, (k.factorial : ℝ) * (2 / a) ^ k *
        Real.exp (-(a / 2) * t) :=
        MeasureTheory.setIntegral_mono_on (hint.mono_set (Set.Ioi_subset_Ioi hT)) hgi
          measurableSet_Ioi hb
    _ = (k.factorial : ℝ) * (2 / a) ^ k * (-Real.exp (-(a / 2) * T) / (-(a / 2))) := by
        rw [MeasureTheory.integral_const_mul, integral_exp_mul_Ioi (by linarith : -(a / 2) < 0)]
    _ = (k.factorial : ℝ) * (2 / a) ^ (k + 1) * Real.exp (-(a * T) / 2) := by
        rw [show -(a * T) / 2 = -(a / 2) * T by ring]
        have hai : a * a⁻¹ = 1 := mul_inv_cancel₀ ha.ne'
        field_simp
        ring_nf
        rw [hai]
        ring

theorem gInc_le_G (a : ℝ) (ha : 0 < a) (k : ℕ) (T : ℝ) (hT : 0 ≤ T) :
    gInc a T k ≤ (k.factorial : ℝ) / a ^ (k + 1) := by
  have hint := integrableOn_pow_mul_exp k a ha
  have hsplit : (k.factorial : ℝ) / a ^ (k + 1) - gInc a T k =
      ∫ t in Set.Ioi T, t ^ k * Real.exp (-(a * t)) := by
    rw [← integral_pow_exp_neg_Ioi k a ha, ← gInc_eq a T ha k, intervalIntegral.integral_of_le hT,
      ← Set.Ioc_union_Ioi_eq_Ioi hT]
    rw [MeasureTheory.setIntegral_union (Set.disjoint_left.2 (fun t (h1 : t ∈ Set.Ioc (0:ℝ) T)
      (h2 : t ∈ Set.Ioi T) => absurd h1.2 (not_le.2 h2))) measurableSet_Ioi
      (hint.mono_set Set.Ioc_subset_Ioi_self) (hint.mono_set (Set.Ioi_subset_Ioi hT))]
    ring
  have : 0 ≤ ∫ t in Set.Ioi T, t ^ k * Real.exp (-(a * t)) :=
    MeasureTheory.setIntegral_nonneg measurableSet_Ioi (fun t ht => by
      have : 0 ≤ t := hT.trans (le_of_lt ht)
      positivity)
  linarith

/-- Explicit cutoff. -/
noncomputable def rayT (m : ℝ) (k : ℕ) (ε : ℝ) : ℝ :=
  (2 / (2 * Real.pi * m)) *
    max 0 (Real.log (2 * ((k.factorial : ℝ) * (2 / (2 * Real.pi * m)) ^ (k + 1)) / ε))

/-- Explicit Taylor order. -/
noncomputable def rayP (β m : ℝ) (k : ℕ) (ε : ℝ) : ℕ :=
  Nat.clog 2 (⌈(4 * ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) + 1) / ε + 1) *
    Real.exp (2 * (2 * Real.pi * |β| * rayT m k ε ^ 2))⌉₊ + 1)

theorem ray_explicit (β m : ℝ) (k : ℕ) (hm : 0 < m) (ε : ℝ) (hε : 0 < ε) :
    0 ≤ rayT m k ε ∧
    2 * Real.pi * |β| * rayT m k ε ^ 2 / ((rayP β m k ε : ℕ) + 1) ≤ 1 / 2 ∧
    2 * (2 * Real.pi * |β| * rayT m k ε ^ 2) ^ (rayP β m k ε) / ((rayP β m k ε).factorial : ℝ) *
        gInc (2 * Real.pi * m) (rayT m k ε) k +
      ((k.factorial : ℝ) / (2 * Real.pi * m) ^ (k + 1) - gInc (2 * Real.pi * m) (rayT m k ε) k) ≤ ε := by
  set a := 2 * Real.pi * m with ha
  have hapos : 0 < a := by positivity
  set G := (k.factorial : ℝ) / a ^ (k + 1) with hG
  have hG0 : 0 ≤ G := by positivity
  set C := (k.factorial : ℝ) * (2 / a) ^ (k + 1) with hC
  have hC0 : 0 < C := by
    have : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
    positivity
  set T := rayT m k ε with hTd
  have hT : 0 ≤ T := by
    rw [hTd]; unfold rayT; rw [← ha]; exact mul_nonneg (by positivity) (le_max_left _ _)
  -- tail
  have htail : G - gInc a T k ≤ ε / 2 := by
    refine (gInc_tail_le a hapos k T hT).trans ?_
    have hL : Real.exp (-(a * T) / 2) ≤ ε / (2 * C) := by
      have : -(a * T) / 2 = -(max 0 (Real.log (2 * C / ε))) := by
        rw [hTd]; unfold rayT; rw [← ha, ← hC]; field_simp
      rw [this]
      calc Real.exp (-(max 0 (Real.log (2 * C / ε)))) ≤ Real.exp (-(Real.log (2 * C / ε))) :=
            Real.exp_le_exp.2 (by linarith [le_max_right 0 (Real.log (2 * C / ε))])
        _ = ε / (2 * C) := by
            rw [Real.exp_neg, Real.exp_log (by positivity)]; field_simp
    calc C * Real.exp (-(a * T) / 2) ≤ C * (ε / (2 * C)) := mul_le_mul_of_nonneg_left hL hC0.le
      _ = ε / 2 := by field_simp
  set x := 2 * Real.pi * |β| * T ^ 2 with hx
  have hx0 : 0 ≤ x := by positivity
  set P := rayP β m k ε with hPd
  have hPpow : (4 * (G + 1) / ε + 1) * Real.exp (2 * x) < (2 : ℝ) ^ P := by
    have h1 : (⌈(4 * (G + 1) / ε + 1) * Real.exp (2 * x)⌉₊ + 1 : ℕ) ≤ 2 ^ P :=
      Nat.le_pow_clog (by norm_num) _
    have h2 := Nat.le_ceil ((4 * (G + 1) / ε + 1) * Real.exp (2 * x))
    have h3 : ((⌈(4 * (G + 1) / ε + 1) * Real.exp (2 * x)⌉₊ + 1 : ℕ) : ℝ) ≤ 2 ^ P := by exact_mod_cast h1
    push_cast at h3
    linarith
  have hexp1 : 1 ≤ (4 * (G + 1) / ε + 1) * Real.exp (2 * x) := by
    have h1 : 1 ≤ Real.exp (2 * x) := Real.one_le_exp (by linarith)
    have h2 : 1 ≤ 4 * (G + 1) / ε + 1 := by
      have : 0 ≤ 4 * (G + 1) / ε := by positivity
      linarith
    nlinarith
  refine ⟨hT, ?_, ?_⟩
  · -- x / (P+1) ≤ 1/2
    have hlt : Real.exp (2 * x) < 2 ^ P := by
      refine lt_of_le_of_lt ?_ hPpow
      have : 1 ≤ 4 * (G + 1) / ε + 1 := by
        have : 0 ≤ 4 * (G + 1) / ε := by positivity
        linarith
      nlinarith [Real.exp_pos (2 * x)]
    have h2x : 2 * x < (P : ℝ) := by
      have := Real.log_lt_log (Real.exp_pos _) hlt
      rw [Real.log_exp, Real.log_pow] at this
      have hl2 : Real.log 2 < 1 := by
        have := Real.log_two_lt_d9; linarith
      have hP0 : (0 : ℝ) ≤ P := Nat.cast_nonneg _
      nlinarith
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  · -- the Taylor remainder
    have hgi := gInc_le_G a hapos k T hT
    have hg0 : 0 ≤ gInc a T k := by
      rw [← gInc_eq a T hapos k]
      exact intervalIntegral.integral_nonneg hT (fun t ht => by have := ht.1; positivity)
    have hxP : x ^ P / (P.factorial : ℝ) ≤ Real.exp (2 * x) / 2 ^ P := by
      have := Real.pow_div_factorial_le_exp (2 * x) (by positivity) P
      have h2 : (2 * x) ^ P = 2 ^ P * x ^ P := by rw [mul_pow]
      rw [h2, mul_div_assoc] at this
      have hf : (0 : ℝ) < P.factorial := by exact_mod_cast Nat.factorial_pos P
      rw [le_div_iff₀ (by positivity)]
      have h3 : 2 ^ P * (x ^ P / (P.factorial : ℝ)) ≤ Real.exp (2 * x) := by
        have := this; rw [mul_div_assoc] at *; linarith
      nlinarith [h3]
    have hbd : Real.exp (2 * x) / 2 ^ P ≤ ε / (4 * (G + 1)) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have hh : (4 * (G + 1) / ε) * Real.exp (2 * x) < 2 ^ P := by
        have := Real.exp_pos (2 * x); nlinarith
      have e : (4 * (G + 1) / ε) * Real.exp (2 * x) * ε = 4 * (G + 1) * Real.exp (2 * x) := by
        field_simp
      nlinarith [mul_lt_mul_of_pos_right hh hε]
    have h1 : 2 * x ^ P / (P.factorial : ℝ) * gInc a T k ≤ ε / 2 := by
      have e : 2 * x ^ P / (P.factorial : ℝ) = 2 * (x ^ P / (P.factorial : ℝ)) := by ring
      rw [e]
      have hq : x ^ P / (P.factorial : ℝ) * (G + 1) ≤ ε / 4 := by
        have := mul_le_mul_of_nonneg_right (hxP.trans hbd) (by positivity : (0 : ℝ) ≤ G + 1)
        calc _ ≤ ε / (4 * (G + 1)) * (G + 1) := this
          _ = ε / 4 := by field_simp
      have hq2 : x ^ P / (P.factorial : ℝ) * gInc a T k ≤ x ^ P / (P.factorial : ℝ) * (G + 1) :=
        mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      nlinarith
    linarith

end ThreeTen
end DirichletDivisor
