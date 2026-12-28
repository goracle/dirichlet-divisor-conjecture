import DirichletDivisor.FrequencyLocalized.ExpSumEvaluator

/-!
# WP9(c): the `ExpSumEval` instance from the degree-`S` table (ordinary Hiary §4.4 table)

`eval` returns the fixed-point table query at the nearest grid point; `spec` is
`polyTable_evaluator_accuracy` (with `τ = M^l / 2^ε`); the query operation count is the stated cost
model `queryOps D S = D (S D + 1)(S + 2)` (D Taylor terms, each forming `Qⁿ` and a dot product with
`≤ S D + 1` stored moments) at the explicit Taylor order `D = ⌈log₂(4 (M+1)^{l+1}/τ)⌉`, which is
polylogarithmic: `D ≤ 3 + ε + (l+1)(⌊log₂ M⌋ + 2)`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Admissible inputs: `M ≥ 1`, `S ≥ 1`, all coefficients in `[-1/2, 1/2]`. -/
def expAdm (M _l S : ℕ) (β : ℕ → ℝ) : Prop :=
  1 ≤ M ∧ 1 ≤ S ∧ ∀ s ∈ Finset.Icc 1 S, |β s| ≤ 1 / 2

/-- Stated per-query operation model (R5 caveat: not yet tied to an operation monad). -/
def queryOps (D S : ℕ) : ℕ := D * (S * D + 1) * (S + 2)

theorem queryOps_mono {D D' : ℕ} (h : D ≤ D') (S : ℕ) : queryOps D S ≤ queryOps D' S := by
  unfold queryOps
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul h (Nat.add_le_add_right (Nat.mul_le_mul_left S h) 1))

/-- The Taylor order used for target `ε` bits. -/
noncomputable def expD (M l ε : ℕ) : ℕ :=
  Nat.clog 2 ⌈4 * ((M + 1 : ℕ) : ℝ) ^ (l + 1) / ((M : ℝ) ^ l / 2 ^ ε)⌉₊

/-- Explicit polylog bound on the Taylor order. -/
def expDBound (logM l ε : ℕ) : ℕ := 3 + ε + (l + 1) * (logM + 2)

theorem expD_le (M l ε : ℕ) (hM : 1 ≤ M) : expD M l ε ≤ expDBound (Nat.log 2 M) l ε := by
  unfold expD expDBound
  apply Nat.clog_le_of_le_pow
  have hMr : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hMl : (1 : ℝ) ≤ (M : ℝ) ^ l := one_le_pow₀ hMr
  have h1 : M + 1 ≤ 2 ^ (Nat.log 2 M + 2) := by
    have := Nat.lt_pow_succ_log_self (by norm_num : 1 < 2) M
    calc M + 1 ≤ 2 ^ (Nat.log 2 M + 1) := this
      _ ≤ 2 ^ (Nat.log 2 M + 2) := Nat.pow_le_pow_right (by norm_num) (by omega)
  have h1r : ((M + 1 : ℕ) : ℝ) ≤ 2 ^ (Nat.log 2 M + 2) := by exact_mod_cast h1
  have h2 : ((M + 1 : ℕ) : ℝ) ^ (l + 1) ≤ (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) := by
    rw [pow_mul]
    exact pow_le_pow_left₀ (by positivity) h1r _
  have hx : 4 * ((M + 1 : ℕ) : ℝ) ^ (l + 1) / ((M : ℝ) ^ l / 2 ^ ε) ≤
      (2 : ℝ) ^ (3 + ε + (l + 1) * (Nat.log 2 M + 2)) := by
    rw [div_div_eq_mul_div, div_le_iff₀ (by positivity)]
    have : (4 : ℝ) * ((M + 1 : ℕ) : ℝ) ^ (l + 1) * 2 ^ ε ≤ 4 * (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) * 2 ^ ε :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h2 (by norm_num)) (by positivity)
    have e : (2 : ℝ) ^ (3 + ε + (l + 1) * (Nat.log 2 M + 2)) =
        8 * (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) * 2 ^ ε := by
      rw [pow_add, pow_add, mul_comm (l + 1)]; ring
    rw [e]
    have hp : (0 : ℝ) ≤ (2 : ℝ) ^ ((Nat.log 2 M + 2) * (l + 1)) * 2 ^ ε := by positivity
    nlinarith [hMl, hp, this]
  have : ⌈4 * ((M + 1 : ℕ) : ℝ) ^ (l + 1) / ((M : ℝ) ^ l / 2 ^ ε)⌉₊ ≤ 2 ^ (3 + ε + (l + 1) * (Nat.log 2 M + 2)) := by
    apply Nat.ceil_le.2
    exact_mod_cast hx
  exact this

/-- The table query value at precision `q` and grid `m` (scaled by `M^{-l}`). -/
noncomputable def expQueryVal (M l S ε q : ℕ) (β : ℕ → ℝ) (m : ℕ → ℤ) : ℂ :=
  ((M : ℂ) ^ l)⁻¹ *
    polyQueryApprox (expD M l ε) S (gridDelta (M + 1) (Nat.clog 2 (8 * S * (M + 1))) S β m)
      (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs (Nat.clog 2 (8 * S * (M + 1))) (q + 2)
        (twiddleWord q q (Nat.clog 2 (8 * S * (M + 1)))))
        (phaseInputFx q q (l + r) (M + 1) (2 ^ Nat.clog 2 (8 * S * (M + 1))) (gridAS (M + 1) S m) S
          (gridBS (M + 1) S))) (-(m 1 : ZMod (2 ^ Nat.clog 2 (8 * S * (M + 1))))))

theorem expEval_exists (M l S ε : ℕ) (β : ℕ → ℝ) (h : expAdm M l S β) :
    ∃ v : ℂ, ‖expPolySum M l S β - v‖ ≤ (1 : ℝ) / 2 ^ ε ∧ ∃ q m, v = expQueryVal M l S ε q β m := by
  obtain ⟨hM, hS, hβ⟩ := h
  set N := M + 1 with hNdef
  have hN : 1 ≤ N := by omega
  set T := Nat.clog 2 (8 * S * N) with hTdef
  have hT : 8 * S * N ≤ 2 ^ T := Nat.le_pow_clog (by norm_num) _
  have hMr : (1 : ℝ) ≤ M := by exact_mod_cast hM
  have hMl : (0 : ℝ) < (M : ℝ) ^ l := by positivity
  have hτ : (0 : ℝ) < (M : ℝ) ^ l / 2 ^ ε := by positivity
  obtain ⟨D, q₀, hD, hsch⟩ := polyTable_evaluator_accuracy l N T S hN hS hT _ hτ
  obtain ⟨m, -, hm⟩ := hsch q₀ le_rfl β (fun _ => 1 / 2) hβ
  refine ⟨expQueryVal M l S ε q₀ β m, ?_, q₀, m, rfl⟩
  have hD' : D = expD M l ε := by rw [hD]; rfl
  subst hD'
  unfold expQueryVal
  rw [expPolySum_eq_polyExpSum, ← mul_sub, norm_mul, norm_inv, norm_pow, Complex.norm_natCast]
  have hm' : ‖polyExpSum (M + 1) l (phasePoly S β) -
      polyQueryApprox (expD M l ε) S (gridDelta N T S β m) (fun r => gfxEv (q₀ + 2)
        (fxEvalMX (fftMachinePairs T (q₀ + 2) (twiddleWord q₀ q₀ T))
          (phaseInputFx q₀ q₀ (l + r) N (2 ^ T) (gridAS N S m) S (gridBS N S)))
        (-(m 1 : ZMod (2 ^ T))))‖ ≤ (M : ℝ) ^ l / 2 ^ ε := by
    rw [norm_sub_rev]; exact hm
  calc ((M : ℝ) ^ l)⁻¹ * _ ≤ ((M : ℝ) ^ l)⁻¹ * ((M : ℝ) ^ l / 2 ^ ε) :=
        mul_le_mul_of_nonneg_left hm' (by positivity)
    _ = 1 / 2 ^ ε := by field_simp


open Classical in
/-- **The `ExpSumEval` instance** (ordinary degree-`S` §4.4 table): value = table query at the nearest
grid point, accuracy `1/2^ε`, query operations `queryOps (expD M l ε) S ≤ queryOps (expDBound …) S`. -/
noncomputable def expSumEvalInst : ExpSumEval expAdm
    (fun logM l S ε => queryOps (expDBound logM l ε) S) where
  eval M l S β ε :=
    if h : expAdm M l S β then Classical.choose (expEval_exists M l S ε β h) else 0
  spec M l S β ε h := by
    have := (Classical.choose_spec (expEval_exists M l S ε β h)).1
    simpa [dif_pos h] using this
  ops M _l S _β ε := queryOps (expD M _l ε) S
  ops_le M l S β ε h := (queryOps_mono (expD_le M l ε h.1) S)

/-- **Polynomial-weight sums through any `ExpSumEval`**: the weighted sum with phase `phasePoly S β`
is within `Σ_j |q_j| M^{l+j} / 2^ε` of the evaluator combination. -/
theorem expSum_polyweight_eval {adm : ℕ → ℕ → ℕ → (ℕ → ℝ) → Prop}
    {cost : ℕ → ℕ → ℕ → ℕ → ℕ} (E : ExpSumEval adm cost) (M l S ε : ℕ) (β : ℕ → ℝ)
    (Q : Polynomial ℝ) (hM : M ≠ 0) (hadm : ∀ j, adm M (l + j) S β) :
    ‖∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((Q.eval (k : ℝ) : ℝ) : ℂ) *
        Complex.exp (2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ))) -
      ∑ j ∈ Finset.range (Q.natDegree + 1), ((Q.coeff j : ℝ) : ℂ) *
        ((M : ℂ) ^ (l + j) * E.eval M (l + j) S β ε)‖ ≤
      ∑ j ∈ Finset.range (Q.natDegree + 1), |Q.coeff j| * (M : ℝ) ^ (l + j) * (1 / 2 ^ ε) := by
  rw [expSum_polyweight M l S β Q hM, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [← mul_sub, ← mul_sub, norm_mul, norm_mul, Complex.norm_real, Real.norm_eq_abs,
    norm_pow, Complex.norm_natCast]
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_left (E.spec M (l + j) S β ε (hadm j)) (by positivity)) (abs_nonneg _)

/-- **G1 wiring (table phase)**: an exponential sum with amplitude `w k` within `δ` of
`k^l Q(k)` (`Q` real, from `power_affine_poly`) and phase `phasePoly S β` is evaluated by any
`ExpSumEval` up to `(M+1) δ + Σ_j |q_j| M^{l+j} / 2^ε`. -/
theorem expSum_amp_eval {adm : ℕ → ℕ → ℕ → (ℕ → ℝ) → Prop}
    {cost : ℕ → ℕ → ℕ → ℕ → ℕ} (E : ExpSumEval adm cost) (M l S ε : ℕ) (β : ℕ → ℝ)
    (Q : Polynomial ℝ) (hM : M ≠ 0) (hadm : ∀ j, adm M (l + j) S β) (w : ℕ → ℂ) (δ : ℝ)
    (hw : ∀ k ∈ Finset.range (M + 1), ‖w k - (k : ℂ) ^ l * ((Q.eval (k : ℝ) : ℝ) : ℂ)‖ ≤ δ) :
    ‖∑ k ∈ Finset.range (M + 1), w k *
        Complex.exp (2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ))) -
      ∑ j ∈ Finset.range (Q.natDegree + 1), ((Q.coeff j : ℝ) : ℂ) *
        ((M : ℂ) ^ (l + j) * E.eval M (l + j) S β ε)‖ ≤
      ((M : ℝ) + 1) * δ +
        ∑ j ∈ Finset.range (Q.natDegree + 1), |Q.coeff j| * (M : ℝ) ^ (l + j) * (1 / 2 ^ ε) := by
  set ph : ℕ → ℂ := fun k => Complex.exp (2 * Real.pi * Complex.I *
    (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ))) with hph
  have h1 : ‖∑ k ∈ Finset.range (M + 1), w k * ph k -
      ∑ k ∈ Finset.range (M + 1), (k : ℂ) ^ l * ((Q.eval (k : ℝ) : ℝ) : ℂ) * ph k‖ ≤
      ((M : ℝ) + 1) * δ := by
    rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans ?_
    calc ∑ k ∈ Finset.range (M + 1), ‖w k * ph k - (k : ℂ) ^ l * ((Q.eval (k : ℝ) : ℝ) : ℂ) * ph k‖
        ≤ ∑ _k ∈ Finset.range (M + 1), δ := by
          refine Finset.sum_le_sum fun k hk => ?_
          have hn : ‖ph k‖ = 1 := by
            simp only [hph]
            rw [show 2 * Real.pi * Complex.I * (∑ s ∈ Finset.Icc 1 S, ((β s * (k : ℝ) ^ s : ℝ) : ℂ)) =
              ((2 * Real.pi * ∑ s ∈ Finset.Icc 1 S, β s * (k : ℝ) ^ s : ℝ) : ℂ) * Complex.I by
              push_cast; ring]
            exact Complex.norm_exp_ofReal_mul_I _
          rw [← sub_mul, norm_mul, hn, mul_one]; exact hw k hk
      _ = ((M : ℝ) + 1) * δ := by simp
  have h2 := expSum_polyweight_eval E M l S ε β Q hM hadm
  exact (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans (add_le_add h1 h2)

end ThreeTen
end DirichletDivisor
