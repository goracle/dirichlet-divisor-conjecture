import DirichletDivisor.FrequencyLocalized.QuadXMomentExplicit
import DirichletDivisor.FrequencyLocalized.QuadXMomentValue

/-!
# Size of the moment polynomials `momAP`, `momCP`

`Ln n p` is the `ℓ¹` norm of the first `n` coefficients.  The moment recursion
`m_{r+2} = linP u v · m_{r+1} + t_r + (r+1)κ · m_r` gives `Ln n (m_r) ≤ cc · B^r`.
-/

open Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- The `ℓ¹` norm of the first `n` coefficients. -/
noncomputable def Ln (n : ℕ) (p : Polynomial ℂ) : ℝ := ∑ i ∈ Finset.range n, ‖p.coeff i‖

theorem Ln_nonneg (n : ℕ) (p : Polynomial ℂ) : 0 ≤ Ln n p :=
  Finset.sum_nonneg (fun _ _ => norm_nonneg _)

theorem Ln_add (n : ℕ) (p q : Polynomial ℂ) : Ln n (p + q) ≤ Ln n p + Ln n q := by
  unfold Ln
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum (fun i _ => by rw [coeff_add]; exact norm_add_le _ _)

theorem Ln_Cmul (n : ℕ) (c : ℂ) (p : Polynomial ℂ) : Ln n (C c * p) = ‖c‖ * Ln n p := by
  unfold Ln
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun i _ => by rw [coeff_C_mul, norm_mul])

theorem Ln_Xmul (n : ℕ) (p : Polynomial ℂ) : Ln n (X * p) ≤ Ln n p := by
  unfold Ln
  rcases n with _ | n
  · simp
  · rw [Finset.sum_range_succ']
    simp only [coeff_X_mul, coeff_X_mul_zero, norm_zero, add_zero]
    have : ∑ i ∈ Finset.range n, ‖p.coeff i‖ ≤ ∑ i ∈ Finset.range (n + 1), ‖p.coeff i‖ :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 (by omega))
        (fun _ _ _ => norm_nonneg _)
    exact this

theorem Ln_C_le (n : ℕ) (c : ℂ) : Ln n (C c) ≤ ‖c‖ := by
  unfold Ln
  rcases n with _ | n
  · simp
  · rw [Finset.sum_range_succ']
    simp [coeff_C]

theorem Ln_linP_mul (n : ℕ) (u v : ℂ) (m : Polynomial ℂ) :
    Ln n (linP u v * m) ≤ (‖u‖ + ‖v‖) * Ln n m := by
  unfold linP
  have e : (C u + C v * X) * m = C u * m + C v * (X * m) := by ring
  rw [e]
  refine (Ln_add _ _ _).trans ?_
  rw [Ln_Cmul, Ln_Cmul]
  have := Ln_Xmul n m
  have h2 : ‖v‖ * Ln n (X * m) ≤ ‖v‖ * Ln n m := mul_le_mul_of_nonneg_left this (norm_nonneg _)
  linarith

theorem Ln_momP_le (n : ℕ) (u v κ : ℂ) (c0 c1 : Polynomial ℂ) (t : ℕ → Polynomial ℂ)
    (a k cc R : ℝ) (hu : ‖u‖ + ‖v‖ ≤ a) (hκ : ‖κ‖ ≤ k) (ha : 0 ≤ a) (hk : 0 ≤ k) (hcc : 0 ≤ cc)
    (hc0 : Ln n c0 ≤ cc) (hc1 : Ln n c1 ≤ cc) (RN : ℕ) (hR : (RN : ℝ) = R)
    (ht : ∀ i, i < RN → Ln n (t i) ≤ cc) :
    ∀ r : ℕ, r ≤ RN → Ln n (momP (linP u v) κ c0 c1 t r) ≤ cc * (a + k * R + 1) ^ r ∧
      Ln n (momP (linP u v) κ c0 c1 t (r + 1)) ≤ cc * (a + k * R + 1) ^ (r + 1) := by
  set B := a + k * R + 1 with hB
  have hR0 : 0 ≤ R := by rw [← hR]; exact Nat.cast_nonneg _
  have hB1 : 1 ≤ B := by nlinarith [mul_nonneg hk hR0]
  intro r
  induction r with
  | zero =>
    intro _
    refine ⟨by simpa [momP] using hc0, by simpa [momP, pow_one] using (hc1.trans (by nlinarith : cc ≤ cc * B))⟩
  | succ r ih =>
    intro hr
    obtain ⟨h1, h2⟩ := ih (by omega)
    refine ⟨h2, ?_⟩
    show Ln n (momP (linP u v) κ c0 c1 t (r + 2)) ≤ cc * B ^ (r + 2)
    simp only [momP]
    have hBr : 1 ≤ B ^ r := one_le_pow₀ hB1
    have hBr1 : 1 ≤ B ^ (r + 1) := one_le_pow₀ hB1
    have step1 := Ln_add n (linP u v * momP (linP u v) κ c0 c1 t (r + 1) + t r)
      (C (((r + 1 : ℕ) : ℂ) * κ) * momP (linP u v) κ c0 c1 t r)
    have step2 := Ln_add n (linP u v * momP (linP u v) κ c0 c1 t (r + 1)) (t r)
    have step3 := Ln_linP_mul n u v (momP (linP u v) κ c0 c1 t (r + 1))
    have step4 := Ln_Cmul n (((r + 1 : ℕ) : ℂ) * κ) (momP (linP u v) κ c0 c1 t r)
    have hn : ‖((r + 1 : ℕ) : ℂ) * κ‖ ≤ (r + 1) * k := by
      rw [norm_mul]
      have : ‖((r + 1 : ℕ) : ℂ)‖ = (r + 1 : ℝ) := by
        rw [Complex.norm_natCast]; push_cast; ring
      rw [this]
      exact mul_le_mul_of_nonneg_left hκ (by positivity)
    have hLr := Ln_nonneg n (momP (linP u v) κ c0 c1 t r)
    have hLr1 := Ln_nonneg n (momP (linP u v) κ c0 c1 t (r + 1))
    have b1 : (‖u‖ + ‖v‖) * Ln n (momP (linP u v) κ c0 c1 t (r + 1)) ≤ a * (cc * B ^ (r + 1)) :=
      mul_le_mul hu h2 hLr1 ha
    have b2 : ‖((r + 1 : ℕ) : ℂ) * κ‖ * Ln n (momP (linP u v) κ c0 c1 t r) ≤
        ((r + 1) * k) * (cc * B ^ r) :=
      mul_le_mul hn h1 hLr (by positivity)
    have hr' : ((r + 1 : ℕ) : ℝ) ≤ R := by rw [← hR]; exact_mod_cast hr
    have hrk : ((r : ℝ) + 1) * k ≤ R * k := by
      have : (r : ℝ) + 1 ≤ R := by exact_mod_cast hr'
      exact mul_le_mul_of_nonneg_right this hk
    have key : cc * B ^ (r + 2) = cc * (a + k * R + 1) * B ^ (r + 1) := by
      rw [pow_succ _ (r + 1)]; ring
    have h3 : (r + 1 : ℝ) * k * (cc * B ^ r) ≤ cc * (k * R) * B ^ (r + 1) := by
      have : B ^ r ≤ B ^ (r + 1) := pow_le_pow_right₀ hB1 (by omega)
      calc (r + 1 : ℝ) * k * (cc * B ^ r) = ((r + 1 : ℝ) * k) * cc * B ^ r := by ring
        _ ≤ (R * k) * cc * B ^ (r + 1) := by
            apply mul_le_mul (mul_le_mul_of_nonneg_right hrk hcc) this (by positivity) (by positivity)
        _ = _ := by ring
    have h4 : cc ≤ cc * B ^ (r + 1) := by nlinarith
    have := ht r (by omega)
    nlinarith

theorem Ln_one_le (n : ℕ) : Ln n (1 : Polynomial ℂ) ≤ 1 := by
  have := Ln_C_le n (1 : ℂ)
  simpa using this

theorem Ln_linP_le (n : ℕ) (u v : ℂ) : Ln n (linP u v) ≤ ‖u‖ + ‖v‖ := by
  unfold linP
  refine (Ln_add _ _ _).trans ?_
  rw [Ln_Cmul]
  have h1 := Ln_C_le n u
  have h2 : Ln n (X : Polynomial ℂ) ≤ 1 := by
    have := Ln_Xmul n 1
    rw [mul_one] at this
    exact this.trans (Ln_one_le n)
  have h3 : ‖v‖ * Ln n (X : Polynomial ℂ) ≤ ‖v‖ * 1 := mul_le_mul_of_nonneg_left h2 (norm_nonneg _)
  linarith

theorem Ln_momAP_le (n : ℕ) (u v κ : ℂ) (a k : ℝ) (hu : ‖u‖ + ‖v‖ ≤ a) (hκ : ‖κ‖ ≤ k)
    (ha : 0 ≤ a) (hk : 0 ≤ k) (r : ℕ) :
    Ln n (momAP u v κ r) ≤ (a + 1) * (a + k * r + 1) ^ r := by
  unfold momAP
  have h := Ln_momP_le n u v κ 1 (linP u v) (fun _ => 0) a k (a + 1) r hu hκ ha hk (by linarith)
    ((Ln_one_le n).trans (by linarith)) ((Ln_linP_le n u v).trans (by linarith))
    r rfl (fun i _ => by simp [Ln]; linarith) r le_rfl
  exact h.1

theorem Ln_momCP_le (n : ℕ) (u v κ w : ℂ) (a k W : ℝ) (hu : ‖u‖ + ‖v‖ ≤ a) (hκ : ‖κ‖ ≤ k)
    (hw : ‖w‖ ≤ W) (ha : 0 ≤ a) (hk : 0 ≤ k) (hW : 1 ≤ W) (r : ℕ) :
    Ln n (momCP u v κ w r) ≤ (k * W ^ r) * (a + k * r + 1) ^ r := by
  unfold momCP
  have hW0 : 0 ≤ W := by linarith
  have hWr : ∀ i : ℕ, i < r → ‖w‖ ^ (i + 1) ≤ W ^ r := fun i hi =>
    calc ‖w‖ ^ (i + 1) ≤ W ^ (i + 1) := pow_le_pow_left₀ (norm_nonneg _) hw _
      _ ≤ W ^ r := pow_le_pow_right₀ hW (by omega)
  have h := Ln_momP_le n u v κ 0 (C (-κ)) (fun i => C (-κ * w ^ (i + 1))) a k (k * W ^ r) r hu hκ ha hk
    (by positivity) (by simp [Ln]; positivity)
    ((Ln_C_le n (-κ)).trans (by rw [norm_neg]; nlinarith [pow_le_pow_right₀ hW (Nat.zero_le r)]))
    r rfl (fun i hi => (Ln_C_le n _).trans (by
      rw [norm_mul, norm_neg, norm_pow]
      exact mul_le_mul hκ (hWr i hi) (by positivity) hk)) r le_rfl
  exact h.1

theorem Ln_momDP_le (n : ℕ) (u v κ : ℂ) (a k : ℝ) (hu : ‖u‖ + ‖v‖ ≤ a) (hκ : ‖κ‖ ≤ k)
    (ha : 0 ≤ a) (hk : 0 ≤ k) (r : ℕ) :
    Ln n (momDP u v κ r) ≤ k * (a + k * r + 1) ^ r := by
  unfold momDP
  have h := Ln_momP_le n u v κ 0 (C κ) (fun _ => 0) a k k r hu hκ ha hk hk (by simp [Ln]; exact hk)
    ((Ln_C_le n κ).trans hκ) r rfl (fun i _ => by simpa [Ln] using hk) r le_rfl
  exact h.1

/-- Coefficients of the x-moment error ledger: `xmomentErr = Cε · ε + CA · εA`, with sizes bounded
by `(a+1)(a+kr+1)^r` and `(k W^r + k)(a+kr+1)^r`, `a = (|α|+|θ|)/(2β)`, `k = 1/(4πβ)`. -/
theorem xmomentErr_coeffs (η α β θ c K w : ℝ) (j r : ℕ) (hβ : 0 < β) (W : ℝ) (hW : 1 ≤ W)
    (hw : |w| ≤ W) :
    ∃ Ce CA : ℝ, 0 ≤ Ce ∧ 0 ≤ CA ∧
      (∀ e eA, xmomentErr η α β θ c K w eA j r (fun _ => e) = Ce * e + CA * eA) ∧
      Ce ≤ ((|α| + |θ|) / (2 * β) + 1) * ((|α| + |θ|) / (2 * β) + 1 / (4 * Real.pi * β) * r + 1) ^ r ∧
      CA ≤ (1 / (4 * Real.pi * β) * W ^ r + 1 / (4 * Real.pi * β)) *
        ((|α| + |θ|) / (2 * β) + 1 / (4 * Real.pi * β) * r + 1) ^ r := by
  set u : ℂ := (α : ℂ) / (2 * (β : ℂ)) with hu
  set v : ℂ := (-(θ : ℂ)) / (2 * (β : ℂ)) with hv
  set κ : ℂ := 1 / (4 * (Real.pi : ℂ) * Complex.I * (β : ℂ)) with hκ
  set a : ℝ := (|α| + |θ|) / (2 * β) with ha
  set k : ℝ := 1 / (4 * Real.pi * β) with hk
  have hpi := Real.pi_pos
  have ha0 : 0 ≤ a := by positivity
  have hk0 : 0 ≤ k := by positivity
  have hnu : ‖u‖ + ‖v‖ ≤ a := by
    rw [hu, hv, norm_div, norm_div, norm_neg, Complex.norm_real, Complex.norm_real]
    have h2 : ‖(2 * (β : ℂ))‖ = 2 * β := by
      rw [norm_mul]; simp [abs_of_pos hβ]
    rw [h2, Real.norm_eq_abs, Real.norm_eq_abs, ha, add_div]
  have hnκ : ‖κ‖ ≤ k := by
    rw [hκ, norm_div, norm_one]
    have : ‖(4 * (Real.pi : ℂ) * Complex.I * (β : ℂ))‖ = 4 * Real.pi * β := by
      simp [norm_mul, abs_of_pos hpi, abs_of_pos hβ]
    rw [this]
  have hnw : ‖(w : ℂ)‖ ≤ W := by rw [Complex.norm_real, Real.norm_eq_abs]; exact hw
  refine ⟨∑ i ∈ Finset.range (r + 1), ‖(momAP u v κ r).coeff i‖,
    (∑ i ∈ Finset.range (r + 1), ‖(momCP u v κ (w : ℂ) r).coeff i‖) +
      ∑ i ∈ Finset.range (r + 1), ‖(momDP u v κ r).coeff i‖,
    Finset.sum_nonneg (fun _ _ => norm_nonneg _),
    add_nonneg (Finset.sum_nonneg (fun _ _ => norm_nonneg _)) (Finset.sum_nonneg (fun _ _ => norm_nonneg _)),
    ?_, ?_, ?_⟩
  · intro e eA
    unfold xmomentErr
    simp only [← Finset.sum_mul]
    ring
  · exact Ln_momAP_le (r + 1) u v κ a k hnu hnκ ha0 hk0 r
  · have h1 := Ln_momCP_le (r + 1) u v κ (w : ℂ) a k W hnu hnκ hnw ha0 hk0 hW r
    have h2 := Ln_momDP_le (r + 1) u v κ a k hnu hnκ ha0 hk0 r
    show Ln (r + 1) (momCP u v κ (w : ℂ) r) + Ln (r + 1) (momDP u v κ r) ≤ _
    nlinarith

end ThreeTen
end DirichletDivisor
