import DirichletDivisor.FrequencyLocalized.MomCoeffSize
import DirichletDivisor.FrequencyLocalized.QuadErrAff
import DirichletDivisor.FrequencyLocalized.QuadQAmpValue

/-!
# Coefficient bounds for monotone affine ledgers

`CMono f E EA` says `f` is nondecreasing from `f 0 0` and grows at most linearly:
`f 0 0 ≤ f e eA ≤ f 0 0 + e E + eA EA` for `e, eA ≥ 0`.  It is closed under sums and nonnegative
scalar multiples, and holds for the moment error `xmomentErr` with the coefficients of
`xmomentErr_coeffs`.  At `(e, eA) = (1, 0)` and `(0, 1)` it bounds the affine coefficients that
define `remParEps`, `remParEpsA`.
-/

namespace DirichletDivisor
namespace ThreeTen

def CMono (f : ℝ → ℝ → ℝ) (E EA : ℝ) : Prop :=
  ∀ e eA, 0 ≤ e → 0 ≤ eA → f 0 0 ≤ f e eA ∧ f e eA ≤ f 0 0 + e * E + eA * EA

theorem CMono.const (a : ℝ) : CMono (fun _ _ => a) 0 0 := fun e eA _ _ => by simp

theorem CMono.add {f g : ℝ → ℝ → ℝ} {E EA E' EA' : ℝ} (hf : CMono f E EA) (hg : CMono g E' EA') :
    CMono (fun a b => f a b + g a b) (E + E') (EA + EA') := by
  intro e eA he heA
  obtain ⟨f1, f2⟩ := hf e eA he heA
  obtain ⟨g1, g2⟩ := hg e eA he heA
  simp only
  constructor <;> nlinarith

theorem CMono.mul_left {f : ℝ → ℝ → ℝ} {E EA : ℝ} (hf : CMono f E EA) {c : ℝ} (hc : 0 ≤ c) :
    CMono (fun a b => c * f a b) (c * E) (c * EA) := by
  intro e eA he heA
  obtain ⟨f1, f2⟩ := hf e eA he heA
  simp only
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left f1 hc, mul_le_mul_of_nonneg_left f2 hc]

theorem CMono.sum {ι : Type*} (s : Finset ι) {f : ι → ℝ → ℝ → ℝ} {E EA : ι → ℝ}
    (hf : ∀ i ∈ s, CMono (f i) (E i) (EA i)) :
    CMono (fun a b => ∑ i ∈ s, f i a b) (∑ i ∈ s, E i) (∑ i ∈ s, EA i) := by
  classical
  induction s using Finset.induction_on with
  | empty => intro e eA _ _; simp
  | insert x s hx ih =>
    have h1 := (hf x (Finset.mem_insert_self _ _)).add
      (ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)))
    simpa [Finset.sum_insert hx] using h1

theorem CMono.coeff_one_zero {f : ℝ → ℝ → ℝ} {E EA : ℝ} (hf : CMono f E EA) :
    |f 1 0 - f 0 0| ≤ E := by
  obtain ⟨h1, h2⟩ := hf 1 0 zero_le_one le_rfl
  rw [abs_of_nonneg (by linarith)]
  linarith

theorem CMono.coeff_zero_one {f : ℝ → ℝ → ℝ} {E EA : ℝ} (hf : CMono f E EA) :
    |f 0 1 - f 0 0| ≤ EA := by
  obtain ⟨h1, h2⟩ := hf 0 1 le_rfl zero_le_one
  rw [abs_of_nonneg (by linarith)]
  linarith

theorem CMono.mono_bound {f : ℝ → ℝ → ℝ} {E EA E' EA' : ℝ} (hf : CMono f E EA) (h1 : E ≤ E')
    (h2 : EA ≤ EA') : CMono f E' EA' := by
  intro e eA he heA
  obtain ⟨a, b⟩ := hf e eA he heA
  refine ⟨a, b.trans ?_⟩
  nlinarith [mul_le_mul_of_nonneg_left h1 he, mul_le_mul_of_nonneg_left h2 heA]

theorem xmomentErr_cmono (η α β θ c K w : ℝ) (j r : ℕ) (hβ : 0 < β) (W : ℝ) (hW : 1 ≤ W)
    (hw : |w| ≤ W) (a k : ℝ) (ha : (|α| + |θ|) / (2 * β) = a) (hk : 1 / (4 * Real.pi * β) = k) :
    CMono (fun e eA => xmomentErr η α β θ c K w eA j r (fun _ => e))
      ((a + 1) * (a + k * r + 1) ^ r) ((k * W ^ r + k) * (a + k * r + 1) ^ r) := by
  obtain ⟨Ce, CA, hCe, hCA, heq, hbe, hbA⟩ := xmomentErr_coeffs η α β θ c K w j r hβ W hW hw
  rw [ha, hk] at hbe hbA
  intro e eA he heA
  show xmomentErr η α β θ c K w 0 j r (fun _ => (0 : ℝ)) ≤ xmomentErr η α β θ c K w eA j r (fun _ => e) ∧
    xmomentErr η α β θ c K w eA j r (fun _ => e) ≤ xmomentErr η α β θ c K w 0 j r (fun _ => (0 : ℝ)) +
      e * ((a + 1) * (a + k * r + 1) ^ r) + eA * ((k * W ^ r + k) * (a + k * r + 1) ^ r)
  rw [heq e eA, heq 0 0]
  simp only [mul_zero, add_zero]
  refine ⟨by positivity, ?_⟩
  nlinarith [mul_le_mul_of_nonneg_left hbe he, mul_le_mul_of_nonneg_left hbA heA]

theorem xmomentShiftErr_cmono (η α β c K xa xb : ℝ) (j r R m : ℕ) (hβ : 0 < β) (W : ℝ) (hW : 1 ≤ W)
    (hw : |xb - xa| ≤ W) (a k : ℝ) (ha : (|α - 2 * β * xa| + |(-1 : ℝ)|) / (2 * β) = a)
    (hk : 1 / (4 * Real.pi * β) = k) :
    CMono (fun e eA => xmomentShiftErr η α β c K xa xb e eA j r R m)
      ((a + 1) * (a + k * r + 1) ^ r) ((k * W ^ r + k) * (a + k * r + 1) ^ r) := by
  unfold xmomentShiftErr
  exact xmomentErr_cmono _ _ β (-1) c K (xb - xa) j r hβ W hW hw a k ha hk

theorem xmomentReflErr_cmono (η α β c K xa xb : ℝ) (j r R m : ℕ) (hβ : 0 < β) (W : ℝ) (hW : 1 ≤ W)
    (hw : |xb - xa| ≤ W) (a k : ℝ) (ha : (|2 * β * xb - α| + |(-1 : ℝ)|) / (2 * β) = a)
    (hk : 1 / (4 * Real.pi * β) = k) :
    CMono (fun e eA => xmomentReflErr η α β c K xa xb e eA j r R m)
      ((a + 1) * (a + k * r + 1) ^ r) ((k * W ^ r + k) * (a + k * r + 1) ^ r) := by
  unfold xmomentReflErr
  exact xmomentErr_cmono _ _ β (-1) c K (xb - xa) j r hβ W hW hw a k ha hk

theorem qampErr_cmono (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb η : ℝ) (j R m : ℕ) (E EA : ℝ)
    (h1 : q2 + a2 < 0 → CMono (fun e eA => xmomentShiftErr 0 (q1 + a1) (-(q2 + a2)) c K xa xb e eA j 0 R m) E EA)
    (h2 : 0 < q2 + a2 → CMono (fun e eA => xmomentReflErr 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb e eA j 0 R m) E EA)
    (h3 : ¬ q2 + a2 < 0 → ¬ 0 < q2 + a2 →
      CMono (fun e eA => xmomentShiftErr 0 (q1 + a1) (-(-η)) c K xa xb e eA j 0 R m) E EA) :
    CMono (fun e eA => qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb e eA η j R m) (‖lam‖ * E) (‖lam‖ * EA) := by
  have hn : 0 ≤ ‖lam‖ := norm_nonneg _
  unfold qampErr
  by_cases c1 : q2 + a2 < 0
  · simp only [c1, if_true]
    exact (h1 c1).mul_left hn
  · simp only [c1, if_false]
    by_cases c2 : 0 < q2 + a2
    · simp only [c2, if_true]
      exact (h2 c2).mul_left hn
    · simp only [c2, if_false]
      have := ((h3 c1 c2).add (CMono.const (K ^ j * K * ((xb - xa) * (1 * (2 * Real.pi * (|0 - -η| * (|xa| + |xb|) ^ 2))))))).mul_left hn
      simpa using this

/-- The common shape of every window error: `g·Σ_k A_k X_k + Σ_i Q_i + const`. -/
theorem CMono.window_shape {N b : ℕ} (g C : ℝ) (hg : 0 ≤ g) (A : ℕ → ℝ) (hA : ∀ k, 0 ≤ A k)
    (X Q : ℕ → ℝ → ℝ → ℝ) (Ex EAx Eq EAq : ℕ → ℝ)
    (hX : ∀ k ∈ Finset.range N, CMono (X k) (Ex k) (EAx k))
    (hQ : ∀ i ∈ Finset.range b, CMono (Q i) (Eq i) (EAq i)) :
    CMono (fun e eA => g * (∑ k ∈ Finset.range N, A k * X k e eA) + ∑ i ∈ Finset.range b, Q i e eA + C)
      (g * ∑ k ∈ Finset.range N, A k * Ex k + ∑ i ∈ Finset.range b, Eq i)
      (g * ∑ k ∈ Finset.range N, A k * EAx k + ∑ i ∈ Finset.range b, EAq i) := by
  have h1 := CMono.sum (Finset.range N) (fun k hk => (hX k hk).mul_left (hA k))
  have h2 := (h1.mul_left hg).add (CMono.sum (Finset.range b) hQ)
  have h3 := h2.add (CMono.const C)
  simp only [add_zero, ← Finset.mul_sum] at h3 ⊢
  simpa [Finset.mul_sum] using h3

theorem CMono.congr {f g : ℝ → ℝ → ℝ} {E EA : ℝ} (hf : CMono f E EA) (h : ∀ e eA, f e eA = g e eA) :
    CMono g E EA := by
  intro e eA he heA
  have := hf e eA he heA
  rw [h 0 0] at this
  rw [← h e eA]; exact this

/-- Bit size of the moment ledger coefficients: with `a, k, W ≤ 2^p` (and `r ≤ 2^p`),
`(a+1)(a+kr+1)^r ≤ 2^{(2p+2)(r+1)}` and `(kW^r+k)(a+kr+1)^r ≤ 2^{(2p+2)(r+1)+p r+1}`. -/
theorem moment_coeff_bits (a k W : ℝ) (p r : ℕ) (ha0 : 0 ≤ a) (hk0 : 0 ≤ k) (hW : 1 ≤ W)
    (ha : a ≤ 2 ^ p) (hk : k ≤ 2 ^ p) (hW2 : W ≤ 2 ^ p) (hr : r ≤ 2 ^ p) :
    (a + 1) * (a + k * r + 1) ^ r ≤ 2 ^ ((2 * p + 2) * (r + 1)) ∧
    (k * W ^ r + k) * (a + k * r + 1) ^ r ≤ 2 ^ ((2 * p + 2) * (r + 1) + p * r + 1) := by
  have h2 : (1 : ℝ) ≤ 2 ^ p := one_le_pow₀ (by norm_num)
  have hkr : k * r ≤ 2 ^ p * 2 ^ p := by
    have : (r : ℝ) ≤ 2 ^ p := by exact_mod_cast hr
    exact mul_le_mul hk this (by positivity) (by positivity)
  have hB : a + k * r + 1 ≤ 2 ^ (2 * p + 2) := by
    have : (2 : ℝ) ^ (2 * p + 2) = 4 * (2 ^ p * 2 ^ p) := by rw [pow_add, two_mul, pow_add]; ring
    rw [this]; nlinarith
  have hB0 : 0 ≤ a + k * r + 1 := by positivity
  have hBr : (a + k * r + 1) ^ r ≤ 2 ^ ((2 * p + 2) * r) := by
    rw [pow_mul]; exact pow_le_pow_left₀ hB0 hB r
  have hA : a + 1 ≤ 2 ^ (p + 1) := by rw [pow_succ]; linarith
  constructor
  · calc (a + 1) * (a + k * r + 1) ^ r ≤ 2 ^ (p + 1) * 2 ^ ((2 * p + 2) * r) :=
          mul_le_mul hA hBr (by positivity) (by positivity)
      _ = 2 ^ (p + 1 + (2 * p + 2) * r) := (pow_add _ _ _).symm
      _ ≤ 2 ^ ((2 * p + 2) * (r + 1)) := pow_le_pow_right₀ (by norm_num) (by nlinarith)
  · have hWr : W ^ r ≤ 2 ^ (p * r) := by rw [pow_mul]; exact pow_le_pow_left₀ (by linarith) hW2 r
    have hk1 : k * W ^ r + k ≤ 2 ^ (p * r + p + 1) := by
      have : k * W ^ r ≤ 2 ^ p * 2 ^ (p * r) := mul_le_mul hk hWr (by positivity) (by positivity)
      have h3 : (2 : ℝ) ^ (p * r + p + 1) = 2 * (2 ^ p * 2 ^ (p * r)) := by
        rw [pow_succ, pow_add]; ring
      have h4 : (1 : ℝ) ≤ 2 ^ (p * r) := one_le_pow₀ (by norm_num)
      nlinarith
    calc (k * W ^ r + k) * (a + k * r + 1) ^ r ≤ 2 ^ (p * r + p + 1) * 2 ^ ((2 * p + 2) * r) :=
          mul_le_mul hk1 hBr (by positivity) (by positivity)
      _ = 2 ^ (p * r + p + 1 + (2 * p + 2) * r) := (pow_add _ _ _).symm
      _ ≤ 2 ^ ((2 * p + 2) * (r + 1) + p * r + 1) := pow_le_pow_right₀ (by norm_num) (by nlinarith)

end ThreeTen
end DirichletDivisor
