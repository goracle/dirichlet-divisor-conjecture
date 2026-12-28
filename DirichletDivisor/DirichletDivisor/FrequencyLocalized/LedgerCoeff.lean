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

/-- Parameter sizes at a moment call: `β > 0`, `1/β ≤ 2^p`, `β, |α|, |xa|, |xb| ≤ 2^p`. -/
structure MomSize (p : ℕ) (α β xa xb : ℝ) : Prop where
  pos : 0 < β
  inv : 1 / β ≤ 2 ^ p
  beta : β ≤ 2 ^ p
  alpha : |α| ≤ 2 ^ p
  xa_le : |xa| ≤ 2 ^ p
  xb_le : |xb| ≤ 2 ^ p

/-- The three derived sizes `a, k, W ≤ 2^(2p+3)` for the moment ledger of a shift call. -/
theorem MomSize.shift_sizes {p : ℕ} {α β xa xb : ℝ} (h : MomSize p α β xa xb) :
    (|α - 2 * β * xa| + |(-1 : ℝ)|) / (2 * β) ≤ 2 ^ (3 * p + 3) ∧
    1 / (4 * Real.pi * β) ≤ 2 ^ (3 * p + 3) ∧ |xb - xa| ≤ 2 ^ (3 * p + 3) := by
  have hp := Real.pi_gt_three
  have h2 : (1 : ℝ) ≤ 2 ^ p := one_le_pow₀ (by norm_num)
  have hβ := h.pos
  have e8 : (2 : ℝ) ^ (3 * p + 3) = 8 * (2 ^ p * 2 ^ p * 2 ^ p) := by
    rw [show 3 * p + 3 = (p + p + p) + 3 by ring, pow_add, pow_add, pow_add]; norm_num; ring
  have hnum : |α - 2 * β * xa| + |(-1 : ℝ)| ≤ 4 * (2 ^ p * 2 ^ p) := by
    have h1 : |α - 2 * β * xa| ≤ |α| + 2 * β * |xa| := by
      calc _ ≤ |α| + |2 * β * xa| := abs_sub _ _
        _ = _ := by rw [abs_mul, abs_mul, abs_of_pos hβ]; norm_num
    have h3 : β * |xa| ≤ 2 ^ p * 2 ^ p := mul_le_mul h.beta h.xa_le (abs_nonneg _) (by positivity)
    have := h.alpha
    simp only [abs_neg, abs_one]
    nlinarith
  refine ⟨?_, ?_, ?_⟩
  · rw [div_le_iff₀ (by positivity), e8]
    have hinv : 1 ≤ 2 ^ p * β := by
      have := h.inv; rw [div_le_iff₀ hβ] at this; linarith
    nlinarith [mul_pos hβ hβ]
  · have : 1 / (4 * Real.pi * β) ≤ 1 / β := by
      apply one_div_le_one_div_of_le hβ; nlinarith
    refine this.trans (h.inv.trans ?_)
    exact pow_le_pow_right₀ (by norm_num) (by omega)
  · have : |xb - xa| ≤ 2 ^ p + 2 ^ p := (abs_sub _ _).trans (add_le_add h.xb_le h.xa_le)
    refine this.trans ?_
    calc (2 : ℝ) ^ p + 2 ^ p = 2 ^ (p + 1) := by rw [pow_succ]; ring
      _ ≤ _ := pow_le_pow_right₀ (by norm_num) (by omega)

theorem MomSize.refl_sizes {p : ℕ} {α β xa xb : ℝ} (h : MomSize p α β xa xb) :
    (|2 * β * xb - α| + |(-1 : ℝ)|) / (2 * β) ≤ 2 ^ (3 * p + 3) := by
  have h2 : (1 : ℝ) ≤ 2 ^ p := one_le_pow₀ (by norm_num)
  have hβ := h.pos
  have e8 : (2 : ℝ) ^ (3 * p + 3) = 8 * (2 ^ p * 2 ^ p * 2 ^ p) := by
    rw [show 3 * p + 3 = (p + p + p) + 3 by ring, pow_add, pow_add, pow_add]; norm_num; ring
  have h1 : |2 * β * xb - α| ≤ 2 * β * |xb| + |α| := by
    calc _ ≤ |2 * β * xb| + |α| := abs_sub _ _
      _ = _ := by rw [abs_mul, abs_mul, abs_of_pos hβ]; norm_num
  have h3 : β * |xb| ≤ 2 ^ p * 2 ^ p := mul_le_mul h.beta h.xb_le (abs_nonneg _) (by positivity)
  have hnum : |2 * β * xb - α| + |(-1 : ℝ)| ≤ 4 * (2 ^ p * 2 ^ p) := by
    have := h.alpha
    simp only [abs_neg, abs_one]
    nlinarith
  rw [div_le_iff₀ (by positivity), e8]
  have hinv : 1 ≤ 2 ^ p * β := by
    have := h.inv; rw [div_le_iff₀ hβ] at this; linarith
  nlinarith [mul_pos hβ hβ]

theorem xmomentShiftErr_leaf (η α β c K xa xb : ℝ) (j r R m p : ℕ) (h : MomSize p α β xa xb)
    (hr : r ≤ 2 ^ (3 * p + 3)) :
    ∃ E EA : ℝ, E ≤ 2 ^ ((2 * (3 * p + 3) + 2) * (r + 1) + (3 * p + 3) * r + 1) ∧
      EA ≤ 2 ^ ((2 * (3 * p + 3) + 2) * (r + 1) + (3 * p + 3) * r + 1) ∧
      CMono (fun e eA => xmomentShiftErr η α β c K xa xb e eA j r R m) E EA := by
  obtain ⟨ha, hk, hW⟩ := h.shift_sizes
  set P := 3 * p + 3
  have hβ := h.pos
  have hp := Real.pi_pos
  have ha0 : 0 ≤ (|α - 2 * β * xa| + |(-1 : ℝ)|) / (2 * β) := by positivity
  have hk0 : 0 ≤ 1 / (4 * Real.pi * β) := by positivity
  have hW1 : (1 : ℝ) ≤ 2 ^ P := one_le_pow₀ (by norm_num)
  obtain ⟨b1, b2⟩ := moment_coeff_bits _ _ (2 ^ P) P r ha0 hk0 hW1 ha hk le_rfl hr
  exact ⟨_, _, b1.trans (pow_le_pow_right₀ (by norm_num) (by omega)), b2, xmomentShiftErr_cmono η α β c K xa xb j r R m hβ (2 ^ P) hW1 hW _ _ rfl rfl⟩

theorem xmomentReflErr_leaf (η α β c K xa xb : ℝ) (j r R m p : ℕ) (h : MomSize p α β xa xb)
    (hr : r ≤ 2 ^ (3 * p + 3)) :
    ∃ E EA : ℝ, E ≤ 2 ^ ((2 * (3 * p + 3) + 2) * (r + 1) + (3 * p + 3) * r + 1) ∧
      EA ≤ 2 ^ ((2 * (3 * p + 3) + 2) * (r + 1) + (3 * p + 3) * r + 1) ∧
      CMono (fun e eA => xmomentReflErr η α β c K xa xb e eA j r R m) E EA := by
  obtain ⟨_, hk, hW⟩ := h.shift_sizes
  have ha := h.refl_sizes
  set P := 3 * p + 3
  have hβ := h.pos
  have hp := Real.pi_pos
  have ha0 : 0 ≤ (|2 * β * xb - α| + |(-1 : ℝ)|) / (2 * β) := by positivity
  have hk0 : 0 ≤ 1 / (4 * Real.pi * β) := by positivity
  have hW1 : (1 : ℝ) ≤ 2 ^ P := one_le_pow₀ (by norm_num)
  obtain ⟨b1, b2⟩ := moment_coeff_bits _ _ (2 ^ P) P r ha0 hk0 hW1 ha hk le_rfl hr
  exact ⟨_, _, b1.trans (pow_le_pow_right₀ (by norm_num) (by omega)), b2,
    xmomentReflErr_cmono η α β c K xa xb j r R m hβ (2 ^ P) hW1 hW _ _ rfl rfl⟩

theorem qampErr_leaf (lam : ℂ) (a0 a1 a2 q0 q1 q2 c K xa xb η : ℝ) (j R m p cl : ℕ) (hlam : ‖lam‖ ≤ 2 ^ cl)
    (h1 : q2 + a2 < 0 → MomSize p (q1 + a1) (-(q2 + a2)) xa xb)
    (h2 : 0 < q2 + a2 → MomSize p (-(q1 + a1)) (q2 + a2) xa xb)
    (h3 : ¬ q2 + a2 < 0 → ¬ 0 < q2 + a2 → MomSize p (q1 + a1) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cl + (2 * (3 * p + 3) + 3)) ∧ EA ≤ 2 ^ (cl + (2 * (3 * p + 3) + 3)) ∧
      CMono (fun e eA => qampErr lam a0 a1 a2 q0 q1 q2 c K xa xb e eA η j R m) E EA := by
  set Eb : ℝ := 2 ^ (2 * (3 * p + 3) + 3) with hEb
  have hm : ∀ (E : ℝ), E ≤ 2 ^ ((2 * (3 * p + 3) + 2) * (0 + 1) + (3 * p + 3) * 0 + 1) → E ≤ Eb :=
    fun E hE => hE.trans (pow_le_pow_right₀ (by norm_num) (by omega))
  have L1 : q2 + a2 < 0 → CMono (fun e eA => xmomentShiftErr 0 (q1 + a1) (-(q2 + a2)) c K xa xb e eA j 0 R m) Eb Eb :=
    fun hq => by
      obtain ⟨E, EA, hE, hEA, hc⟩ := xmomentShiftErr_leaf 0 (q1 + a1) (-(q2 + a2)) c K xa xb j 0 R m p (h1 hq) (Nat.zero_le _)
      exact hc.mono_bound (hm E hE) (hm EA hEA)
  have L2 : 0 < q2 + a2 → CMono (fun e eA => xmomentReflErr 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb e eA j 0 R m) Eb Eb :=
    fun hq => by
      obtain ⟨E, EA, hE, hEA, hc⟩ := xmomentReflErr_leaf 0 (-(q1 + a1)) (q2 + a2) (-c) K xa xb j 0 R m p (h2 hq) (Nat.zero_le _)
      exact hc.mono_bound (hm E hE) (hm EA hEA)
  have L3 : ¬ q2 + a2 < 0 → ¬ 0 < q2 + a2 →
      CMono (fun e eA => xmomentShiftErr 0 (q1 + a1) (-(-η)) c K xa xb e eA j 0 R m) Eb Eb :=
    fun u v => by
      obtain ⟨E, EA, hE, hEA, hc⟩ := xmomentShiftErr_leaf 0 (q1 + a1) (-(-η)) c K xa xb j 0 R m p (h3 u v) (Nat.zero_le _)
      exact hc.mono_bound (hm E hE) (hm EA hEA)
  have hC := qampErr_cmono lam a0 a1 a2 q0 q1 q2 c K xa xb η j R m Eb Eb L1 L2 L3
  have hb : ‖lam‖ * Eb ≤ 2 ^ (cl + (2 * (3 * p + 3) + 3)) := by
    rw [pow_add]; exact mul_le_mul_of_nonneg_right hlam (by positivity)
  exact ⟨_, _, hb, hb, hC⟩

theorem leaf_exp_le (P r N : ℕ) (hr : r < N) :
    (2 * P + 2) * (r + 1) + P * r + 1 ≤ (3 * P + 2) * N + 1 := by
  have : (r + 1) ≤ N := hr
  nlinarith

theorem xmomentShiftErr_family (η α β c K xa xb : ℝ) (j R m p N : ℕ) (h : MomSize p α β xa xb)
    (hN : N ≤ 2 ^ (3 * p + 3)) :
    ∀ k ∈ Finset.range N, ∃ E EA : ℝ, E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * N + 1) ∧
      EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * N + 1) ∧
      CMono (fun e eA => xmomentShiftErr η α β c K xa xb e eA j k R m) E EA := by
  intro k hk
  have hk' := Finset.mem_range.1 hk
  obtain ⟨E, EA, h1, h2, h3⟩ := xmomentShiftErr_leaf η α β c K xa xb j k R m p h (by omega)
  have hm := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) (leaf_exp_le (3 * p + 3) k N hk')
  exact ⟨E, EA, h1.trans hm, h2.trans hm, h3⟩

theorem xmomentReflErr_family (η α β c K xa xb : ℝ) (j R m p N : ℕ) (h : MomSize p α β xa xb)
    (hN : N ≤ 2 ^ (3 * p + 3)) :
    ∀ k ∈ Finset.range N, ∃ E EA : ℝ, E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * N + 1) ∧
      EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * N + 1) ∧
      CMono (fun e eA => xmomentReflErr η α β c K xa xb e eA j k R m) E EA := by
  intro k hk
  have hk' := Finset.mem_range.1 hk
  obtain ⟨E, EA, h1, h2, h3⟩ := xmomentReflErr_leaf η α β c K xa xb j k R m p h (by omega)
  have hm := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) (leaf_exp_le (3 * p + 3) k N hk')
  exact ⟨E, EA, h1.trans hm, h2.trans hm, h3⟩

end ThreeTen
end DirichletDivisor
