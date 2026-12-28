import DirichletDivisor.FrequencyLocalized.KWinCoeff
import DirichletDivisor.FrequencyLocalized.MordellCoefBits

/-!
# Leaf bounds for a Mordell window: coefficient weights

`CoefWin` collects the window conditions under which `mordellAllCoeff_bits` applies.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

structure CoefWin (σ u β w δ : ℝ) (pw : ℕ) : Prop where
  sig : 0 < σ
  sig1 : σ ≤ 1
  wpos : 0 < w
  hu : |u| ≤ 1 / 2
  cell : EdgeCell σ u β w
  hs : |β| * w ≤ 1 / 20
  del : 0 < δ
  del1 : δ ≤ 1
  winv : 1 / w ≤ 2 ^ pw

/-- Bit size of every window coefficient weight. -/
theorem coef_weight_bits {σ u β w δ : ℝ} {pw : ℕ} (cw : CoefWin σ u β w δ pw) (Nb : ℕ)
    (hN : mordellAllN σ u δ ≤ Nb) :
    ∀ k ∈ range (mordellAllN σ u δ), ‖mordellAllCoeff σ u β δ k‖ ≤
      2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu σ⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
  intro k hk
  have hk' := Finset.mem_range.1 hk
  refine (mordellAllCoeff_bits σ u β w δ cw.sig cw.sig1 cw.wpos cw.hu cw.cell cw.hs cw.del cw.del1
    pw cw.winv k hk').trans ?_
  apply pow_le_pow_right₀ (by norm_num)
  have : pw * k ≤ pw * Nb := Nat.mul_le_mul_left _ (by omega)
  omega

theorem weight_norm_plain (x : ℝ) (c : ℂ) : ‖unitPhase x * c‖ = ‖c‖ := by
  rw [norm_mul, unitPhase_norm, one_mul]

theorem weight_norm_conj (x : ℝ) (c : ℂ) : ‖unitPhase x * (starRingEnd ℂ) c‖ = ‖c‖ := by
  rw [norm_mul, unitPhase_norm, one_mul, RCLike.norm_conj]

theorem weight_norm_conj2 (x : ℝ) (c : ℂ) :
    ‖unitPhase x * (starRingEnd ℂ) ((starRingEnd ℂ) c)‖ = ‖c‖ := by
  rw [Complex.conj_conj, norm_mul, unitPhase_norm, one_mul]

/-- qamp family: every boundary term has coefficient bits `cl + 2(3p+3)+3`. -/
theorem qamp_family (lamf : ℕ → ℂ) (a0f a1f a2f : ℕ → ℝ) (q0 q1 q2 c K xa xb η : ℝ) (j R m p cl b : ℕ)
    (hlam : ∀ i ∈ range b, ‖lamf i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + a2f i < 0 → MomSize p (q1 + a1f i) (-(q2 + a2f i)) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + a2f i → MomSize p (-(q1 + a1f i)) (q2 + a2f i) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + a2f i < 0 → ¬ 0 < q2 + a2f i → MomSize p (q1 + a1f i) (-(-η)) xa xb) :
    ∀ i ∈ range b, ∃ E EA : ℝ, E ≤ 2 ^ (cl + (2 * (3 * p + 3) + 3)) ∧ EA ≤ 2 ^ (cl + (2 * (3 * p + 3) + 3)) ∧
      CMono (fun e eA => qampErr (lamf i) (a0f i) (a1f i) (a2f i) q0 q1 q2 c K xa xb e eA η j R m) E EA :=
  fun i hi => qampErr_leaf (lamf i) (a0f i) (a1f i) (a2f i) q0 q1 q2 c K xa xb η j R m p cl
    (hlam i hi) (h1 i hi) (h2 i hi) (h3 i hi)

/-- The window error `kwinErrD` (negative leading coefficient) is monotone affine with
polylog-bit coefficients, under the explicit window conditions. -/
theorem kwinErrD_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (wn : ℝ) (p pw Nb cg cl bb : ℕ)
    (cw : CoefWin (2 * τ) ((u0 + β * xa) - b) β wn δ pw)
    (hN : mordellAllN (2 * τ) ((u0 + β * xa) - b) δ ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * p + 3))
    (hg : ‖γ‖ ≤ 2 ^ cg) (hb : b ≤ 2 ^ bb)
    (hm : MomSize p (q1 + b1) (-(q2 + b2)) xa xb)
    (hlam : ∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + (b2 + bdA2 τ β) < 0 →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(q2 + (b2 + bdA2 τ β))) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (-(q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i))) (q2 + (b2 + bdA2 τ β)) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + (b2 + bdA2 τ β) < 0 → ¬ 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrD τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA := by
  have hNN : mordellAllN (2 * τ) ((u0 + β * xa) - b) δ ≤ 2 ^ (3 * p + 3) := hN.trans hNp
  have hfam := xmomentShiftErr_family 0 (q1 + b1) (-(q2 + b2)) c K xa xb j R m p _ hm hNN
  have hX : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ), ∃ E EA : ℝ,
      E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧ EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m) E EA := by
    intro k hk
    obtain ⟨E, EA, a1, a2, a3⟩ := hfam k hk
    have hm' := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2)
      (show (3 * (3 * p + 3) + 2) * mordellAllN (2 * τ) ((u0 + β * xa) - b) δ + 1 ≤ (3 * (3 * p + 3) + 2) * Nb + 1 by
        have := Nat.mul_le_mul_left (3 * (3 * p + 3) + 2) hN; omega)
    exact ⟨E, EA, a1.trans hm', a2.trans hm', a3⟩
  have hQ := qamp_family (fun i => γ * bdLam τ b i) (fun i => b0 + bdA0 τ β (u0 + β * xa) xa b i)
    (fun i => b1 + bdA1 τ β (u0 + β * xa) xa b i) (fun _ => b2 + bdA2 τ β) q0 q1 q2 c K xa xb η j R m p cl b
    hlam h1 h2 h3
  have hA : ∀ k ∈ range (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ),
      ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ ≤
        2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
    intro k hk
    rw [weight_norm_plain]
    unfold mordellKCoeff
    rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]
    exact coef_weight_bits cw Nb hN k hk
  exact kwinErrD_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b cg (3 * p + 3) _ _ bb _ hg
    hNN hb hA hX hQ

theorem kwinErrDc_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (wn : ℝ) (p pw Nb cg cl bb : ℕ)
    (cw : CoefWin (2 * τ) (u0 + β * xa - b) (β) wn δ pw)
    (hN : mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * p + 3))
    (hg : ‖γ‖ ≤ 2 ^ cg) (hb : b ≤ 2 ^ bb)
    (hm : MomSize p (q1 + b1) (-(q2 + b2)) xa xb)
    (hlam : ∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + (b2 + -(bdA2 τ β)) < 0 →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(q2 + (b2 + -(bdA2 τ β)))) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (-(q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)))) (q2 + (b2 + -(bdA2 τ β))) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + (b2 + -(bdA2 τ β)) < 0 → ¬ 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrDc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA := by
  have hNN : mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ 2 ^ (3 * p + 3) := hN.trans hNp
  have hfam := xmomentShiftErr_family 0 (q1 + b1) (-(q2 + b2)) c K xa xb j R m p _ hm hNN
  have hX : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa - b) δ), ∃ E EA : ℝ,
      E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧ EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(q2 + b2)) c K xa xb e eA j k R m) E EA := by
    intro k hk
    obtain ⟨E, EA, a1, a2, a3⟩ := hfam k hk
    have hm' := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2)
      (show (3 * (3 * p + 3) + 2) * (mordellAllN (2 * τ) (u0 + β * xa - b) δ) + 1 ≤ (3 * (3 * p + 3) + 2) * Nb + 1 by
        have := Nat.mul_le_mul_left (3 * (3 * p + 3) + 2) hN; omega)
    exact ⟨E, EA, a1.trans hm', a2.trans hm', a3⟩
  have hQ := qamp_family (fun i => γ * bdLam τ b i) (fun i => b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (fun i => b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (fun i => b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb η j R m p cl b
    hlam h1 h2 h3
  have hA : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa - b) δ),
      ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ ≤
        2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
    intro k hk
    rw [weight_norm_conj]
    unfold mordellKCoeff
    rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]
    exact coef_weight_bits cw Nb hN k hk
  exact kwinErrDc_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b cg (3 * p + 3) _ _ bb _ hg
    hNN hb hA hX hQ

theorem kwinErrP_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (wn : ℝ) (p pw Nb cg cl bb : ℕ)
    (cw : CoefWin (2 * τ) (u0 + β * xb - b) (-β) wn δ pw)
    (hN : mordellAllN (2 * τ) (u0 + β * xb - b) δ ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * p + 3))
    (hg : ‖γ‖ ≤ 2 ^ cg) (hb : b ≤ 2 ^ bb)
    (hm : MomSize p (-(q1 + b1)) (q2 + b2) xa xb)
    (hlam : ∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + (b2 + bdR2 τ β) < 0 →
      MomSize p (q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i)) (-(q2 + (b2 + bdR2 τ β))) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + (b2 + bdR2 τ β) →
      MomSize p (-(q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i))) (q2 + (b2 + bdR2 τ β)) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + (b2 + bdR2 τ β) < 0 → ¬ 0 < q2 + (b2 + bdR2 τ β) →
      MomSize p (q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i)) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrP τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA := by
  have hNN : mordellAllN (2 * τ) (u0 + β * xb - b) δ ≤ 2 ^ (3 * p + 3) := hN.trans hNp
  have hfam := xmomentReflErr_family 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb j R m p _ hm hNN
  have hX : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb - b) δ), ∃ E EA : ℝ,
      E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧ EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧
      CMono (fun e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m) E EA := by
    intro k hk
    obtain ⟨E, EA, a1, a2, a3⟩ := hfam k hk
    have hm' := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2)
      (show (3 * (3 * p + 3) + 2) * (mordellAllN (2 * τ) (u0 + β * xb - b) δ) + 1 ≤ (3 * (3 * p + 3) + 2) * Nb + 1 by
        have := Nat.mul_le_mul_left (3 * (3 * p + 3) + 2) hN; omega)
    exact ⟨E, EA, a1.trans hm', a2.trans hm', a3⟩
  have hQ := qamp_family (fun i => γ * bdLam τ b i) (fun i => b0 + bdR0 τ (-β) (u0 + β * xb) xb b i)
    (fun i => b1 + bdR1 τ (-β) (u0 + β * xb) xb b i) (fun i => b2 + bdR2 τ β) q0 q1 q2 c K xa xb η j R m p cl b
    hlam h1 h2 h3
  have hA : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb - b) δ),
      ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k)‖ ≤
        2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
    intro k hk
    rw [weight_norm_conj]
    unfold mordellKCoeff
    rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]
    exact coef_weight_bits cw Nb hN k hk
  exact kwinErrP_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b cg (3 * p + 3) _ _ bb _ hg
    hNN hb hA hX hQ

theorem kwinErrPc_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η : ℝ) (j R m b : ℕ)
    (wn : ℝ) (p pw Nb cg cl bb : ℕ)
    (cw : CoefWin (2 * τ) (u0 + β * xb - b) (-β) wn δ pw)
    (hN : mordellAllN (2 * τ) (u0 + β * xb - b) δ ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * p + 3))
    (hg : ‖γ‖ ≤ 2 ^ cg) (hb : b ≤ 2 ^ bb)
    (hm : MomSize p (-(q1 + b1)) (q2 + b2) xa xb)
    (hlam : ∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + (b2 + -(bdR2 τ β)) < 0 →
      MomSize p (q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i))) (-(q2 + (b2 + -(bdR2 τ β)))) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + (b2 + -(bdR2 τ β)) →
      MomSize p (-(q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)))) (q2 + (b2 + -(bdR2 τ β))) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + (b2 + -(bdR2 τ β)) < 0 → ¬ 0 < q2 + (b2 + -(bdR2 τ β)) →
      MomSize p (q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i))) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrPc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η j R m b) E EA := by
  have hNN : mordellAllN (2 * τ) (u0 + β * xb - b) δ ≤ 2 ^ (3 * p + 3) := hN.trans hNp
  have hfam := xmomentReflErr_family 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb j R m p _ hm hNN
  have hX : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb - b) δ), ∃ E EA : ℝ,
      E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧ EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧
      CMono (fun e eA => xmomentReflErr 0 (-(q1 + b1)) (q2 + b2) (-c) K xa xb e eA j k R m) E EA := by
    intro k hk
    obtain ⟨E, EA, a1, a2, a3⟩ := hfam k hk
    have hm' := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2)
      (show (3 * (3 * p + 3) + 2) * (mordellAllN (2 * τ) (u0 + β * xb - b) δ) + 1 ≤ (3 * (3 * p + 3) + 2) * Nb + 1 by
        have := Nat.mul_le_mul_left (3 * (3 * p + 3) + 2) hN; omega)
    exact ⟨E, EA, a1.trans hm', a2.trans hm', a3⟩
  have hQ := qamp_family (fun i => γ * bdLam τ b i) (fun i => b0 + -(bdR0 τ (-β) (u0 + β * xb) xb b i))
    (fun i => b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)) (fun i => b2 + -(bdR2 τ β)) q0 q1 q2 c K xa xb η j R m p cl b
    hlam h1 h2 h3
  have hA : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xb - b) δ),
      ‖unitPhase (-(q0 + b0)) * (starRingEnd ℂ) ((starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xb) - b) (-β) δ k))‖ ≤
        2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
    intro k hk
    rw [weight_norm_conj2]
    unfold mordellKCoeff
    rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]
    exact coef_weight_bits cw Nb hN k hk
  exact kwinErrPc_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b cg (3 * p + 3) _ _ bb _ hg
    hNN hb hA hX hQ

theorem kwinErrZc_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (wn : ℝ) (p pw Nb cg cl bb : ℕ)
    (cw : CoefWin (2 * τ) (u0 + β * xa - b) (β) wn δ pw)
    (hN : mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * p + 3))
    (hg : ‖γ‖ ≤ 2 ^ cg) (hb : b ≤ 2 ^ bb)
    (hm : MomSize p (q1 + b1) (-(-η)) xa xb)
    (hlam : ∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + (b2 + -(bdA2 τ β)) < 0 →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(q2 + (b2 + -(bdA2 τ β)))) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (-(q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)))) (q2 + (b2 + -(bdA2 τ β))) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + (b2 + -(bdA2 τ β)) < 0 → ¬ 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrZc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  have hNN : mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ 2 ^ (3 * p + 3) := hN.trans hNp
  have hfam := xmomentShiftErr_family 0 (q1 + b1) (-(-η)) c K xa xb j R m p _ hm hNN
  have hX : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa - b) δ), ∃ E EA : ℝ,
      E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧ EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m) E EA := by
    intro k hk
    obtain ⟨E, EA, a1, a2, a3⟩ := hfam k hk
    have hm' := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2)
      (show (3 * (3 * p + 3) + 2) * (mordellAllN (2 * τ) (u0 + β * xa - b) δ) + 1 ≤ (3 * (3 * p + 3) + 2) * Nb + 1 by
        have := Nat.mul_le_mul_left (3 * (3 * p + 3) + 2) hN; omega)
    exact ⟨E, EA, a1.trans hm', a2.trans hm', a3⟩
  have hQ := qamp_family (fun i => γ * bdLam τ b i) (fun i => b0 + -(bdA0 τ β (u0 + β * xa) xa b i))
    (fun i => b1 + -(bdA1 τ β (u0 + β * xa) xa b i)) (fun i => b2 + -(bdA2 τ β)) q0 q1 q2 c K xa xb η j R m p cl b
    hlam h1 h2 h3
  have hA : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa - b) δ),
      ‖unitPhase (q0 + b0) * (starRingEnd ℂ) (mordellKCoeff τ ((u0 + β * xa) - b) β δ k)‖ ≤
        2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
    intro k hk
    rw [weight_norm_conj]
    unfold mordellKCoeff
    rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]
    exact coef_weight_bits cw Nb hN k hk
  exact kwinErrZc_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b cg (3 * p + 3) _ _ bb _ hg
    hNN hb hA hX hQ

theorem kwinErrZ_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (wn : ℝ) (p pw Nb cg cl bb : ℕ)
    (cw : CoefWin (2 * τ) (u0 + β * xa - b) (β) wn δ pw)
    (hN : mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ Nb) (hNp : Nb ≤ 2 ^ (3 * p + 3))
    (hg : ‖γ‖ ≤ 2 ^ cg) (hb : b ≤ 2 ^ bb)
    (hm : MomSize p (q1 + b1) (-(-η)) xa xb)
    (hlam : ∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl)
    (h1 : ∀ i ∈ range b, q2 + (b2 + bdA2 τ β) < 0 →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(q2 + (b2 + bdA2 τ β))) xa xb)
    (h2 : ∀ i ∈ range b, 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (-(q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i))) (q2 + (b2 + bdA2 τ β)) xa xb)
    (h3 : ∀ i ∈ range b, ¬ q2 + (b2 + bdA2 τ β) < 0 → ¬ 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(-η)) xa xb) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrZ τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  have hNN : mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ 2 ^ (3 * p + 3) := hN.trans hNp
  have hfam := xmomentShiftErr_family 0 (q1 + b1) (-(-η)) c K xa xb j R m p _ hm hNN
  have hX : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa - b) δ), ∃ E EA : ℝ,
      E ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧ EA ≤ 2 ^ ((3 * (3 * p + 3) + 2) * Nb + 1) ∧
      CMono (fun e eA => xmomentShiftErr 0 (q1 + b1) (-(-η)) c K xa xb e eA j k R m) E EA := by
    intro k hk
    obtain ⟨E, EA, a1, a2, a3⟩ := hfam k hk
    have hm' := pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2)
      (show (3 * (3 * p + 3) + 2) * (mordellAllN (2 * τ) (u0 + β * xa - b) δ) + 1 ≤ (3 * (3 * p + 3) + 2) * Nb + 1 by
        have := Nat.mul_le_mul_left (3 * (3 * p + 3) + 2) hN; omega)
    exact ⟨E, EA, a1.trans hm', a2.trans hm', a3⟩
  have hQ := qamp_family (fun i => γ * bdLam τ b i) (fun i => b0 + bdA0 τ β (u0 + β * xa) xa b i)
    (fun i => b1 + bdA1 τ β (u0 + β * xa) xa b i) (fun i => b2 + bdA2 τ β) q0 q1 q2 c K xa xb η j R m p cl b
    hlam h1 h2 h3
  have hA : ∀ k ∈ range (mordellAllN (2 * τ) (u0 + β * xa - b) δ),
      ‖unitPhase (q0 + b0) * mordellKCoeff τ ((u0 + β * xa) - b) β δ k‖ ≤
        2 ^ (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb) := by
    intro k hk
    rw [weight_norm_plain]
    unfold mordellKCoeff
    rw [RCLike.norm_conj, norm_mul, norm_mordellTheta_one, one_mul]
    exact coef_weight_bits cw Nb hN k hk
  exact kwinErrZ_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b cg (3 * p + 3) _ _ bb _ hg
    hNN hb hA hX hQ

end ThreeTen
end DirichletDivisor
