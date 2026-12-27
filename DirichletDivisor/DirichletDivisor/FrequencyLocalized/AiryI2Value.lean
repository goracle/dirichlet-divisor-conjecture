module

public import DirichletDivisor.FrequencyLocalized.QuadI2Region
public import DirichletDivisor.FrequencyLocalized.AiryI2Mass
public import DirichletDivisor.FrequencyLocalized.AiryFamilySum
public import DirichletDivisor.FrequencyLocalized.Lemma55FamilyValue

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `I₂` region with explicit value
`i2AiryP` is already an explicit finite sum of `i2Ay`; here `i2Ay` is replaced by the explicit
Airy evaluator `airyWinV`, and the error is the existing mass `i2AiryMass`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem wsum_err {ι : Type*} (s : Finset ι) (X V : ι → ℂ) (w : ι → ℂ) (d : ι → ℝ)
    (h : ∀ i ∈ s, ‖X i - V i‖ ≤ d i) :
    ‖(∑ i ∈ s, w i * X i) - ∑ i ∈ s, w i * V i‖ ≤ ∑ i ∈ s, ‖w i‖ * d i := by
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
  rw [← mul_sub, norm_mul]
  exact mul_le_mul_of_nonneg_left (h i hi) (norm_nonneg _)

/-- `i2AiryMom` with an arbitrary leaf. -/
noncomputable def i2AiryMomG (Ay : ℝ → ℕ → ℂ) (w : ℝ) (s N : ℕ) : ℂ :=
  (∑ n ∈ Finset.range ⌊w⌋₊, ∑ k ∈ Finset.range (s + 1),
      ((s.choose k : ℂ) * (n : ℂ) ^ (s - k)) *
        ∑ m ∈ Finset.range N, momentCoef k m * Ay (n : ℝ) m) +
    ∑ k ∈ Finset.range (s + 1),
      (((s.choose k : ℂ) * ((⌊w⌋₊ : ℝ) : ℂ) ^ (s - k)) *
          (((w - ⌊w⌋₊ : ℝ) : ℂ) ^ (k + 1))) *
        ∑ m ∈ Finset.range N,
          (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) * Ay (⌊w⌋₊ : ℝ) m

theorem i2AiryMom_eq_G (c η4 η3 η0 a b : ℝ) (j : ℕ) (w p q : ℝ) (s N : ℕ) :
    i2AiryMom c η4 η3 η0 a b j w p q s N =
      i2AiryMomG (fun r m => i2Ay c η4 η3 η0 a b j r p q m) w s N := rfl

theorem i2AiryMomG_err (Ay AyV : ℝ → ℕ → ℂ) (w p q ε : ℝ) (s N : ℕ)
    (h : ∀ r m, ‖Ay r m - AyV r m‖ ≤ (|q| + |p|) ^ m * ε) :
    ‖i2AiryMomG Ay w s N - i2AiryMomG AyV w s N‖ ≤ i2MomMass w p q s N ε := by
  have hinner : ∀ (r : ℝ) (k : ℕ),
      ‖(∑ m ∈ Finset.range N, momentCoef k m * Ay r m) -
        ∑ m ∈ Finset.range N, momentCoef k m * AyV r m‖ ≤ i2MomMassInner p q k N ε :=
    fun r k => wsum_err _ _ _ _ _ (fun m _ => h r m)
  have hinnerF : ∀ (r : ℝ) (k : ℕ),
      ‖(∑ m ∈ Finset.range N, (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) * Ay r m) -
        ∑ m ∈ Finset.range N, (momentCoef k m * ((w - ⌊w⌋₊ : ℝ) : ℂ) ^ m) * AyV r m‖ ≤
        i2MomMassFrac w p q k N ε :=
    fun r k => wsum_err _ _ _ _ _ (fun m _ => h r m)
  unfold i2AiryMomG i2MomMass
  have e : ∀ A B A' B' : ℂ, (A + B) - (A' + B') = (A - A') + (B - B') := by intros; ring
  rw [e]
  refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun n _ => ?_))
    exact (wsum_err _ _ _ _ _ (fun k _ => hinner (n : ℝ) k))
  · exact wsum_err _ _ _ _ _ (fun k _ => hinnerF (⌊w⌋₊ : ℝ) k)

/-- The explicit leaf: binomial combination of the explicit Airy windows. -/
noncomputable def i2AyV (c η4 η3 η0 a b : ℝ) (j : ℕ) (r p q : ℝ) (m : ℕ) (εA : ℝ) : ℂ :=
  ∑ i ∈ Finset.range (m + 1),
    ((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i)) *
      airyWinV c η4 (η3 + r * q) (η0 + r * p) εA (j + i) a b

theorem i2Ay_err (c η4 η3 η0 a b : ℝ) (j : ℕ) (r p q : ℝ) (m : ℕ) (εA : ℝ) (hεA : 0 < εA)
    (ha : 0 ≤ a) (hab : a ≤ b) :
    ‖i2Ay c η4 η3 η0 a b j r p q m - i2AyV c η4 η3 η0 a b j r p q m εA‖ ≤
      (|q| + |p|) ^ m * εA := by
  rw [i2Ay_eval]
  unfold i2AyV
  refine (wsum_err _ _ _ _ _ (fun i _ => airyWinV_spec c η4 (η3 + r * q) (η0 + r * p) εA (j + i)
    hεA a b ha hab)).trans (le_of_eq ?_)
  have hnorm : ∀ i : ℕ, ‖((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i))‖ =
      |q| ^ i * |p| ^ (m - i) * (m.choose i : ℝ) := by
    intro i
    rw [norm_mul, norm_mul, Complex.norm_natCast, norm_pow, norm_pow, Complex.norm_real,
      Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs]
    ring
  calc ∑ i ∈ Finset.range (m + 1), ‖((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i))‖ * εA
      = ∑ i ∈ Finset.range (m + 1), (|q| ^ i * |p| ^ (m - i) * (m.choose i : ℝ)) * εA :=
        Finset.sum_congr rfl (fun i _ => by rw [hnorm i])
    _ = (|q| + |p|) ^ m * εA := by rw [← Finset.sum_mul, ← add_pow]

/-- Explicit value of `i2AiryP`. -/
noncomputable def i2AiryPV (c η4 η3 η0 a b : ℝ) (j : ℕ) (β w p q : ℝ) (T N : ℕ) (εA : ℝ) : ℂ :=
  ∑ t ∈ Finset.range T, i2CT β t *
    i2AiryMomG (fun r m => i2AyV c η4 η3 η0 a b j r p q m εA) w (2 * t) N

theorem i2AiryP_err (c η4 η3 η0 a b : ℝ) (j : ℕ) (β w p q : ℝ) (T N : ℕ) (εA : ℝ)
    (hεA : 0 < εA) (ha : 0 ≤ a) (hab : a ≤ b) :
    ‖i2AiryP c η4 η3 η0 a b j β w p q T N - i2AiryPV c η4 η3 η0 a b j β w p q T N εA‖ ≤
      i2AiryMass β w p q T N εA := by
  have key : ∀ t : ℕ, ‖i2AiryMom c η4 η3 η0 a b j w p q (2 * t) N -
      i2AiryMomG (fun r m => i2AyV c η4 η3 η0 a b j r p q m εA) w (2 * t) N‖ ≤
      i2MomMass w p q (2 * t) N εA := by
    intro t
    rw [i2AiryMom_eq_G]
    exact i2AiryMomG_err _ _ w p q εA (2 * t) N
      (fun r m => i2Ay_err c η4 η3 η0 a b j r p q m εA hεA ha hab)
  unfold i2AiryP i2AiryPV i2AiryMass
  exact wsum_err _ _ _ _ _ (fun t _ => key t)

/-- **The `I₂` region, evaluated, explicit value.** -/
theorem quad_I2_region_value (c η4 η3 η0 β w p q a b Y ρ εA : ℝ) (j T N : ℕ) (ha : 0 ≤ a)
    (hab : a ≤ b) (hw : 0 ≤ w) (hY : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hρ : ∀ y ∈ Set.Icc a b, |p + q * y| ≤ ρ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * ρ ≤ (N : ℝ) + 1) (hεA : 0 < εA) :
    ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ)) -
        i2AiryPV c η4 η3 η0 a b j β w p q T N εA‖ ≤
      (Y ^ j * i2XErr β w ρ T N) * (b - a) + i2AiryMass β w p q T N εA := by
  have hassemble := quad_I2_assemble c η4 η3 η0 β w p q a b Y ρ j T N hab hw hY hρ hT hN
  have h2 := i2AiryP_err c η4 η3 η0 a b j β w p q T N εA hεA ha hab
  have := norm_sub_le_norm_sub_add_norm_sub
    (∫ y in a..b, i2Wt c η4 η3 η0 j y *
      ∫ x in (0 : ℝ)..w, quadPhase (p + q * y) β (x : ℂ))
    (i2AiryP c η4 η3 η0 a b j β w p q T N) (i2AiryPV c η4 η3 η0 a b j β w p q T N εA)
  simp only [i2Wt] at this hassemble
  exact this.trans (add_le_add hassemble h2)

end ThreeTen
end DirichletDivisor
