module

public import DirichletDivisor.FrequencyLocalized.AiryApproxAlgebra
public import DirichletDivisor.FrequencyLocalized.QuadI2Assemble
public import DirichletDivisor.FrequencyLocalized.QuadI1Assemble

@[expose] public section

set_option linter.style.whitespace false

/-!
# Discharging the (5.27) integrals produced by the `I₁` and `I₂` reductions

`quad_I1_eps` and `quad_I2_assemble` reduce the two `β ≤ L` regions of Lemma 5.5 to finite weighted
combinations of (5.27) integrals `∫_a^b airyPhaseTerm c η4 η3' η0' u y`, with the orders `u` and the
shifted coefficients `η3', η0'` varying from term to term.  `airyApprox_family_sum` evaluates any
such combination from an approximation of each member.

`i2Ay_approx` and `quadI1Approx_approx` are the two corollaries, with the weight mass computed:
`(|p| + |q|)^m` for one `I₂` basic term, and `‖quadIbpC β r‖/(2π) · ∑_u ‖coef' u‖` for one `I₁`
boundary term.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- **Universal assembly lemma.**  Every parameter may vary with the index. -/
theorem airyApprox_family_sum {ι : Type*} (s : Finset ι) (cf η4f η3f η0f : ι → ℝ)
    (jf : ι → ℕ) (A B : ι → ℝ) (w : ι → ℂ) (ε : ι → ℝ)
    (h : ∀ i ∈ s, AiryApprox (cf i) (η4f i) (η3f i) (η0f i) (jf i) (A i) (B i) (ε i)) :
    ∃ v : ℂ, ‖(∑ i ∈ s, w i * ∫ y in (A i)..(B i),
          airyPhaseTerm (cf i) (η4f i) (η3f i) (η0f i) (jf i) y) - v‖ ≤
      ∑ i ∈ s, ‖w i‖ * ε i := by
  classical
  refine ⟨∑ i ∈ s, w i * (if hi : i ∈ s then Classical.choose (h i hi) else 0), ?_⟩
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun i hi => ?_))
  rw [← mul_sub, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  rw [dif_pos hi]
  exact Classical.choose_spec (h i hi)

/-- One `I₂` basic term, evaluated. -/
theorem i2Ay_approx (c η4 η3 η0 a b : ℝ) (j : ℕ) (r p q : ℝ) (m : ℕ) (ε : ℝ) (hε : 0 ≤ ε)
    (h : ∀ i ∈ Finset.range (m + 1),
      AiryApprox c η4 (η3 + r * q) (η0 + r * p) (j + i) a b ε) :
    ∃ v : ℂ, ‖i2Ay c η4 η3 η0 a b j r p q m - v‖ ≤ (|q| + |p|) ^ m * ε := by
  obtain ⟨v, hv⟩ := airyApprox_family_sum (Finset.range (m + 1))
    (fun _ => c) (fun _ => η4) (fun _ => η3 + r * q) (fun _ => η0 + r * p)
    (fun i => j + i) (fun _ => a) (fun _ => b)
    (fun i => ((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i))) (fun _ => ε) h
  refine ⟨v, ?_⟩
  rw [i2Ay_eval]
  refine hv.trans (le_of_eq ?_)
  have hnorm : ∀ i : ℕ, ‖((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i))‖ =
      |q| ^ i * |p| ^ (m - i) * (m.choose i : ℝ) := by
    intro i
    rw [norm_mul, norm_mul, Complex.norm_natCast, norm_pow, norm_pow, Complex.norm_real,
      Complex.norm_real, Real.norm_eq_abs, Real.norm_eq_abs]
    ring
  calc ∑ i ∈ Finset.range (m + 1), ‖((m.choose i : ℂ) * (q : ℂ) ^ i * (p : ℂ) ^ (m - i))‖ * ε
      = ∑ i ∈ Finset.range (m + 1), (|q| ^ i * |p| ^ (m - i) * (m.choose i : ℝ)) * ε :=
        Finset.sum_congr rfl (fun i _ => by rw [hnorm i])
    _ = (|q| + |p|) ^ m * ε := by rw [← Finset.sum_mul, ← add_pow]

/-- One `I₁` boundary term, evaluated. -/
theorem quadI1Approx_approx (c η4 η3 η0 α1 θ β x0 a b : ℝ) (j r m' : ℕ) (coef' : ℕ → ℂ)
    (ε : ℝ) (hε : 0 ≤ ε)
    (h : ∀ u ∈ Finset.range m',
      AiryApprox c η4 (η3 + (-(θ * x0))) (η0 + (α1 * x0 - β * x0 ^ 2)) (u + j) a b ε) :
    ∃ v : ℂ, ‖quadI1Approx c η4 η3 η0 α1 θ β x0 a b j r m' coef' - v‖ ≤
      ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ * ((∑ u ∈ Finset.range m', ‖coef' u‖) * ε) := by
  obtain ⟨v, hv⟩ := airyApprox_family_sum (Finset.range m')
    (fun _ => c) (fun _ => η4) (fun _ => η3 + (-(θ * x0)))
    (fun _ => η0 + (α1 * x0 - β * x0 ^ 2)) (fun u => u + j) (fun _ => a) (fun _ => b)
    coef' (fun _ => ε) h
  refine ⟨(quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) * v, ?_⟩
  unfold quadI1Approx
  rw [← mul_sub, norm_mul]
  refine mul_le_mul_of_nonneg_left ?_ (norm_nonneg _)
  refine hv.trans (le_of_eq ?_)
  rw [Finset.sum_mul]

end ThreeTen
end DirichletDivisor
