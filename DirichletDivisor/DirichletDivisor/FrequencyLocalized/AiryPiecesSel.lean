module

public import DirichletDivisor.FrequencyLocalized.AiryLinApproxSel
public import DirichletDivisor.FrequencyLocalized.AiryPieces

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recentred pieces with well-conditioned moments

`airyPieceApproxSel` is `airyPieceApprox` built from `airyLinApproxSel`, so no moment divides by a
small linear coefficient.  The extra error is the inner Taylor remainder, uniform over the binomial
expansion: `(1 + |t0|)^j · exp(2π(|c| + |3 c t0 + η4|)) · (nm+1)/(nm! nm) · |b - a|`.

`airy_piece_approx_sel` and `airy_pieces_approx_sel` are the resulting one-piece and partition
statements.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def airyPieceApproxSel (c η4 η3 η0 t0 a b M : ℝ) (j n nm : ℕ) : ℂ :=
  ∑ l ∈ Finset.range (j + 1), (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
    airyLinApproxSel c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
      (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) M l n nm

theorem airyPieceApprox_sub_sel_le (c η4 η3 η0 t0 a b M : ℝ) (j n nm : ℕ) (hnm : 0 < nm)
    (hab : a ≤ b) (hM : ∀ u ∈ Set.Icc (a - t0) (b - t0), |u| ≤ M) (hM1 : M ≤ 1) :
    ‖airyPieceApprox c η4 η3 η0 t0 a b j n -
        airyPieceApproxSel c η4 η3 η0 t0 a b M j n nm‖ ≤
      (1 + |t0|) ^ j * (Real.exp (2 * Real.pi * (|c| + |3 * c * t0 + η4|)) *
        (((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) * |b - a|)) := by
  have hab' : a - t0 ≤ b - t0 := by linarith
  have hlen : |(b - t0) - (a - t0)| = |b - a| := by
    rw [show (b - t0) - (a - t0) = b - a by ring]
  set D : ℝ := Real.exp (2 * Real.pi * (|c| + |3 * c * t0 + η4|)) *
    (((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) * |b - a|) with hDdef
  have hD0 : 0 ≤ D := by rw [hDdef]; positivity
  unfold airyPieceApprox airyPieceApproxSel
  rw [← Finset.sum_sub_distrib]
  have hterm : ∀ l ∈ Finset.range (j + 1),
      ‖(j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
          airyLinApprox c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
            (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) l n -
        (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
          airyLinApproxSel c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
            (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) M l n nm‖ ≤
      1 ^ l * |t0| ^ (j - l) * (j.choose l : ℝ) * D := by
    intro l _
    have h := airyLinApprox_sub_sel_le c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
      (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) M l n nm hnm hab' hM hM1
    rw [hlen] at h
    rw [← mul_sub, norm_mul, norm_mul, Complex.norm_natCast, norm_pow, Complex.norm_real,
      Real.norm_eq_abs]
    calc (j.choose l : ℝ) * |t0| ^ (j - l) * _
        ≤ (j.choose l : ℝ) * |t0| ^ (j - l) * D := mul_le_mul_of_nonneg_left h (by positivity)
      _ = 1 ^ l * |t0| ^ (j - l) * (j.choose l : ℝ) * D := by rw [one_pow]; ring
  refine (norm_sum_le _ _).trans ((Finset.sum_le_sum hterm).trans (le_of_eq ?_))
  rw [← Finset.sum_mul, ← add_pow]

theorem airy_piece_approx_sel (c η4 η3 η0 t0 a b M : ℝ) (j n nm : ℕ) (hn : 0 < n) (hnm : 0 < nm)
    (hab : a ≤ b) (hM : ∀ u ∈ Set.Icc (a - t0) (b - t0), |u| ≤ M) (hM1 : M ≤ 1)
    (hz : ∀ u ∈ Set.Icc (a - t0) (b - t0),
      2 * Real.pi * |c * u ^ 3 + (3 * c * t0 + η4) * u ^ 2| ≤ 1) :
    ‖(∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t) -
        airyPieceApproxSel c η4 η3 η0 t0 a b M j n nm‖ ≤
      ((|t0| + M) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) * |b - a| +
      (1 + |t0|) ^ j * (Real.exp (2 * Real.pi * (|c| + |3 * c * t0 + η4|)) *
        (((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) * |b - a|)) := by
  have h1 := airy_piece_approx c η4 η3 η0 t0 a b M j n hn hab hM hz
  have h2 := airyPieceApprox_sub_sel_le c η4 η3 η0 t0 a b M j n nm hnm hab hM hM1
  calc ‖(∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t) -
        airyPieceApproxSel c η4 η3 η0 t0 a b M j n nm‖
      ≤ ‖(∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t) -
          airyPieceApprox c η4 η3 η0 t0 a b j n‖ +
        ‖airyPieceApprox c η4 η3 η0 t0 a b j n -
          airyPieceApproxSel c η4 η3 η0 t0 a b M j n nm‖ := by
        simpa using norm_sub_le_norm_sub_add_norm_sub
          (∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t)
          (airyPieceApprox c η4 η3 η0 t0 a b j n)
          (airyPieceApproxSel c η4 η3 η0 t0 a b M j n nm)
    _ ≤ _ := add_le_add h1 h2

theorem airy_pieces_approx_sel (c η4 η3 η0 : ℝ) (j n nm P : ℕ) (hn : 0 < n) (hnm : 0 < nm)
    (x τ M : ℕ → ℝ) (hx : ∀ k, x k ≤ x (k + 1))
    (hM : ∀ k < P, ∀ u ∈ Set.Icc (x k - τ k) (x (k + 1) - τ k), |u| ≤ M k)
    (hM1 : ∀ k < P, M k ≤ 1)
    (hz : ∀ k < P, ∀ u ∈ Set.Icc (x k - τ k) (x (k + 1) - τ k),
      2 * Real.pi * |c * u ^ 3 + (3 * c * τ k + η4) * u ^ 2| ≤ 1) :
    ‖(∫ t in (x 0)..(x P), airyPhaseTerm c η4 η3 η0 j t) -
        ∑ k ∈ Finset.range P,
          airyPieceApproxSel c η4 η3 η0 (τ k) (x k) (x (k + 1)) (M k) j n nm‖ ≤
      ∑ k ∈ Finset.range P,
        (((|τ k| + M k) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) *
            |x (k + 1) - x k| +
          (1 + |τ k|) ^ j * (Real.exp (2 * Real.pi * (|c| + |3 * c * τ k + η4|)) *
            (((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) * |x (k + 1) - x k|))) := by
  have hsplit := intervalIntegral.sum_integral_adjacent_intervals (a := x)
    (f := airyPhaseTerm c η4 η3 η0 j) (μ := MeasureTheory.volume) (n := P)
    (fun k _ => (airyPhaseTerm_continuous c η4 η3 η0 j).intervalIntegrable _ _)
  rw [← hsplit, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k hk => ?_))
  have hk' := Finset.mem_range.mp hk
  exact airy_piece_approx_sel c η4 η3 η0 (τ k) (x k) (x (k + 1)) (M k) j n nm hn hnm
    (hx k) (hM k hk') (hM1 k hk') (hz k hk')

end ThreeTen
end DirichletDivisor
