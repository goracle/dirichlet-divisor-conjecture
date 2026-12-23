module

public import DirichletDivisor.FrequencyLocalized.AiryLinearMoments

@[expose] public section

set_option linter.style.whitespace false

/-!
# Recentred pieces and their sum

On a piece `[a, b]` with centre `t0`, `t = t0 + u` turns `c t³ + η4 t² + η3 t + η0` into
`c u³ + η4' u² + η3' u + η0'` with `η4' = 3 c t0 + η4`, `η3' = 3 c t0² + 2 η4 t0 + η3`,
`η0' = φ(t0)`.  The amplitude `(t0 + u)^j` is expanded binomially.  Each piece is then handled by
`airy_unit_piece` (needs `2π|c u³ + η4' u²| ≤ 1` on the piece), and pieces are summed.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def airyPieceApprox (c η4 η3 η0 t0 a b : ℝ) (j n : ℕ) : ℂ :=
  ∑ l ∈ Finset.range (j + 1), (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
    airyLinApprox c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
      (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) l n

theorem airy_recentre_pt (c η4 η3 η0 t0 : ℝ) (j : ℕ) (u : ℝ) :
    airyPhaseTerm c η4 η3 η0 j (t0 + u) =
      ∑ l ∈ Finset.range (j + 1), (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
        airyPhaseTerm c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
          (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) l u := by
  have hexp : Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((c : ℂ) * ((t0 + u : ℝ) : ℂ) ^ 3 + (η4 : ℂ) * ((t0 + u : ℝ) : ℂ) ^ 2 +
        (η3 : ℂ) * ((t0 + u : ℝ) : ℂ) + (η0 : ℂ))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        (((3 * c * t0 + η4 : ℝ) : ℂ) * (u : ℂ) ^ 2 + 0 + 0 + 0 +
          (c : ℂ) * (u : ℂ) ^ 3 + (((3 * c * t0 ^ 2 + 2 * η4 * t0 + η3 : ℝ) : ℂ) * (u : ℂ)) +
          ((c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0 : ℝ) : ℂ))) := by
    congr 2
    push_cast
    ring
  unfold airyPhaseTerm
  have hexp2 : Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        (((3 * c * t0 + η4 : ℝ) : ℂ) * (u : ℂ) ^ 2 + 0 + 0 + 0 +
          (c : ℂ) * (u : ℂ) ^ 3 + (((3 * c * t0 ^ 2 + 2 * η4 * t0 + η3 : ℝ) : ℂ) * (u : ℂ)) +
          ((c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0 : ℝ) : ℂ))) =
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
        ((c : ℂ) * (u : ℂ) ^ 3 + ((3 * c * t0 + η4 : ℝ) : ℂ) * (u : ℂ) ^ 2 +
          ((3 * c * t0 ^ 2 + 2 * η4 * t0 + η3 : ℝ) : ℂ) * (u : ℂ) +
          ((c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0 : ℝ) : ℂ))) := by
    congr 2
    ring
  rw [hexp, hexp2]
  have hpow : ((t0 + u : ℝ) : ℂ) ^ j = ∑ l ∈ Finset.range (j + 1),
      (u : ℂ) ^ l * (t0 : ℂ) ^ (j - l) * (j.choose l : ℂ) := by
    push_cast
    rw [add_comm, add_pow]
  rw [hpow, Finset.sum_mul]
  refine Finset.sum_congr rfl (fun l _ => ?_)
  ring

theorem airy_recentre (c η4 η3 η0 t0 a b : ℝ) (j : ℕ) :
    ∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t =
      ∑ l ∈ Finset.range (j + 1), (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
        ∫ u in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
          (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) l u := by
  have h1 := intervalIntegral.integral_comp_add_left
    (fun t : ℝ => airyPhaseTerm c η4 η3 η0 j t) (a := a - t0) (b := b - t0) t0
  rw [add_sub_cancel, add_sub_cancel] at h1
  rw [← h1]
  have hcong : ∫ u in (a - t0)..(b - t0), airyPhaseTerm c η4 η3 η0 j (t0 + u) =
      ∫ u in (a - t0)..(b - t0), ∑ l ∈ Finset.range (j + 1), (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
        airyPhaseTerm c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
          (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) l u :=
    intervalIntegral.integral_congr (fun u _ => airy_recentre_pt c η4 η3 η0 t0 j u)
  rw [hcong]
  have hint : ∀ l ∈ Finset.range (j + 1), IntervalIntegrable
      (fun u : ℝ => (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
        airyPhaseTerm c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
          (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) l u) MeasureTheory.volume (a - t0) (b - t0) :=
    fun l _ => (continuous_const.mul (airyPhaseTerm_continuous _ _ _ _ l)).intervalIntegrable _ _
  rw [intervalIntegral.integral_finsetSum hint]
  refine Finset.sum_congr rfl (fun l _ => ?_)
  rw [intervalIntegral.integral_const_mul]

theorem airy_piece_approx (c η4 η3 η0 t0 a b M : ℝ) (j n : ℕ) (hn : 0 < n) (hab : a ≤ b)
    (hM : ∀ u ∈ Set.Icc (a - t0) (b - t0), |u| ≤ M)
    (hz : ∀ u ∈ Set.Icc (a - t0) (b - t0),
      2 * Real.pi * |c * u ^ 3 + (3 * c * t0 + η4) * u ^ 2| ≤ 1) :
    ‖(∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t) - airyPieceApprox c η4 η3 η0 t0 a b j n‖ ≤
      ((|t0| + M) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) * |b - a| := by
  have hab' : a - t0 ≤ b - t0 := by linarith
  have hlen : (b - t0) - (a - t0) = b - a := by ring
  set E : ℝ := (n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹ with hE
  have hdiff : (∫ t in a..b, airyPhaseTerm c η4 η3 η0 j t) - airyPieceApprox c η4 η3 η0 t0 a b j n =
      ∑ l ∈ Finset.range (j + 1), (j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
        ((∫ u in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
          (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) l u) -
          airyLinApprox c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
            (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) l n) := by
    rw [airy_recentre c η4 η3 η0 t0 a b j]
    unfold airyPieceApprox
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl (fun l _ => by ring)
  rw [hdiff]
  refine (norm_sum_le _ _).trans ?_
  have hterm : ∀ l ∈ Finset.range (j + 1),
      ‖(j.choose l : ℂ) * (t0 : ℂ) ^ (j - l) *
        ((∫ u in (a - t0)..(b - t0), airyPhaseTerm c (3 * c * t0 + η4)
          (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3) (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) l u) -
          airyLinApprox c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
            (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) l n)‖ ≤
      (j.choose l : ℝ) * |t0| ^ (j - l) * ((M ^ l * E) * |b - a|) := by
    intro l _
    have h := airy_unit_piece c (3 * c * t0 + η4) (3 * c * t0 ^ 2 + 2 * η4 * t0 + η3)
      (c * t0 ^ 3 + η4 * t0 ^ 2 + η3 * t0 + η0) (a - t0) (b - t0) M l n hn hab' hM hz
    rw [hlen] at h
    rw [norm_mul, norm_mul, Complex.norm_natCast, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left h (by positivity)
  refine (Finset.sum_le_sum hterm).trans (le_of_eq ?_)
  rw [add_comm |t0| M, add_pow, Finset.sum_mul, Finset.sum_mul]
  exact Finset.sum_congr rfl (fun l _ => by ring)

/-- Sum over a partition `x 0 ≤ … ≤ x P`, with centres `τ k` and local bounds `M k`. -/
theorem airy_pieces_approx (c η4 η3 η0 : ℝ) (j n P : ℕ) (hn : 0 < n)
    (x τ M : ℕ → ℝ) (hx : ∀ k, x k ≤ x (k + 1))
    (hM : ∀ k < P, ∀ u ∈ Set.Icc (x k - τ k) (x (k + 1) - τ k), |u| ≤ M k)
    (hz : ∀ k < P, ∀ u ∈ Set.Icc (x k - τ k) (x (k + 1) - τ k),
      2 * Real.pi * |c * u ^ 3 + (3 * c * τ k + η4) * u ^ 2| ≤ 1) :
    ‖(∫ t in (x 0)..(x P), airyPhaseTerm c η4 η3 η0 j t) -
        ∑ k ∈ Finset.range P, airyPieceApprox c η4 η3 η0 (τ k) (x k) (x (k + 1)) j n‖ ≤
      ∑ k ∈ Finset.range P, ((|τ k| + M k) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹)) *
        |x (k + 1) - x k| := by
  have hsplit := intervalIntegral.sum_integral_adjacent_intervals (a := x)
    (f := airyPhaseTerm c η4 η3 η0 j) (μ := MeasureTheory.volume) (n := P)
    (fun k _ => (airyPhaseTerm_continuous c η4 η3 η0 j).intervalIntegrable _ _)
  rw [← hsplit, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k hk => ?_))
  have hk' := Finset.mem_range.mp hk
  exact airy_piece_approx c η4 η3 η0 (τ k) (x k) (x (k + 1)) (M k) j n hn (hx k)
    (hM k hk') (hz k hk')

end ThreeTen
end DirichletDivisor
