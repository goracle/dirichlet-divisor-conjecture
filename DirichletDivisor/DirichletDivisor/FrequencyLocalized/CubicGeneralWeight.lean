module

public import DirichletDivisor.FrequencyLocalized.CubicDyadic
public import DirichletDivisor.FrequencyLocalized.BandPartition

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

/-- **Ledger for a general harmonic weight.**  The aggregate cubic block error bound holds for any
weight `ω` with `0 ≤ ω h ≤ 1/h²` on the cutoff range (the proof only uses this comparison). -/
theorem cubic_general_weight_error_le_inv (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ)))
    (ω : ℕ → ℝ) (hω1 : ∀ h ∈ Finset.Icc 1 (cubicCutoff N), ω h ≤ 1 / (h : ℝ) ^ 2) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        ω h *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      1 / (N : ℝ) := by
  refine le_trans ?_ (cubicBlockSamples_weighted_error_le_inv N Y hN hY S hS hinj)
  apply Finset.sum_le_sum
  intro h hh
  exact mul_le_mul_of_nonneg_right (hω1 h hh)
    (Finset.sum_nonneg (fun s _ => norm_nonneg _))

/-- The smooth middle weight `Θ(h/H) / h²`. -/
noncomputable def middleWeight (H : ℝ) (h : ℕ) : ℝ :=
  thetaCut ((h : ℝ) / H) * (1 / (h : ℝ) ^ 2)

theorem middleWeight_nonneg (H : ℝ) (h : ℕ) : 0 ≤ middleWeight H h := by
  unfold middleWeight
  exact mul_nonneg (thetaCut_nonneg _) (by positivity)

theorem middleWeight_le (H : ℝ) (h : ℕ) : middleWeight H h ≤ 1 / (h : ℝ) ^ 2 := by
  unfold middleWeight
  have h1 := thetaCut_le_one ((h : ℝ) / H)
  have h2 : 0 ≤ 1 / (h : ℝ) ^ 2 := by positivity
  calc thetaCut ((h : ℝ) / H) * (1 / (h : ℝ) ^ 2) ≤ 1 * (1 / (h : ℝ) ^ 2) :=
        mul_le_mul_of_nonneg_right h1 h2
    _ = 1 / (h : ℝ) ^ 2 := one_mul _

/-- The middle weight vanishes for `h ≥ 2H` (`H > 0`), so it is supported on `h < 2H`. -/
theorem middleWeight_zero (H : ℝ) (hH : 0 < H) (h : ℕ) (hh : 2 * H ≤ (h : ℝ)) :
    middleWeight H h = 0 := by
  unfold middleWeight
  have : 2 ≤ (h : ℝ) / H := by
    rw [le_div_iff₀ hH]
    linarith
  rw [thetaCut_eq_zero _ this, zero_mul]

/-- The smooth middle weight satisfies the cubic ledger bound. -/
theorem cubic_middle_weight_error_le_inv (N Y : ℕ)
    (hN : 2 ^ 36 ≤ N) (hY : Y ^ 30 ≤ N ^ 11)
    (S : Finset (ℕ × ℕ × ℕ))
    (hS : ∀ s ∈ S, CubicAdmissibleSample N Y s)
    (hinj : Set.InjOn (fun s : ℕ × ℕ × ℕ => s.2.1 + s.2.2) (S : Set (ℕ × ℕ × ℕ)))
    (H : ℝ) :
    ∑ h ∈ Finset.Icc 1 (cubicCutoff N),
        middleWeight H h *
          ∑ s ∈ S,
            ‖reciprocalExactSample h N s.2.1 s.2.2 -
              cubicShellTaylorSample N s.1 h s.2.1 s.2.2‖ ≤
      1 / (N : ℝ) :=
  cubic_general_weight_error_le_inv N Y hN hY S hS hinj (middleWeight H)
    (fun h _ => middleWeight_le H h)

end ThreeTen
end DirichletDivisor
