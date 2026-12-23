module

public import DirichletDivisor.FrequencyLocalized.AiryDegenerate

@[expose] public section

set_option linter.style.whitespace false

/-!
# The perturbative regime with bounded `η4` (no root hypotheses)

Hiary's (5.27) regime has `|c| Δ² < 1/Λ`, `Δ = O(K1)`, `η4 = O(1)`.  There the quadratic coefficient
of every recentred piece is `η4' = 3 c t0 + η4`, bounded by `3|c|Δ + H` whenever `|η4| ≤ H` and the
window lies in `[0, Δ]`, regardless of where the critical points of `φ` are.  So the uniform-piece
evaluator needs no case analysis on the roots:

`airyApprox_bounded`: for any real `c`, `|η4| ≤ H`, `0 ≤ A ≤ B ≤ Δ`, the integral over `[A, B]` is
`ε`-approximable by the explicit sum of `airyPieceApprox`, using `pieceCountW` pieces and
`pieceDeg` Taylor terms.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def pieceCountW (W A B : ℝ) : ℕ :=
  ⌈(B - A) * max 1 (2 * Real.pi * W)⌉₊ + 1

theorem pieceCountW_spec (W A B : ℝ) (hAB : A ≤ B) :
    0 < pieceCountW W A B ∧
      (B - A) / (pieceCountW W A B : ℝ) ≤ 1 ∧
      2 * Real.pi * W * ((B - A) / (pieceCountW W A B : ℝ)) ≤ 1 := by
  set K := max 1 (2 * Real.pi * W) with hK
  set P := pieceCountW W A B with hP
  refine ⟨Nat.succ_pos _, ?_⟩
  have hK1 : 1 ≤ K := le_max_left _ _
  have hK2 : 2 * Real.pi * W ≤ K := le_max_right _ _
  have hPpos : (0 : ℝ) < P := by exact_mod_cast Nat.succ_pos _
  have hPgt : (B - A) * K < P := by
    have : (B - A) * K ≤ (⌈(B - A) * K⌉₊ : ℝ) := Nat.le_ceil _
    rw [hP]; unfold pieceCountW
    push_cast
    linarith
  have hh0 : 0 ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) hPpos.le
  have hhK : (B - A) / (P : ℝ) * K ≤ 1 := by
    rw [div_mul_eq_mul_div, div_le_one hPpos]
    exact hPgt.le
  have hh1 : (B - A) / (P : ℝ) ≤ 1 := by nlinarith
  refine ⟨hh1, ?_⟩
  calc 2 * Real.pi * W * ((B - A) / (P : ℝ)) = (B - A) / (P : ℝ) * (2 * Real.pi * W) := by ring
    _ ≤ (B - A) / (P : ℝ) * K := mul_le_mul_of_nonneg_left hK2 hh0
    _ ≤ 1 := hhK

theorem airyApprox_bounded (c η4 η3 η0 H Δ A B ε : ℝ) (j : ℕ)
    (hε : 0 < ε) (hH : |η4| ≤ H) (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ) :
    AiryApprox c η4 η3 η0 j A B ε := by
  have hΔ : 0 ≤ Δ := by linarith
  have hH0 : 0 ≤ H := (abs_nonneg _).trans hH
  set W := |c| + 3 * |c| * Δ + H with hW
  have hW0 : 0 ≤ W := by positivity
  obtain ⟨hP0, hh1, hph⟩ := pieceCountW_spec W A B hAB
  set P := pieceCountW W A B with hP
  have hPpos : (0 : ℝ) < P := by exact_mod_cast hP0
  set h := (B - A) / (P : ℝ) with hh
  have hh0 : 0 ≤ h := div_nonneg (by linarith) hPpos.le
  have hPh : (P : ℝ) * h = B - A := by rw [hh]; field_simp
  set C := (Δ + h) ^ j * (B - A) with hCdef
  have hC : 0 ≤ C := mul_nonneg (pow_nonneg (add_nonneg hΔ hh0) j) (by linarith)
  obtain ⟨hn0, hE⟩ := pieceDeg_spec C ε hC hε
  set n := pieceDeg C ε with hn
  have hE0 : 0 ≤ ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by positivity
  have hx : ∀ k : ℕ, A + (k : ℝ) * h ≤ A + ((k + 1 : ℕ) : ℝ) * h := by
    intro k; push_cast; linarith
  have hxk : ∀ k : ℕ, k < P → 0 ≤ A + (k : ℝ) * h ∧ A + (k : ℝ) * h ≤ Δ := by
    intro k hk
    have hkP : (k : ℝ) ≤ P := by exact_mod_cast hk.le
    have h1 : (k : ℝ) * h ≤ (P : ℝ) * h := mul_le_mul_of_nonneg_right hkP hh0
    constructor
    · have := mul_nonneg (Nat.cast_nonneg k : (0 : ℝ) ≤ k) hh0
      linarith
    · linarith
  have hM : ∀ k < P, ∀ u ∈ Set.Icc ((A + (k : ℝ) * h) - (A + (k : ℝ) * h))
      (A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h)), |u| ≤ h := by
    intro k _ u hu
    obtain ⟨h1, h2⟩ := hu
    have e0 : (A + (k : ℝ) * h) - (A + (k : ℝ) * h) = 0 := sub_self _
    have e1 : A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h) = h := by push_cast; ring
    rw [e0] at h1
    rw [e1] at h2
    rw [abs_of_nonneg h1]
    exact h2
  have hz : ∀ k < P, ∀ u ∈ Set.Icc ((A + (k : ℝ) * h) - (A + (k : ℝ) * h))
      (A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h)),
      2 * Real.pi * |c * u ^ 3 + (3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2| ≤ 1 := by
    intro k hk u hu
    obtain ⟨h1, h2⟩ := hu
    have e0 : (A + (k : ℝ) * h) - (A + (k : ℝ) * h) = 0 := sub_self _
    have e1 : A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h) = h := by push_cast; ring
    rw [e0] at h1
    rw [e1] at h2
    obtain ⟨hk0, hkΔ⟩ := hxk k hk
    have hη' : |3 * c * (A + (k : ℝ) * h) + η4| ≤ 3 * |c| * Δ + H := by
      calc |3 * c * (A + (k : ℝ) * h) + η4| ≤ |3 * c * (A + (k : ℝ) * h)| + |η4| := abs_add_le _ _
        _ ≤ 3 * |c| * Δ + H := by
            apply add_le_add _ hH
            rw [abs_mul, abs_mul, abs_of_nonneg hk0, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
            calc 3 * |c| * (A + (k : ℝ) * h) ≤ 3 * |c| * Δ :=
                  mul_le_mul_of_nonneg_left hkΔ (by positivity)
              _ = 3 * |c| * Δ := rfl
    have e1' : |c * u ^ 3 + (3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2| ≤
        |c| * h ^ 3 + (3 * |c| * Δ + H) * h ^ 2 := by
      calc _ ≤ |c * u ^ 3| + |(3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2| := abs_add_le _ _
        _ = |c| * u ^ 3 + |3 * c * (A + (k : ℝ) * h) + η4| * u ^ 2 := by
            rw [abs_mul, abs_mul, abs_of_nonneg (pow_nonneg h1 3),
              abs_of_nonneg (pow_nonneg h1 2)]
        _ ≤ |c| * h ^ 3 + (3 * |c| * Δ + H) * h ^ 2 :=
            add_le_add (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h1 h2 3) (abs_nonneg c))
              (mul_le_mul hη' (pow_le_pow_left₀ h1 h2 2) (by positivity) (by positivity))
    have hh3 : h ^ 3 ≤ h ^ 2 := by nlinarith [pow_nonneg hh0 2]
    calc 2 * Real.pi * |c * u ^ 3 + (3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2|
        ≤ 2 * Real.pi * (|c| * h ^ 3 + (3 * |c| * Δ + H) * h ^ 2) :=
          mul_le_mul_of_nonneg_left e1' (by positivity)
      _ ≤ 2 * Real.pi * (W * h ^ 2) := by
          apply mul_le_mul_of_nonneg_left _ (by positivity)
          rw [hW]
          nlinarith [mul_le_mul_of_nonneg_left hh3 (abs_nonneg c)]
      _ = h * (2 * Real.pi * W * h) := by ring
      _ ≤ 1 * 1 := mul_le_mul hh1 hph (by positivity) (by norm_num)
      _ = 1 := by norm_num
  have key := airy_pieces_approx c η4 η3 η0 j n P hn0 (fun k : ℕ => A + (k : ℝ) * h)
    (fun k : ℕ => A + (k : ℝ) * h) (fun _ => h) hx hM hz
  have hx0 : A + ((0 : ℕ) : ℝ) * h = A := by simp
  have hxP : A + (P : ℝ) * h = B := by rw [hPh]; ring
  simp only [hx0, hxP] at key
  refine ⟨_, key.trans ?_⟩
  calc _ ≤ ∑ k ∈ Finset.range P, (Δ + h) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) * h := by
        refine Finset.sum_le_sum (fun k hk => ?_)
        obtain ⟨hk0, hkΔ⟩ := hxk k (Finset.mem_range.mp hk)
        have e1 : |A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h)| = h := by
          rw [show A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h) = h by push_cast; ring]
          exact abs_of_nonneg hh0
        rw [e1]
        refine mul_le_mul_of_nonneg_right ?_ hh0
        refine mul_le_mul_of_nonneg_right ?_ hE0
        rw [abs_of_nonneg hk0]
        exact pow_le_pow_left₀ (by linarith) (by linarith) j
    _ = C * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, hCdef]
        rw [show (P : ℝ) * ((Δ + h) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) * h) =
          (Δ + h) ^ j * ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) * ((P : ℝ) * h) by ring, hPh]
        ring
    _ ≤ ε := hE

end ThreeTen
end DirichletDivisor
