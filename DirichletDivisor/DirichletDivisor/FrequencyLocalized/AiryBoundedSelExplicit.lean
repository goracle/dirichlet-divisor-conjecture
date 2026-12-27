module

public import DirichletDivisor.FrequencyLocalized.AiryBoundedSel

@[expose] public section

set_option linter.style.whitespace false

/-!
# The bounded-`η4` evaluator, with its value and parameters explicit
`airyEvalSel` is the explicit finite sum computed by `airyApprox_bounded_sel`; its parameters
`P, n, nm` are the closed forms charged by `airyBoundedSelOps`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

noncomputable def airySelW (c η4 Δ : ℝ) (H : ℝ) : ℝ := |c| + 3 * |c| * Δ + H
noncomputable def airySelP (c Δ H A B : ℝ) : ℕ := pieceCountW (|c| + 3 * |c| * Δ + H) A B
noncomputable def airySelH (c Δ H A B : ℝ) : ℝ := (B - A) / (airySelP c Δ H A B : ℝ)
noncomputable def airySelN (c Δ H A B ε : ℝ) (j : ℕ) : ℕ :=
  pieceDeg ((Δ + airySelH c Δ H A B) ^ j * (B - A)) (ε / 2)
noncomputable def airySelNm (c Δ H A B ε : ℝ) (j : ℕ) : ℕ :=
  pieceDeg ((1 + Δ) ^ j * Real.exp (2 * Real.pi * (|c| + 3 * |c| * Δ + H)) * (B - A)) (ε / 2)

/-- The explicit value of the bounded-`η4` Airy evaluator. -/
noncomputable def airyEvalSel (c η4 η3 η0 H Δ A B ε : ℝ) (j : ℕ) : ℂ :=
  ∑ k ∈ Finset.range (airySelP c Δ H A B),
    airyPieceApproxSel c η4 η3 η0 (A + (k : ℝ) * airySelH c Δ H A B)
      (A + (k : ℝ) * airySelH c Δ H A B) (A + ((k + 1 : ℕ) : ℝ) * airySelH c Δ H A B)
      (airySelH c Δ H A B) j (airySelN c Δ H A B ε j) (airySelNm c Δ H A B ε j)

theorem airyEvalSel_spec (c η4 η3 η0 H Δ A B ε : ℝ) (j : ℕ)
    (hε : 0 < ε) (hH : |η4| ≤ H) (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ) :
    ‖(∫ y in A..B, airyPhaseTerm c η4 η3 η0 j y) - airyEvalSel c η4 η3 η0 H Δ A B ε j‖ ≤ ε := by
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
  set E := Real.exp (2 * Real.pi * W) with hE
  have hE0 : 0 < E := Real.exp_pos _
  set C1 := (Δ + h) ^ j * (B - A) with hC1def
  set C2 := (1 + Δ) ^ j * E * (B - A) with hC2def
  have hC1 : 0 ≤ C1 := mul_nonneg (pow_nonneg (add_nonneg hΔ hh0) j) (by linarith)
  have hC2 : 0 ≤ C2 := by
    rw [hC2def]
    exact mul_nonneg (mul_nonneg (pow_nonneg (by linarith) j) hE0.le) (by linarith)
  have hε2 : 0 < ε / 2 := by linarith
  obtain ⟨hn0, hEn⟩ := pieceDeg_spec C1 (ε / 2) hC1 hε2
  obtain ⟨hnm0, hEnm⟩ := pieceDeg_spec C2 (ε / 2) hC2 hε2
  set n := pieceDeg C1 (ε / 2) with hn
  set nm := pieceDeg C2 (ε / 2) with hnm
  set Tn : ℝ := ((n.succ : ℝ) * ((n.factorial : ℝ) * n)⁻¹) with hTn
  set Tm : ℝ := ((nm.succ : ℝ) * ((nm.factorial : ℝ) * nm)⁻¹) with hTm
  have hTn0 : 0 ≤ Tn := by rw [hTn]; positivity
  have hTm0 : 0 ≤ Tm := by rw [hTm]; positivity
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
  have hMk : ∀ k < P, ∀ u ∈ Set.Icc ((A + (k : ℝ) * h) - (A + (k : ℝ) * h))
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
            exact mul_le_mul_of_nonneg_left hkΔ (by positivity)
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
  have key := airy_pieces_approx_sel c η4 η3 η0 j n nm P hn0 hnm0
    (fun k : ℕ => A + (k : ℝ) * h) (fun k : ℕ => A + (k : ℝ) * h) (fun _ => h) hx hMk
    (fun _ _ => hh1) hz
  have hx0 : A + ((0 : ℕ) : ℝ) * h = A := by simp
  have hxP : A + (P : ℝ) * h = B := by rw [hPh]; ring
  simp only [hx0, hxP] at key
  refine le_trans (le_of_eq ?_) (key.trans ?_)
  · rfl
  have hstep : ∀ k ∈ Finset.range P,
      (((|A + (k : ℝ) * h| + h) ^ j * Tn) * |A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h)| +
        (1 + |A + (k : ℝ) * h|) ^ j *
          (Real.exp (2 * Real.pi * (|c| + |3 * c * (A + (k : ℝ) * h) + η4|)) *
            (Tm * |A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h)|))) ≤
      ((Δ + h) ^ j * Tn + (1 + Δ) ^ j * E * Tm) * h := by
    intro k hk
    obtain ⟨hk0, hkΔ⟩ := hxk k (Finset.mem_range.mp hk)
    have e1 : |A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h)| = h := by
      rw [show A + ((k + 1 : ℕ) : ℝ) * h - (A + (k : ℝ) * h) = h by push_cast; ring]
      exact abs_of_nonneg hh0
    rw [e1, abs_of_nonneg hk0]
    have hb1 : (A + (k : ℝ) * h + h) ^ j ≤ (Δ + h) ^ j :=
      pow_le_pow_left₀ (by linarith) (by linarith) j
    have hb2 : (1 + (A + (k : ℝ) * h)) ^ j ≤ (1 + Δ) ^ j :=
      pow_le_pow_left₀ (by linarith) (by linarith) j
    have hb3 : Real.exp (2 * Real.pi * (|c| + |3 * c * (A + (k : ℝ) * h) + η4|)) ≤ E := by
      rw [hE]
      apply Real.exp_le_exp.2
      have hη' : |3 * c * (A + (k : ℝ) * h) + η4| ≤ 3 * |c| * Δ + H := by
        calc |3 * c * (A + (k : ℝ) * h) + η4| ≤ |3 * c * (A + (k : ℝ) * h)| + |η4| := abs_add_le _ _
          _ ≤ 3 * |c| * Δ + H := by
              apply add_le_add _ hH
              rw [abs_mul, abs_mul, abs_of_nonneg hk0, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
              exact mul_le_mul_of_nonneg_left hkΔ (by positivity)
      have hπ : (0 : ℝ) ≤ 2 * Real.pi := by positivity
      rw [hW]
      nlinarith
    have hfirst : (A + (k : ℝ) * h + h) ^ j * Tn * h ≤ (Δ + h) ^ j * Tn * h := by
      apply mul_le_mul_of_nonneg_right _ hh0
      exact mul_le_mul_of_nonneg_right hb1 hTn0
    have hsecond : (1 + (A + (k : ℝ) * h)) ^ j *
        (Real.exp (2 * Real.pi * (|c| + |3 * c * (A + (k : ℝ) * h) + η4|)) * (Tm * h)) ≤
        (1 + Δ) ^ j * (E * (Tm * h)) := by
      apply mul_le_mul hb2 (mul_le_mul_of_nonneg_right hb3 (by positivity))
        (by positivity) (by positivity)
    calc (A + (k : ℝ) * h + h) ^ j * Tn * h +
          (1 + (A + (k : ℝ) * h)) ^ j *
            (Real.exp (2 * Real.pi * (|c| + |3 * c * (A + (k : ℝ) * h) + η4|)) * (Tm * h))
        ≤ (Δ + h) ^ j * Tn * h + (1 + Δ) ^ j * (E * (Tm * h)) := add_le_add hfirst hsecond
      _ = ((Δ + h) ^ j * Tn + (1 + Δ) ^ j * E * Tm) * h := by ring
  calc _ ≤ ∑ _k ∈ Finset.range P, ((Δ + h) ^ j * Tn + (1 + Δ) ^ j * E * Tm) * h :=
        Finset.sum_le_sum hstep
    _ = C1 * Tn + C2 * Tm := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, hC1def, hC2def]
        rw [show (P : ℝ) * (((Δ + h) ^ j * Tn + (1 + Δ) ^ j * E * Tm) * h) =
          ((Δ + h) ^ j * Tn + (1 + Δ) ^ j * E * Tm) * ((P : ℝ) * h) by ring, hPh]
        ring
    _ ≤ ε / 2 + ε / 2 := add_le_add hEn hEnm
    _ = ε := by ring

end ThreeTen
end DirichletDivisor
