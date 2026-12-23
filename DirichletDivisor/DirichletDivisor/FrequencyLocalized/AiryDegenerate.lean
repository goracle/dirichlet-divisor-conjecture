module

public import DirichletDivisor.FrequencyLocalized.AiryPieces
public import DirichletDivisor.FrequencyLocalized.AiryDispatch

@[expose] public section

set_option linter.style.whitespace false

/-!
# The degenerate (below-threshold) Airy regime via uniform pieces

`airyApprox_degenerate`: for `c > 0` and `φ'` with real roots `r1 ≤ r2` (any strength), if the
window `[A, B] ⊂ [0, Δ]` and the roots lie in `[-Δ, Δ]`, then cutting `[A, B]` into `P` equal pieces
of length `h` with `2π c h² (h + 6Δ) ≤ 1` and using `n = pieceDeg` Taylor terms gives an `ε`-approximation.
`pieceCount` chooses `P`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem two_pow_le_two_factorial (n : ℕ) : 2 ^ n ≤ 2 * n.factorial := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [pow_succ, Nat.factorial_succ]
    cases k with
    | zero => simp
    | succ k' =>
      nlinarith [Nat.zero_le (k' * (k' + 1).factorial), Nat.factorial_pos (k' + 1)]

/-- Number of Taylor terms for accuracy `ε` relative to scale `C`. -/
noncomputable def pieceDeg (C ε : ℝ) : ℕ := (Nat.log 2 ⌈4 * C / ε⌉₊).succ

theorem pieceDeg_spec (C ε : ℝ) (hC : 0 ≤ C) (hε : 0 < ε) :
    0 < pieceDeg C ε ∧
      C * (((pieceDeg C ε).succ : ℝ) * (((pieceDeg C ε).factorial : ℝ) * (pieceDeg C ε))⁻¹) ≤ ε := by
  set n := pieceDeg C ε with hn
  have hn0 : 0 < n := by rw [hn]; exact Nat.succ_pos _
  refine ⟨hn0, ?_⟩
  have hlt : ⌈4 * C / ε⌉₊ < 2 ^ n := by
    rw [hn]; unfold pieceDeg
    exact Nat.lt_pow_succ_log_self (by norm_num) _
  have h4 : 4 * C / ε ≤ (2 : ℝ) ^ n := by
    have h1 : 4 * C / ε ≤ (⌈4 * C / ε⌉₊ : ℝ) := Nat.le_ceil _
    have h2 : (⌈4 * C / ε⌉₊ : ℝ) ≤ (2 : ℝ) ^ n := by exact_mod_cast hlt.le
    exact h1.trans h2
  have hfac : (2 : ℝ) ^ n ≤ 2 * (n.factorial : ℝ) := by exact_mod_cast two_pow_le_two_factorial n
  have hnr : (1 : ℝ) ≤ n := by exact_mod_cast hn0
  have hfpos : (0 : ℝ) < (n.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos n
  have hE : ((n.succ : ℝ)) * (((n.factorial : ℝ)) * n)⁻¹ ≤ 4 / 2 ^ n := by
    rw [← div_eq_mul_inv, div_le_div_iff₀ (by positivity) (by positivity)]
    have h1 : (n.succ : ℝ) ≤ 2 * n := by
      push_cast; linarith
    calc (n.succ : ℝ) * 2 ^ n ≤ (2 * n) * (2 * (n.factorial : ℝ)) :=
          mul_le_mul h1 hfac (by positivity) (by positivity)
      _ = 4 * ((n.factorial : ℝ) * n) := by ring
  have h2n : (0 : ℝ) < 2 ^ n := by positivity
  calc C * ((n.succ : ℝ) * (((n.factorial : ℝ)) * n)⁻¹) ≤ C * (4 / 2 ^ n) :=
        mul_le_mul_of_nonneg_left hE hC
    _ = (4 * C) / 2 ^ n := by ring
    _ ≤ ε := by
        rw [div_le_iff₀ h2n]
        rw [div_le_iff₀ hε] at h4
        linarith

/-- Number of equal pieces. -/
noncomputable def pieceCount (c Δ A B : ℝ) : ℕ :=
  ⌈(B - A) * max 1 (2 * Real.pi * c * (1 + 6 * Δ))⌉₊ + 1

theorem pieceCount_spec (c Δ A B : ℝ) (hc : 0 < c) (hΔ : 0 ≤ Δ) (hAB : A ≤ B) :
    0 < pieceCount c Δ A B ∧
      2 * Real.pi * c * ((B - A) / (pieceCount c Δ A B : ℝ)) ^ 2 *
        ((B - A) / (pieceCount c Δ A B : ℝ) + 6 * Δ) ≤ 1 := by
  set K := max 1 (2 * Real.pi * c * (1 + 6 * Δ)) with hK
  set P := pieceCount c Δ A B with hP
  refine ⟨Nat.succ_pos _, ?_⟩
  have hπ := Real.pi_pos
  have hK1 : 1 ≤ K := le_max_left _ _
  have hK2 : 2 * Real.pi * c * (1 + 6 * Δ) ≤ K := le_max_right _ _
  have hPpos : (0 : ℝ) < P := by exact_mod_cast Nat.succ_pos _
  have hPgt : (B - A) * K < P := by
    have : (B - A) * K ≤ (⌈(B - A) * K⌉₊ : ℝ) := Nat.le_ceil _
    rw [hP]; unfold pieceCount
    push_cast
    linarith
  set h := (B - A) / (P : ℝ) with hh
  have hh0 : 0 ≤ h := div_nonneg (by linarith) hPpos.le
  have hhK : h * K ≤ 1 := by
    rw [hh, div_mul_eq_mul_div, div_le_one hPpos]
    exact hPgt.le
  have hh1 : h ≤ 1 := by nlinarith
  have hc2 : 0 ≤ 2 * Real.pi * c := by positivity
  have hA : 2 * Real.pi * c * h * (1 + 6 * Δ) ≤ 1 := by
    calc 2 * Real.pi * c * h * (1 + 6 * Δ) = h * (2 * Real.pi * c * (1 + 6 * Δ)) := by ring
      _ ≤ h * K := mul_le_mul_of_nonneg_left hK2 hh0
      _ ≤ 1 := hhK
  calc 2 * Real.pi * c * h ^ 2 * (h + 6 * Δ)
      ≤ 2 * Real.pi * c * h ^ 2 * (1 + 6 * Δ) := by
        apply mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    _ = h * (2 * Real.pi * c * h * (1 + 6 * Δ)) := by ring
    _ ≤ 1 * 1 := mul_le_mul hh1 hA (by positivity) (by norm_num)
    _ = 1 := by norm_num

/-- **Degenerate regime.** -/
theorem airyApprox_degenerate (c η4 η3 η0 r1 r2 Δ A B ε : ℝ) (j : ℕ) (hc : 0 < c)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hε : 0 < ε)
    (hA : 0 ≤ A) (hAB : A ≤ B) (hBΔ : B ≤ Δ) (hr1 : |r1| ≤ Δ) (hr2 : |r2| ≤ Δ) :
    AiryApprox c η4 η3 η0 j A B ε := by
  have hΔ : 0 ≤ Δ := by linarith
  obtain ⟨hP0, hph⟩ := pieceCount_spec c Δ A B hc hΔ hAB
  set P := pieceCount c Δ A B with hP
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
    have hb : |A + (k : ℝ) * h - (r1 + r2) / 2| ≤ 2 * Δ := by
      have := abs_le.mp hr1
      have := abs_le.mp hr2
      rw [abs_le]
      constructor <;> linarith [abs_le.mp hr1, abs_le.mp hr2]
    have hη' : |3 * c * (A + (k : ℝ) * h) + η4| ≤ 6 * c * Δ := by
      have : 3 * c * (A + (k : ℝ) * h) + η4 = 3 * c * (A + (k : ℝ) * h - (r1 + r2) / 2) := by
        rw [hη4]; ring
      rw [this, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 3 * c)]
      calc 3 * c * |A + (k : ℝ) * h - (r1 + r2) / 2| ≤ 3 * c * (2 * Δ) :=
            mul_le_mul_of_nonneg_left hb (by positivity)
        _ = 6 * c * Δ := by ring
    have e1' : |c * u ^ 3 + (3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2| ≤
        c * h ^ 3 + 6 * c * Δ * h ^ 2 := by
      calc _ ≤ |c * u ^ 3| + |(3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2| := abs_add_le _ _
        _ = c * u ^ 3 + |3 * c * (A + (k : ℝ) * h) + η4| * u ^ 2 := by
            rw [abs_mul, abs_mul, abs_of_pos hc, abs_of_nonneg (pow_nonneg h1 3),
              abs_of_nonneg (pow_nonneg h1 2)]
        _ ≤ c * h ^ 3 + 6 * c * Δ * h ^ 2 :=
            add_le_add (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ h1 h2 3) hc.le)
              (mul_le_mul hη' (pow_le_pow_left₀ h1 h2 2) (by positivity) (by positivity))
    calc 2 * Real.pi * |c * u ^ 3 + (3 * c * (A + (k : ℝ) * h) + η4) * u ^ 2|
        ≤ 2 * Real.pi * (c * h ^ 3 + 6 * c * Δ * h ^ 2) :=
          mul_le_mul_of_nonneg_left e1' (by positivity)
      _ = 2 * Real.pi * c * h ^ 2 * (h + 6 * Δ) := by ring
      _ ≤ 1 := hph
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
