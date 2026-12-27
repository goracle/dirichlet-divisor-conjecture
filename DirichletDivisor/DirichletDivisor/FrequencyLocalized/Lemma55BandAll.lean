module

public import DirichletDivisor.FrequencyLocalized.Lemma55FamilyValue
public import DirichletDivisor.FrequencyLocalized.Lemma55SmallBetaExplicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for every `β > 0`, explicit value
The large-`β` condition selects `lemma55BandVal`; otherwise `smallBetaVal` at the closed-form
parameters `P = ⌈K⌉+1`, `T = ⌈4π β w²⌉`, `N = ⌈4π(1 + 2βw)⌉`.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The large-`β` regime (`θ = -1`). -/
def IsLargeBeta (β K ε : ℝ) (j : ℕ) : Prop :=
  4 * Real.sqrt β ≤ K ∧ 64 * K ^ (2 * j + 6) ≤ ε ^ 2 * (K * Real.sqrt β)

open Classical in
noncomputable def bandValAll (η α β c K w ε εA : ℝ) (j R m : ℕ) : ℂ :=
  if IsLargeBeta β K ε j then lemma55BandVal η α β (-1) c K w εA j
  else smallBetaVal c 0 η 0 α (-1) β w 1 K εA (sLo K α (-1) (1 + 2 * |β| * w))
    (sHi K α (-1) (1 + 2 * |β| * w)) j R m (⌈K⌉₊ + 1) ⌈4 * Real.pi * |β| * w ^ 2⌉₊
    ⌈4 * Real.pi * (1 + 2 * |β| * w)⌉₊

open Classical in
noncomputable def bandErrAll (η α β c K w ε εA : ℝ) (j R m : ℕ) : ℝ :=
  if IsLargeBeta β K ε j then lemma55LargeErrAbs β (-1) K w (quadCut β (-1) K) ε εA j
  else smallBetaErr α (-1) β w 1 K εA (sLo K α (-1) (1 + 2 * |β| * w))
    (sHi K α (-1) (1 + 2 * |β| * w)) j R m (⌈K⌉₊ + 1) ⌈4 * Real.pi * |β| * w ^ 2⌉₊
    ⌈4 * Real.pi * (1 + 2 * |β| * w)⌉₊

theorem quadOuterLin_eq (η α β θ c w : ℝ) (j : ℕ) (y : ℝ) :
    quadOuterTermLin η α β θ c w j y =
      ((y : ℂ) ^ j * airyPhase c 0 η 0 y) * ∫ x in (0 : ℝ)..w, quadPhase (α - θ * y) β (x : ℂ) := by
  unfold quadOuterTermLin airyPhase
  simp

theorem lemma55_band_all (η α β c K w ε εA : ℝ) (j R m : ℕ) (hβ : 0 < β) (hK : 0 < K)
    (hw : 0 ≤ w) (hε : 0 < ε) (hεA : 0 < εA) :
    ‖(∫ y in (0 : ℝ)..K, quadOuterTermLin η α β (-1) c w j y) - bandValAll η α β c K w ε εA j R m‖ ≤
      bandErrAll η α β c K w ε εA j R m := by
  unfold bandValAll bandErrAll
  by_cases hL : IsLargeBeta β K ε j
  · rw [if_pos hL, if_pos hL]
    have := lemma55_band_value η α β (-1) c K w ε εA j hβ hK (by norm_num) hw hε hεA
      (by simpa using hL.1) (by simpa using hL.2)
    simpa using this
  · rw [if_neg hL, if_neg hL]
    have hP : 0 < ⌈K⌉₊ + 1 := Nat.succ_pos _
    have hPK : K / ((⌈K⌉₊ + 1 : ℕ) : ℝ) ≤ 1 := by
      rw [div_le_one (by positivity)]
      push_cast
      linarith [Nat.le_ceil K]
    have hT : 4 * Real.pi * |β| * w ^ 2 ≤ ((⌈4 * Real.pi * |β| * w ^ 2⌉₊ : ℕ) : ℝ) + 1 := by
      linarith [Nat.le_ceil (4 * Real.pi * |β| * w ^ 2)]
    have hN : 4 * Real.pi * (1 + 2 * |β| * w) ≤
        ((⌈4 * Real.pi * (1 + 2 * |β| * w)⌉₊ : ℕ) : ℝ) + 1 := by
      linarith [Nat.le_ceil (4 * Real.pi * (1 + 2 * |β| * w))]
    have h := lemma55_small_beta_explicit c 0 η 0 α (-1) β w 1 K εA j R m (⌈K⌉₊ + 1)
      ⌈4 * Real.pi * |β| * w ^ 2⌉₊ ⌈4 * Real.pi * (1 + 2 * |β| * w)⌉₊ (by norm_num) hK.le hw
      le_rfl hP hεA hPK hT hN
    have hfun : (∫ y in (0 : ℝ)..K, quadOuterTermLin η α β (-1) c w j y) =
        ∫ y in (0:ℝ)..K, ((y : ℂ) ^ j * airyPhase c 0 η 0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α - (-1) * y) β (x : ℂ) :=
      intervalIntegral.integral_congr (fun y _ => quadOuterLin_eq η α β (-1) c w j y)
    rw [hfun]
    exact h

end ThreeTen
end DirichletDivisor
