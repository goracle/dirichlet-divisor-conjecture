module

public import DirichletDivisor.ThreeTen.ReciprocalBlockParameters

set_option linter.style.whitespace false

@[expose] public section

/-!
# Instantiate reciprocal-envelope parameters on balanced shells

The block length is the actual floor-defined value from
ReciprocalBlockParameters.lean.  The q₂ key is the existing nonnegative
nearest-integer key.  The q₁ coefficient is negative, so its nearest-integer
key is defined as minus the natural floor of the positive coefficient plus
one half.  This avoids any ambiguity about signed rounding or ties.

On a shell H N^(1/4) ≤ X ≤ B, with h ≤ H, these choices give
0 ≤ lambda ≤ 1, |beta| ≤ 1, and both coefficient-rounding errors ≤ 1/2.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Magnitude of the linear coefficient in the reciprocal phase. -/
noncomputable def reciprocalLinearMagnitudeCoefficient
    (h N K B : ℕ) : ℝ :=
  ((h : ℝ) * (N : ℝ) * (K : ℝ)) / (B : ℝ) ^ 2

/-- Signed nearest-integer key for the negative linear coefficient. -/
noncomputable def reciprocalLinearRoundedKey
    (h N K B : ℕ) : ℤ :=
  -((Nat.floor
    (reciprocalLinearMagnitudeCoefficient h N K B + 1 / 2)) : ℤ)

/-- The linear coefficient is rounded to within one half. -/
theorem reciprocalLinearRoundedKey_error_le
    (h N K B : ℕ) :
    |-(reciprocalLinearMagnitudeCoefficient h N K B) -
        (reciprocalLinearRoundedKey h N K B : ℝ)| ≤ 1 / 2 := by
  let c := reciprocalLinearMagnitudeCoefficient h N K B
  let f := Nat.floor (c + 1 / 2)
  have hc : 0 ≤ c := by
    dsimp [c, reciprocalLinearMagnitudeCoefficient]
    positivity
  have hfloor : (f : ℝ) ≤ c + 1 / 2 := by
    dsimp [f]
    exact Nat.floor_le (by linarith)
  have hlt : c + 1 / 2 < (f : ℝ) + 1 := by
    dsimp [f]
    exact Nat.lt_floor_add_one (c + 1 / 2)
  have hround : |(f : ℝ) - c| ≤ 1 / 2 := by
    rw [abs_le]
    constructor <;> linarith
  have hkey :
      (reciprocalLinearRoundedKey h N K B : ℝ) = -(f : ℝ) := by
    simp [reciprocalLinearRoundedKey, f, c]
  rw [hkey]
  convert hround using 1 <;> ring

/-- The fourth-root scale has fourth power exactly N. -/
theorem reciprocalQuarterScale_fourth (N : ℕ) :
    reciprocalQuarterScale N ^ 4 = (N : ℝ) := by
  calc
    reciprocalQuarterScale N ^ 4 =
        (reciprocalQuarterScale N ^ 2) ^ 2 := by ring
    _ = Real.sqrt (N : ℝ) ^ 2 := by
      rw [reciprocalQuarterScale_sq]
    _ = (N : ℝ) :=
      Real.sq_sqrt (Nat.cast_nonneg N)

/-- For N ≥ 1, the fourth-root block scale is at least one. -/
theorem reciprocalQuarterScale_ge_one (N : ℕ) (hN : 1 ≤ N) :
    1 ≤ reciprocalQuarterScale N := by
  have hNreal : (1 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
  unfold reciprocalQuarterScale
  apply Real.one_le_sqrt.2
  exact Real.one_le_sqrt.2 hNreal

/-- The actual floor-defined block length is no larger than B/R
whenever the shell starts at X and X ≤ B. -/
theorem reciprocalBlockLength_le_B_div_scale
    (N X B : ℕ) (hN : 0 < N) (hXB : X ≤ B) :
    (reciprocalBlockLength N X : ℝ) ≤
      (B : ℝ) / reciprocalQuarterScale N := by
  have hblock := reciprocalBlockLength_le N X hN
  have hXBreal : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hRpos := reciprocalQuarterScale_pos N hN
  calc
    (reciprocalBlockLength N X : ℝ)
        ≤ (X : ℝ) / reciprocalQuarterScale N := hblock
    _ ≤ (B : ℝ) / reciprocalQuarterScale N :=
      div_le_div_of_nonneg_right hXBreal hRpos.le

/-- The beta numerator is bounded by B⁴ from the balanced-shell lower
endpoint.  The proof exposes the useful cancellation
H·N·(B/R)³ = (H·R)·B³, using R⁴=N. -/
theorem reciprocalHarmonicNumerator_le_fourth_power
    (N X B : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B) :
    (reciprocalHarmonicCutoff N : ℝ) * (N : ℝ) *
        ((reciprocalBlockLength N X : ℝ) ^ 3) ≤
      (B : ℝ) ^ 4 := by
  have hNpos : 0 < N := by omega
  have hN1 : 1 ≤ N := by omega
  have hRpos := reciprocalQuarterScale_pos N hNpos
  have hRfour := reciprocalQuarterScale_fourth N
  have hHtwo := reciprocalHarmonicCutoff_ge_two N hN1
  have hHpos : 0 < reciprocalHarmonicCutoff N := by omega
  have hHreal : 0 < (reciprocalHarmonicCutoff N : ℝ) := by
    exact_mod_cast hHpos
  have hXpos : (0 : ℝ) < X := by
    have hscale : 0 < (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N := mul_pos hHreal hRpos
    exact lt_of_lt_of_le hscale hXlower
  have hBpos : (0 : ℝ) < B := by
    have hXBreal : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
    exact lt_of_lt_of_le hXpos hXBreal
  have hHRleB :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (B : ℝ) :=
    hXlower.trans (by exact_mod_cast hXB)
  have hKbound := reciprocalBlockLength_le_B_div_scale N X B hNpos hXB
  have hKnonneg : 0 ≤ (reciprocalBlockLength N X : ℝ) := by positivity
  have hBdiv_nonneg :
      0 ≤ (B : ℝ) / reciprocalQuarterScale N := by positivity
  have hKpow :
      (reciprocalBlockLength N X : ℝ) ^ 3 ≤
        ((B : ℝ) / reciprocalQuarterScale N) ^ 3 := by
    gcongr
  have hmain :
      (reciprocalHarmonicCutoff N : ℝ) * (N : ℝ) *
          (reciprocalBlockLength N X : ℝ) ^ 3
        ≤ (reciprocalHarmonicCutoff N : ℝ) * (N : ℝ) *
          ((B : ℝ) / reciprocalQuarterScale N) ^ 3 :=
    mul_le_mul_of_nonneg_left hKpow (by positivity)
  calc
    (reciprocalHarmonicCutoff N : ℝ) * (N : ℝ) *
        (reciprocalBlockLength N X : ℝ) ^ 3
        ≤ (reciprocalHarmonicCutoff N : ℝ) * (N : ℝ) *
          ((B : ℝ) / reciprocalQuarterScale N) ^ 3 := hmain
    _ = ((reciprocalHarmonicCutoff N : ℝ) *
          reciprocalQuarterScale N) * (B : ℝ) ^ 3 := by
      rw [← hRfour]
      field_simp [hRpos.ne']
      <;> ring
    _ ≤ (B : ℝ) * (B : ℝ) ^ 3 :=
      mul_le_mul_of_nonneg_right hHRleB (by positivity)
    _ = (B : ℝ) ^ 4 := by ring

/-- All normalized reciprocal-envelope parameters are now instantiated
from the floor-defined block and the actual rounded table keys. -/
theorem reciprocalBalancedEnvelopeParameterBounds
    (N X h B : ℕ)
    (hN : 2 ^ 36 ≤ N)
    (hXlower :
      (reciprocalHarmonicCutoff N : ℝ) *
        reciprocalQuarterScale N ≤ (X : ℝ))
    (hXB : X ≤ B)
    (hh : h ≤ reciprocalHarmonicCutoff N) :
    let K := reciprocalBlockLength N X
    let q₁ := reciprocalLinearRoundedKey h N K B
    let q₂ := reciprocalQuadraticRoundedIntKey h N K B
    0 ≤ (K : ℝ) / (B : ℝ) ∧
    (K : ℝ) / (B : ℝ) ≤ 1 ∧
    |(h : ℝ) * (N : ℝ) * (K : ℝ) ^ 3 / (B : ℝ) ^ 4| ≤ 1 ∧
    |-(h : ℝ) * (N : ℝ) * (K : ℝ) / (B : ℝ) ^ 2 - (q₁ : ℝ)| ≤ 1 / 2 ∧
    |(h : ℝ) * (N : ℝ) * (K : ℝ) ^ 2 / (B : ℝ) ^ 3 - (q₂ : ℝ)| ≤ 1 / 2 := by
  dsimp
  have hNpos : 0 < N := by omega
  have hN1 : 1 ≤ N := by omega
  have hHpos : 0 < reciprocalHarmonicCutoff N :=
    Nat.lt_of_lt_of_le (by norm_num) (reciprocalHarmonicCutoff_ge_two N hN1)
  have hXposR :
      (0 : ℝ) < X := by
    have hscale : 0 <
        (reciprocalHarmonicCutoff N : ℝ) * reciprocalQuarterScale N :=
      mul_pos (by exact_mod_cast hHpos)
        (reciprocalQuarterScale_pos N hNpos)
    exact lt_of_lt_of_le hscale hXlower
  have hBposR : (0 : ℝ) < B := by
    exact lt_of_lt_of_le hXposR (by exact_mod_cast hXB)
  have hRpos := reciprocalQuarterScale_pos N hNpos
  have hRone := reciprocalQuarterScale_ge_one N hN1
  have hKbound := reciprocalBlockLength_le N X hNpos
  have hXBreal : (X : ℝ) ≤ (B : ℝ) := by exact_mod_cast hXB
  have hKleB : (reciprocalBlockLength N X : ℝ) ≤ (B : ℝ) := by
    calc
      (reciprocalBlockLength N X : ℝ)
          ≤ (X : ℝ) / reciprocalQuarterScale N := hKbound
      _ ≤ (X : ℝ) := div_le_self (by positivity) hRone
      _ ≤ (B : ℝ) := hXBreal
  have hlamNonneg :
      0 ≤ (reciprocalBlockLength N X : ℝ) / (B : ℝ) := by positivity
  have hlamLe :
      (reciprocalBlockLength N X : ℝ) / (B : ℝ) ≤ 1 := by
    apply (div_le_iff₀ hBposR).2
    simpa using hKleB
  have hnum := reciprocalHarmonicNumerator_le_fourth_power
    N X B hN hXlower hXB
  have hhreal : (h : ℝ) ≤ (reciprocalHarmonicCutoff N : ℝ) := by
    exact_mod_cast hh
  have hbetaNonneg :
      0 ≤ (h : ℝ) * (N : ℝ) *
        (reciprocalBlockLength N X : ℝ) ^ 3 / (B : ℝ) ^ 4 := by
    positivity
  have hbetaLe :
      (h : ℝ) * (N : ℝ) *
        (reciprocalBlockLength N X : ℝ) ^ 3 / (B : ℝ) ^ 4 ≤ 1 := by
    apply (div_le_iff₀ (pow_pos hBposR 4)).2
    have hnum' :
        (h : ℝ) * (N : ℝ) *
            (reciprocalBlockLength N X : ℝ) ^ 3 ≤
          (reciprocalHarmonicCutoff N : ℝ) * (N : ℝ) *
            (reciprocalBlockLength N X : ℝ) ^ 3 :=
      mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_right hhreal (by positivity))
        (by positivity)
    have hnum'' := hnum'.trans hnum
    simpa only [one_mul] using hnum''
  have hq₁error := reciprocalLinearRoundedKey_error_le
    h N (reciprocalBlockLength N X) B
  have hq₂error := reciprocalQuadraticRoundedKey_error_le
    h N (reciprocalBlockLength N X) B
  have hq₂cast :
      ((reciprocalQuadraticRoundedIntKey h N
        (reciprocalBlockLength N X) B : ℤ) : ℝ) =
        (reciprocalQuadraticRoundedKey h N
          (reciprocalBlockLength N X) B : ℝ) := by
    simp [reciprocalQuadraticRoundedIntKey]
  refine ⟨hlamNonneg, hlamLe, ?_, ?_, ?_⟩
  · rw [abs_of_nonneg hbetaNonneg]
    exact hbetaLe
  · have hq₁error' :
        |-( (h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ)) /
            (B : ℝ) ^ 2 +
          (Nat.floor
            (reciprocalLinearMagnitudeCoefficient h N
              (reciprocalBlockLength N X) B + 1 / 2) : ℝ)| ≤ 1 / 2 := by
      convert hq₁error using 1 <;>
        simp only [reciprocalLinearMagnitudeCoefficient] <;> ring
    exact hq₁error'
  · have hq₂error' :
        |(h : ℝ) * (N : ℝ) * (reciprocalBlockLength N X : ℝ) ^ 2 /
            (B : ℝ) ^ 3 -
          (reciprocalQuadraticRoundedKey h N
            (reciprocalBlockLength N X) B : ℝ)| ≤ 1 / 2 := by
      rw [abs_sub_comm]
      exact hq₂error
    simpa [reciprocalQuadraticCoefficient,
      reciprocalQuadraticRoundedIntKey] using hq₂error'

end ThreeTen
end DirichletDivisor
