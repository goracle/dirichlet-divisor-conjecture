module

public import DirichletDivisor.FrequencyLocalized.MordellHalfFixedPoint
public import DirichletDivisor.FrequencyLocalized.MordellKernel
public import DirichletDivisor.FrequencyLocalized.ThetaRationalPhase

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point Mordell-kernel word assembled from the two half-lines

The positive and reflected half-line streams are accumulated directly in the
integer Gaussian representation. Their pair is multiplied by the certified
rational phase word for theta = exp(pi*i/4), rounded once, and conjugated.
This is the exact fixed-point data path consumed by the theta boundary term.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Integer Gaussian conjugation. -/
def mordellGFxConj (a : GFx) : GFx :=
  ⟨a.re, -a.im⟩

theorem mordellGFxConj_val (p : ℕ) (a : GFx) :
    GFx.val p (mordellGFxConj a) =
      (starRingEnd ℂ) (GFx.val p a) := by
  apply Complex.ext
  · simp [GFx.val, mordellGFxConj]
  · simp [GFx.val, mordellGFxConj]
    ring

/-- The fixed-point word for the alternating finite E-sum and its signed
recursive-remainder word. Its decoded value is exactly the complex half-line
program. -/
def mordellHalfEffectiveWord
    (K : ℕ) (eHat : ℕ → GFx) (rHat : GFx) : GFx :=
  ⟨2 * (∑ l ∈ Finset.range K, (-1 : ℤ) ^ l * (eHat l).re) +
      (-1 : ℤ) ^ K * rHat.re,
    2 * (∑ l ∈ Finset.range K, (-1 : ℤ) ^ l * (eHat l).im) +
      (-1 : ℤ) ^ K * rHat.im⟩

theorem mordellHalfEffectiveWord_val
    (p K : ℕ) (eHat : ℕ → GFx) (rHat : GFx) :
    GFx.val p (mordellHalfEffectiveWord K eHat rHat) =
      mordellHalfEffectiveFx p K eHat rHat := by
  have hsign (l : ℕ) :
      (-1 : ℂ) ^ l = (↑((-1 : ℤ) ^ l) : ℂ) := by
    norm_cast
  have htermRe (l : ℕ) :
      ((-1 : ℂ) ^ l * GFx.val p (eHat l)).re =
        (((-1 : ℤ) ^ l : ℤ) : ℝ) * (eHat l).re / 2 ^ p := by
    rw [hsign]
    simp [GFx.val, Complex.mul_re]
  have htermIm (l : ℕ) :
      ((-1 : ℂ) ^ l * GFx.val p (eHat l)).im =
        (((-1 : ℤ) ^ l : ℤ) : ℝ) * (eHat l).im / 2 ^ p := by
    rw [hsign]
    simp [GFx.val, Complex.mul_im]
  have hremRe :
      ((-1 : ℂ) ^ K * GFx.val p rHat).re =
        (((-1 : ℤ) ^ K : ℤ) : ℝ) * rHat.re / 2 ^ p := by
    rw [hsign]
    simp [GFx.val, Complex.mul_re]
  have hremIm :
      ((-1 : ℂ) ^ K * GFx.val p rHat).im =
        (((-1 : ℤ) ^ K : ℤ) : ℝ) * rHat.im / 2 ^ p := by
    rw [hsign]
    simp [GFx.val, Complex.mul_im]
  have hsumRe :
      (∑ l ∈ Finset.range K,
          (((-1 : ℤ) ^ l * (eHat l).re : ℤ) : ℝ)) =
        ∑ l ∈ Finset.range K,
          (((-1 : ℤ) ^ l : ℤ) : ℝ) * (eHat l).re := by
    apply Finset.sum_congr rfl
    intro l hl
    push_cast
    <;> ring
  have hsumIm :
      (∑ l ∈ Finset.range K,
          (((-1 : ℤ) ^ l * (eHat l).im : ℤ) : ℝ)) =
        ∑ l ∈ Finset.range K,
          (((-1 : ℤ) ^ l : ℤ) : ℝ) * (eHat l).im := by
    apply Finset.sum_congr rfl
    intro l hl
    push_cast
    <;> ring
  have hsignKRe :
      (((-1 : ℤ) ^ K * rHat.re : ℤ) : ℝ) =
        (((-1 : ℤ) ^ K : ℤ) : ℝ) * rHat.re := by
    push_cast
    <;> ring
  have hsignKIm :
      (((-1 : ℤ) ^ K * rHat.im : ℤ) : ℝ) =
        (((-1 : ℤ) ^ K : ℤ) : ℝ) * rHat.im := by
    push_cast
    <;> ring
  apply Complex.ext
  · change
      ((2 * (∑ l ∈ Finset.range K, (-1 : ℤ) ^ l * (eHat l).re) +
          (-1 : ℤ) ^ K * rHat.re : ℤ) : ℝ) / 2 ^ p =
        2 * ∑ l ∈ Finset.range K,
            ((-1 : ℂ) ^ l * GFx.val p (eHat l)).re +
          ((-1 : ℂ) ^ K * GFx.val p rHat).re
    rw [Int.cast_add, Int.cast_mul, Int.cast_sum, hsumRe, hsignKRe]
    rw [← Finset.sum_div]
    rw [htermRe]
    <;> field_simp
    <;> ring
  · change
      ((2 * (∑ l ∈ Finset.range K, (-1 : ℤ) ^ l * (eHat l).im) +
          (-1 : ℤ) ^ K * rHat.im : ℤ) : ℝ) / 2 ^ p =
        2 * ∑ l ∈ Finset.range K,
            ((-1 : ℂ) ^ l * GFx.val p (eHat l)).im +
          ((-1 : ℂ) ^ K * GFx.val p rHat).im
    rw [Int.cast_add, Int.cast_mul, Int.cast_sum, hsumIm, hsignKIm]
    rw [← Finset.sum_div]
    rw [htermIm]
    <;> field_simp
    <;> ring

/-- The two one-sided integer words paired before multiplication by theta. -/
def mordellHalfPairEffectiveWord
    (K : ℕ) (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx) : GFx :=
  GFx.add (mordellHalfEffectiveWord K ePlus rPlus)
    (mordellHalfEffectiveWord K eMinus rMinus)

theorem mordellHalfPairEffectiveWord_val
    (p K : ℕ) (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx) :
    GFx.val p (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus) =
      mordellHalfPairEffectiveFx p K ePlus eMinus rPlus rMinus := by
  simp [mordellHalfPairEffectiveWord, mordellHalfPairEffectiveFx,
    GFx.val_add, mordellHalfEffectiveWord_val]

/-- The eighth-turn rational phase is exactly the Mordell Gaussian factor
theta = exp(pi*i/4). -/
theorem mordellTheta_eq_unitPhase_eighth :
    mordellTheta = unitPhase (1 / 8 : ℝ) := by
  unfold mordellTheta unitPhase
  congr 1
  push_cast
  ring

/-- Fixed-point rational phase word for the Mordell Gaussian factor. -/
def mordellThetaPhaseFx (q P : ℕ) : GFx :=
  ratUnitPhaseFx q P 1 8

theorem mordellThetaPhaseFx_error
    (q P : ℕ) (hq : 5 ≤ q) (hP : 10 ≤ P) :
    ‖GFx.val (q + 2) (mordellThetaPhaseFx q P) - mordellTheta‖ ≤
      thetaRationalPhaseError q P := by
  have h := ratUnitPhaseFx_error q P 1 8 (by norm_num) hq hP
  simpa [mordellThetaPhaseFx, mordellTheta_eq_unitPhase_eighth,
    thetaRationalPhaseError] using h

/-- Paired fixed-point half-lines, multiplied by the rational theta word and
conjugated into the Mordell-kernel convention. The phase and product are both
computed at scale q+2. -/
def mordellKPairEffectiveWord
    (q P K : ℕ) (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx) : GFx :=
  mordellGFxConj
    (GFx.mulR (q + 2) (mordellThetaPhaseFx q P)
      (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus))

/-- End-to-end kernel error from the two certified half-line words. The
only additional numerical errors are the rational theta phase and the single
rounded Gaussian product. This is the fixed-point kHat interface required
by thetaBoundaryTermFx_error. -/
theorem mordellKPairEffectiveWord_error
    (q P K : ℕ) (τ u : ℝ)
    (hτ : 0 < τ) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx)
    (εPlus εMinus B : ℝ)
    (hPlus :
      ‖mordellHalfEffectiveFx (q + 2) K ePlus rPlus -
          mordellHalf (2 * τ) u‖ ≤ εPlus)
    (hMinus :
      ‖mordellHalfEffectiveFx (q + 2) K eMinus rMinus -
          mordellHalf (2 * τ) (-u)‖ ≤ εMinus)
    (hB :
      ‖mordellHalf (2 * τ) u + mordellHalf (2 * τ) (-u)‖ ≤ B) :
    ‖GFx.val (q + 2)
        (mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus) -
        mordellK τ u‖ ≤
      1 / 2 ^ (q + 2) +
        (1 + thetaRationalPhaseError q P) * (εPlus + εMinus) +
          thetaRationalPhaseError q P * B := by
  let p : ℕ := q + 2
  let η : ℝ := thetaRationalPhaseError q P
  let Hhat : ℂ := mordellHalfPairEffectiveFx p K ePlus eMinus rPlus rMinus
  let H : ℂ := mordellHalf (2 * τ) u + mordellHalf (2 * τ) (-u)
  let θhat : ℂ := GFx.val p (mordellThetaPhaseFx q P)
  have hpair := mordellHalfPairEffectiveFx_error
    p K 0 (2 * τ) u ePlus eMinus rPlus rMinus εPlus εMinus hPlus hMinus
  have hpair' : ‖Hhat - H‖ ≤ εPlus + εMinus := by
    simpa [Hhat, H, p] using hpair
  have hphase0 := mordellThetaPhaseFx_error q P hq hP
  have hphase : ‖θhat - mordellTheta‖ ≤ η := by
    simpa [θhat, η, p] using hphase0
  have hη : 0 ≤ η := by
    dsimp [η, thetaRationalPhaseError]
    positivity
  have hθnorm : ‖mordellTheta‖ = 1 := by
    rw [mordellTheta_eq_unitPhase_eighth]
    exact unitPhase_norm _
  have hθhatNorm : ‖θhat‖ ≤ 1 + η := by
    calc
      ‖θhat‖ = ‖(θhat - mordellTheta) + mordellTheta‖ := by
        congr 1
        ring
      _ ≤ ‖θhat - mordellTheta‖ + ‖mordellTheta‖ := norm_add_le _ _
      _ ≤ η + 1 := add_le_add hphase (le_of_eq hθnorm)
      _ = 1 + η := by ring
  have hprod : ‖θhat * Hhat - mordellTheta * H‖ ≤
      (1 + η) * (εPlus + εMinus) + η * B := by
    have hsplit :
        θhat * Hhat - mordellTheta * H =
          θhat * (Hhat - H) + (θhat - mordellTheta) * H := by ring
    rw [hsplit]
    calc
      ‖θhat * (Hhat - H) + (θhat - mordellTheta) * H‖
          ≤ ‖θhat * (Hhat - H)‖ +
              ‖(θhat - mordellTheta) * H‖ := norm_add_le _ _
      _ = ‖θhat‖ * ‖Hhat - H‖ +
            ‖θhat - mordellTheta‖ * ‖H‖ := by
              rw [norm_mul, norm_mul]
      _ ≤ (1 + η) * (εPlus + εMinus) + η * B := by
            have h1 := mul_le_mul hθhatNorm hpair'
              (norm_nonneg _) (by positivity)
            have h2 := mul_le_mul hphase hB (norm_nonneg _) hη
            exact add_le_add h1 h2
  have hpairWord :
      GFx.val p (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus) =
        Hhat := by
    simpa [Hhat, p] using
      mordellHalfPairEffectiveWord_val p K ePlus eMinus rPlus rMinus
  have hround0 := GFx.mulR_error p (mordellThetaPhaseFx q P)
    (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus)
  have hround :
      ‖GFx.val p
          (GFx.mulR p (mordellThetaPhaseFx q P)
            (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus)) -
          θhat * Hhat‖ ≤ 1 / 2 ^ p := by
    simpa [θhat, hpairWord, p] using hround0
  have hσ : 0 < 2 * τ := by linarith
  have htarget :
      mordellK τ u =
        (starRingEnd ℂ) (mordellTheta * H) := by
    unfold mordellK
    rw [mordellInt_split (2 * τ) u hσ]
  have hconjNorm :
      ‖GFx.val p
          (mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus) -
          mordellK τ u‖ =
        ‖GFx.val p
            (GFx.mulR p (mordellThetaPhaseFx q P)
              (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus)) -
          mordellTheta * H‖ := by
    rw [mordellKPairEffectiveWord, mordellGFxConj_val, htarget,
      ← map_sub, RCLike.norm_conj]
  calc
    ‖GFx.val p
        (mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus) -
        mordellK τ u‖
        = ‖GFx.val p
            (GFx.mulR p (mordellThetaPhaseFx q P)
              (mordellHalfPairEffectiveWord K ePlus eMinus rPlus rMinus)) -
          mordellTheta * H‖ := hconjNorm
    _ ≤ 1 / 2 ^ p + ((1 + η) * (εPlus + εMinus) + η * B) := by
      exact (norm_sub_le_norm_sub_add_norm_sub _ _ _).trans
        (add_le_add hround hprod)
    _ = 1 / 2 ^ (q + 2) +
          (1 + thetaRationalPhaseError q P) * (εPlus + εMinus) +
            thetaRationalPhaseError q P * B := by
      simp [η, p]
      <;> ring


/-- Direct theta-boundary certificate from the two fixed-point half-line
streams. The paired kernel word supplies the kHat approximation, and the
same half-line sum bound controls the exact kernel magnitude because
mordellTheta has unit norm. -/
theorem mordellThetaBoundaryTermPairEffectiveFx_error
    (q P S D m n K : ℕ) (z τ : ℝ)
    (hz : ThetaZRat S z) (hτRat : ThetaTauRat D τ)
    (hτpos : 0 < τ) (hq : 5 ≤ q) (hP : 10 ≤ P)
    (ePlus eMinus : ℕ → GFx) (rPlus rMinus : GFx)
    (εPlus εMinus B : ℝ)
    (hPlus :
      ‖mordellHalfEffectiveFx (q + 2) K ePlus rPlus -
          mordellHalf (2 * τ)
            (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2)‖ ≤ εPlus)
    (hMinus :
      ‖mordellHalfEffectiveFx (q + 2) K eMinus rMinus -
          mordellHalf (2 * τ)
            (-(z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2))‖ ≤ εMinus)
    (hB :
      ‖mordellHalf (2 * τ)
          (z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2) +
        mordellHalf (2 * τ)
          (-(z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2))‖ ≤ B) :
    ‖GFx.val (q + 2)
        (thetaBoundaryTermFx q P S D m n z τ hz hτRat
          (mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus)) -
        thetaBoundary (mordellK τ) z τ m n‖ ≤
      1 / 2 ^ (q + 2) +
        (1 / 2) *
          (1 / 2 ^ (q + 2) +
            (1 + thetaRationalPhaseError q P) *
              (1 / 2 ^ (q + 2) +
                (1 + thetaRationalPhaseError q P) *
                  (εPlus + εMinus) +
                thetaRationalPhaseError q P * B) +
            thetaRationalPhaseError q P * B) := by
  let u : ℝ := z + (2 * (n : ℝ) - 1) * τ - (m : ℝ) + 1 / 2
  let δK : ℝ :=
    1 / 2 ^ (q + 2) +
      (1 + thetaRationalPhaseError q P) * (εPlus + εMinus) +
        thetaRationalPhaseError q P * B
  have hkernel :=
    mordellKPairEffectiveWord_error q P K τ u hτpos hq hP
      ePlus eMinus rPlus rMinus εPlus εMinus B
      (by simpa [u] using hPlus)
      (by simpa [u] using hMinus)
      (by simpa [u] using hB)
  have hk :
      ‖GFx.val (q + 2)
          (mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus) -
        mordellK τ u‖ ≤ δK := by
    simpa [δK] using hkernel
  have hK :
      ‖mordellK τ u‖ ≤ B := by
    unfold mordellK
    rw [mordellInt_split (2 * τ) u (by linarith),
      RCLike.norm_conj, norm_mul, mordellTheta_eq_unitPhase_eighth,
      unitPhase_norm, one_mul]
    simpa [u] using hB
  have hboundary := thetaBoundaryTermFx_error q P S D m n z τ
    (mordellK τ)
    (mordellKPairEffectiveWord q P K ePlus eMinus rPlus rMinus)
    hz hτRat hq hP δK B hk (by simpa [u] using hK)
  simpa [δK, thetaRationalPhaseError] using hboundary

end ThreeTen
end DirichletDivisor
