import DirichletDivisor.Sladkey.SurvHexLoopConcrete

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- A wider canonical small-index cutoff, using the t/4000 endpoint scale. -/
noncomputable def rootLoopCanonicalXWide (t : ℝ) : ℕ :=
  Nat.ceil (max (Real.sqrt t) (t / 10000))

/--
For t at least 5000 squared, the canonical wide cutoff satisfies the
small-index lower-bound scale conditions and the endpoint bound X ≤ t/4000.
-/
theorem rootLoopCanonicalXWide_spec (t : ℝ)
    (htLarge : 25000000 ≤ t) :
    256 ≤ rootLoopCanonicalXWide t ∧
      (1 / 10000 : ℝ) * t ≤ (rootLoopCanonicalXWide t : ℝ) ∧
      t ≤ (rootLoopCanonicalXWide t : ℝ) ^ 2 ∧
      (rootLoopCanonicalXWide t : ℝ) ≤ t / 4000 := by
  let X : ℕ := rootLoopCanonicalXWide t
  have ht : 0 < t := by linarith
  have htLargeR : (25000000 : ℝ) ≤ t := by exact_mod_cast htLarge
  have h5000sq : (5000 : ℝ) ^ 2 ≤ t := by
    have hsq : (5000 : ℝ) ^ 2 = 25000000 := by norm_num
    rw [hsq]
    exact htLargeR
  have hmaxLow : max (Real.sqrt t) (t / 10000) ≤ (X : ℝ) := by
    dsimp [X, rootLoopCanonicalXWide]
    exact Nat.le_ceil _
  have hceilUp : (X : ℝ) < max (Real.sqrt t) (t / 10000) + 1 := by
    dsimp [X, rootLoopCanonicalXWide]
    exact Nat.ceil_lt_add_one (by positivity)
  have hX256R : (256 : ℝ) ≤ (X : ℝ) := by
    have hratio : (256 : ℝ) ≤ t / 10000 := by
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 10000)).2
      norm_num at htLargeR ⊢
      nlinarith
    exact hratio.trans ((le_max_right _ _).trans hmaxLow)
  have hXt : (1 / 10000 : ℝ) * t ≤ (X : ℝ) := by
    calc
      (1 / 10000 : ℝ) * t = t / 10000 := by ring
      _ ≤ max (Real.sqrt t) (t / 10000) := le_max_right _ _
      _ ≤ (X : ℝ) := hmaxLow
  have hrootLe : Real.sqrt t ≤ (X : ℝ) :=
    (le_max_left _ _).trans hmaxLow
  have hXsq : t ≤ (X : ℝ) ^ 2 := by
    have hrootSq : (Real.sqrt t) ^ 2 = t := Real.sq_sqrt ht.le
    have hrootPow :
        (Real.sqrt t) ^ 2 ≤ (X : ℝ) ^ 2 :=
      pow_le_pow_left₀ (Real.sqrt_nonneg t) hrootLe 2
    rw [hrootSq] at hrootPow
    exact hrootPow
  have hmul : (5000 : ℝ) ^ 2 * t ≤ t * t :=
    mul_le_mul_of_nonneg_right h5000sq ht.le
  have hrootBound : Real.sqrt t ≤ t / 5000 := by
    apply Real.sqrt_le_iff.mpr
    constructor
    · positivity
    · rw [div_pow]
      apply (le_div_iff₀ (by positivity : (0 : ℝ) < (5000 : ℝ) ^ 2)).2
      nlinarith [hmul]
  have hfrac : (1 : ℝ) ≤ t / (4000 * 10000) := by
    apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 4000 * 10000)).2
    norm_num at htLargeR ⊢
    nlinarith
  have hdiff : t / 4000 - t / 10000 = t / (4000 * 10000) := by
    field_simp
    <;> ring
  have hlinear : t / 10000 + 1 ≤ t / 4000 := by
    linarith [hdiff, hfrac]
  have hmaxBound :
      max (Real.sqrt t) (t / 10000) + 1 ≤ t / 4000 := by
    have hmax : max (Real.sqrt t) (t / 10000) ≤ t / 10000 :=
      max_le hrootBound le_rfl
    linarith
  have hXwide : (X : ℝ) ≤ t / 4000 :=
    hceilUp.le.trans hmaxBound
  exact ⟨by exact_mod_cast hX256R, hXt, hXsq, hXwide⟩



/-- The canonical interval leaves a full unit of room for the root numerator
s+1, which is needed by the wide spine entry estimate. -/
theorem rootLoopCanonicalXWide_plus_one_spec (t : ℝ)
    (htLarge : 25000000 ≤ t) :
    (rootLoopCanonicalXWide t : ℝ) + 1 ≤ t / 4000 := by
  have ht : 0 < t := by linarith
  have htLargeR : (25000000 : ℝ) ≤ t := by exact_mod_cast htLarge
  have hrootBound : Real.sqrt t ≤ t / 5000 := by
    apply Real.sqrt_le_iff.mpr
    refine ⟨by positivity, ?_⟩
    have h5000 : (5000 : ℝ) ^ 2 ≤ t := by norm_num at htLargeR ⊢
    have hmul : (5000 : ℝ) ^ 2 * t ≤ t * t :=
      mul_le_mul_of_nonneg_right h5000 ht.le
    apply (le_div_iff₀ (by positivity : (0 : ℝ) < (5000 : ℝ) ^ 2)).2
    nlinarith [hmul]
  have hmax :
      max (Real.sqrt t) (t / 10000) ≤ t / 5000 :=
    max_le hrootBound (by positivity)
  have hceil :
      (rootLoopCanonicalXWide t : ℝ) <
        max (Real.sqrt t) (t / 10000) + 1 := by
    unfold rootLoopCanonicalXWide
    exact Nat.ceil_lt_add_one (by positivity)
  have hroom : t / 5000 + 2 ≤ t / 4000 := by
    have hlarge : (40000 : ℝ) ≤ t := by linarith
    nlinarith
  have hsum :
      (rootLoopCanonicalXWide t : ℝ) + 1 < t / 4000 := by
    calc
      (rootLoopCanonicalXWide t : ℝ) + 1 <
          max (Real.sqrt t) (t / 10000) + 2 := by linarith [hceil]
      _ ≤ t / 5000 + 2 := add_le_add_right hmax 2
      _ ≤ t / 4000 := hroom
  exact hsum.le


/--
The simultaneous square-root and t/4000 scale constraints force t to
exceed 4000 squared. This is the key numerical threshold for the wide
canonical interval.
-/
theorem wideScale_t_ge_16000000 (X : ℕ) (t : ℝ)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ t / 4000) :
    16000000 ≤ t := by
  have hXnonneg : (0 : ℝ) ≤ (X : ℝ) := Nat.cast_nonneg _
  have hXsq : (X : ℝ) ^ 2 ≤ (t / 4000) ^ 2 :=
    pow_le_pow_left₀ hXnonneg hXsmall 2
  have hquot : t ≤ (t / 4000) ^ 2 := hXt2.trans hXsq
  have hprod : t * (4000 : ℝ) ^ 2 ≤ t * t := by
    have hexp : (t / 4000) ^ 2 = t * t / (4000 : ℝ) ^ 2 := by ring
    rw [hexp] at hquot
    exact (le_div_iff₀ (by positivity : (0 : ℝ) < (4000 : ℝ) ^ 2)).1 hquot
  have hK : (4000 : ℝ) ^ 2 ≤ t :=
    le_of_mul_le_mul_left hprod ht
  have hsq : (4000 : ℝ) ^ 2 = 16000000 := by norm_num
  rw [hsq] at hK
  exact hK

/--
The wider endpoint window still forces the real loop's next candidate
past X. The scale conditions imply t ≥ 4000², giving enough room for
the square-root stopping test.
-/
theorem rootCut_of_smallScaleWide
    (n X xmin : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ t / 4000)
    (hxmin : (xmin : ℝ) ≤ 2 * t) :
    xmin < Nat.sqrt (n / (X + 1)) := by
  have htLarge := wideScale_t_ge_16000000 X t ht hXt2 hXsmall
  have hminPlus : (xmin : ℝ) + 1 ≤ 3 * t := by
    have ht1 : (1 : ℝ) ≤ t := by linarith
    linarith
  have hXplus : (X : ℝ) + 1 ≤ t / 3000 := by
    have hroom : (1 : ℝ) ≤ t / 12000 := by
      apply (le_div_iff₀ (by norm_num : (0 : ℝ) < 12000)).2
      linarith
    linarith
  have hminSq : ((xmin : ℝ) + 1) ^ 2 ≤ (3 * t) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hminPlus 2
  have hcap : (3 * t) ^ 2 * (t / 3000) < t ^ 3 := by
    have ht3 : 0 < t ^ 3 := by positivity
    nlinarith [ht3]
  have hprodX :
      (3 * t) ^ 2 * ((X : ℝ) + 1) < t ^ 3 := by
    calc
      (3 * t) ^ 2 * ((X : ℝ) + 1)
          ≤ (3 * t) ^ 2 * (t / 3000) :=
            mul_le_mul_of_nonneg_left hXplus (sq_nonneg (3 * t))
      _ < t ^ 3 := hcap
  have hfinalR :
      ((xmin : ℝ) + 1) ^ 2 * ((X : ℝ) + 1) < (n : ℝ) := by
    calc
      ((xmin : ℝ) + 1) ^ 2 * ((X : ℝ) + 1)
          ≤ (3 * t) ^ 2 * ((X : ℝ) + 1) :=
            mul_le_mul_of_nonneg_right hminSq (by positivity)
      _ < t ^ 3 := hprodX
      _ = (n : ℝ) := hn.symm
  have hfinalN :
      (xmin + 1) ^ 2 * (X + 1) < n := by
    exact_mod_cast hfinalR
  have hdiv : (xmin + 1) ^ 2 ≤ n / (X + 1) := by
    apply (Nat.le_div_iff_mul_le (by omega : 0 < X + 1)).2
    exact hfinalN.le
  have hroot : xmin + 1 ≤ Nat.sqrt (n / (X + 1)) :=
    Nat.le_sqrt'.2 hdiv
  omega

/-- The default top-level loop reaches every index through the wide scale. -/
theorem rootLoopLastRoot_ge_X_of_smallScaleWide
    (n X : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ t / 4000) :
    X ≤ rootLoopLastRoot n (rootLoopXMin n) := by
  have htLarge := wideScale_t_ge_16000000 X t ht hXt2 hXsmall
  have hXmin : (rootLoopXMin n : ℝ) ≤ 2 * t :=
    rootLoopXMin_le_two_t n t hn (by linarith : 4 ≤ t)
  have hXcut := rootCut_of_smallScaleWide n X (rootLoopXMin n)
    t hn ht hXt2 hXsmall hXmin
  have hn9 : 9 ≤ n := by
    have hn9R : (9 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      have h1 : (1 : ℝ) ≤ t := by linarith
      have h2 : t * 1 ≤ t * t := mul_le_mul_of_nonneg_left h1 ht.le
      have h3 : t ^ 2 * 1 ≤ t ^ 2 * t :=
        mul_le_mul_of_nonneg_left h1 (sq_nonneg t)
      nlinarith [h2, h3, htLarge]
    exact_mod_cast hn9R
  exact rootLoop_prefix_of_stop n (rootLoopXMin n)
    (rootLoopLastRoot n (rootLoopXMin n)) X hn9
    (Or.inl (rootLoopLastRoot_stop n (rootLoopXMin n))) hXcut

/-- The wide canonical small-index interval is inside the real loop's
contiguous emitted root range. -/
theorem rootLoopCanonicalXWide_subset_fullRoots
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3)
    (htLarge : 16008001 ≤ t) :
    Finset.Icc 1 (rootLoopCanonicalXWide t) ⊆
      Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)) := by
  have ht : 0 < t := by linarith
  obtain ⟨_, _, hXt2, hXsmall⟩ :=
    rootLoopCanonicalXWide_spec t htLarge
  have hXR : rootLoopCanonicalXWide t ≤
      rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScaleWide n
      (rootLoopCanonicalXWide t) t hn ht hXt2 hXsmall
  intro s hs
  rw [Finset.mem_Icc] at hs ⊢
  exact ⟨hs.1, hs.2.trans hXR⟩

end Sladkey
end DirichletDivisor
