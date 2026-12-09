module

public import DirichletDivisor.ThreeTen.UniversalPhase

set_option linter.style.whitespace false

@[expose] public section

/-!
# All derivatives of the universal phase `f̂(z) = −z²/(1 + δz)`

These are Hörmander's uniformity hypotheses for the rescaled B-process phase
(`UniversalPhase.lean`), on `X = (−3, 3)` with `0 < δ ≤ 1/8` (so `1 + δz ≥ 5/8`).

* `fhat1` / `hasDerivAt_fhat1` : `f̂' = −z(2+δz)/(1+δz)²` and `f̂'' = −2/(1+δz)³`;
* `Pj δ j z = (−1)^{j+3} (j+2)! δ^j (1+δz)^{−(j+3)}`, `hasDerivAt_Pj : (Pj j)' = Pj (j+1)`;
* `iteratedDeriv_fhat` : `f̂^{(j+2)}(z) = Pj δ j z` wherever `1 + δz > 0`;
* `fhat_iteratedDeriv_bound` : `|f̂^{(m)}(z)| ≤ 32 (m+2)! 2^{m+3}` on `(−3, 3)`, every `m`;
* `fhat_contDiffOn` : `f̂ ∈ C^∞` on `(−3, 3)`.

All bounds are independent of `n, N, ν, δ`, so one Hörmander constant serves every row.
-/

namespace DirichletDivisor
namespace ThreeTen

open Filter Topology

/-- `f̂'(z) = −z(2 + δz)/(1 + δz)²`. -/
noncomputable def fhat1 (δ z : ℝ) : ℝ := -(z * (2 + δ * z)) / (1 + δ * z) ^ 2

/-- `f̂^{(j+2)}(z) = (−1)^{j+3} (j+2)! δ^j ((1+δz)^{j+3})⁻¹`. -/
noncomputable def Pj (δ : ℝ) (j : ℕ) (z : ℝ) : ℝ :=
  (-1) ^ (j + 3) * ((j + 2).factorial : ℝ) * δ ^ j * ((1 + δ * z) ^ (j + 3))⁻¹

theorem hasDerivAt_affine (δ z : ℝ) : HasDerivAt (fun y : ℝ => 1 + δ * y) δ z := by
  have h := ((hasDerivAt_id' z).const_mul δ).const_add 1
  rwa [mul_one] at h

theorem Pj_zero (δ z : ℝ) : Pj δ 0 z = -2 / (1 + δ * z) ^ 3 := by
  unfold Pj
  norm_num [Nat.factorial] <;> ring

/-- `f̂'' = −2/(1+δz)³ = Pj δ 0`. -/
theorem hasDerivAt_fhat1 (δ z : ℝ) (hz : 1 + δ * z ≠ 0) :
    HasDerivAt (fhat1 δ) (Pj δ 0 z) z := by
  have hnum : HasDerivAt (fun y : ℝ => -(y * (2 + δ * y))) (-(1 * (2 + δ * z) + z * (δ * 1))) z :=
    ((hasDerivAt_id' z).mul (((hasDerivAt_id' z).const_mul δ).const_add 2)).neg
  have hden0 := (hasDerivAt_pow 2 (1 + δ * z)).comp z (hasDerivAt_affine δ z)
  have hden : HasDerivAt (fun y : ℝ => (1 + δ * y) ^ 2) ((2 : ℕ) * (1 + δ * z) ^ (2 - 1) * δ) z :=
    hden0
  rw [show 2 - 1 = 1 by norm_num] at hden
  have h := hnum.div hden (pow_ne_zero 2 hz)
  rw [Pj_zero]
  unfold fhat1
  convert h using 1
  all_goals first
    | rfl
    | (field_simp; ring)
    | (simp only [Pi.div_apply]; field_simp; ring)

theorem factorial_step (j : ℕ) :
    ((j + 1 + 2).factorial : ℝ) = ((j : ℝ) + 3) * ((j + 2).factorial : ℝ) := by
  rw [show j + 1 + 2 = (j + 2) + 1 by ring, Nat.factorial_succ]
  push_cast
  ring

/-- `(Pj j)' = Pj (j+1)`. -/
theorem hasDerivAt_Pj (δ : ℝ) (j : ℕ) (z : ℝ) (hz : 1 + δ * z ≠ 0) :
    HasDerivAt (Pj δ j) (Pj δ (j + 1) z) z := by
  have hp0 := (hasDerivAt_pow (j + 3) (1 + δ * z)).comp z (hasDerivAt_affine δ z)
  have hp : HasDerivAt (fun y : ℝ => (1 + δ * y) ^ (j + 3))
      (((j + 3 : ℕ) : ℝ) * (1 + δ * z) ^ (j + 3 - 1) * δ) z :=
    hp0
  rw [show j + 3 - 1 = j + 2 by omega] at hp
  have hi := hp.inv (pow_ne_zero (j + 3) hz)
  have hk := hi.const_mul ((-1) ^ (j + 3) * ((j + 2).factorial : ℝ) * δ ^ j)
  have hfun : Pj δ j = fun y => (-1) ^ (j + 3) * ((j + 2).factorial : ℝ) * δ ^ j
      * ((1 + δ * y) ^ (j + 3))⁻¹ := by
    funext y
    rfl
  rw [hfun]
  convert hk using 1
  unfold Pj
  rw [factorial_step]
  have hz3 : (1 + δ * z) ^ (j + 3) ≠ 0 := pow_ne_zero _ hz
  field_simp
  push_cast
  ring

/-- `{z : 0 < 1 + δz}` is open. -/
theorem isOpen_pos_affine (δ : ℝ) : IsOpen {z : ℝ | 0 < 1 + δ * z} :=
  isOpen_lt continuous_const (by fun_prop)

/-- `f̂' = fhat1` near any point with `1 + δz > 0`. -/
theorem deriv_fhat_eventually (δ z : ℝ) (hz : 0 < 1 + δ * z) :
    deriv (fhat δ) =ᶠ[𝓝 z] fhat1 δ := by
  filter_upwards [(isOpen_pos_affine δ).mem_nhds hz] with y hy
  exact (hasDerivAt_fhat δ y (ne_of_gt hy)).deriv

/-- **All higher derivatives.**  `f̂^{(j+2)}(z) = Pj δ j z` wherever `1 + δz > 0`. -/
theorem iteratedDeriv_fhat (δ : ℝ) (j : ℕ) :
    ∀ z : ℝ, 0 < 1 + δ * z → iteratedDeriv (j + 2) (fhat δ) z = Pj δ j z := by
  induction j with
  | zero =>
    intro z hz
    show iteratedDeriv (0 + 1 + 1) (fhat δ) z = Pj δ 0 z
    rw [iteratedDeriv_succ, iteratedDeriv_succ, iteratedDeriv_zero]
    rw [(deriv_fhat_eventually δ z hz).deriv_eq]
    exact (hasDerivAt_fhat1 δ z (ne_of_gt hz)).deriv
  | succ j ih =>
    intro z hz
    show iteratedDeriv ((j + 2) + 1) (fhat δ) z = Pj δ (j + 1) z
    rw [iteratedDeriv_succ]
    have hev : iteratedDeriv (j + 2) (fhat δ) =ᶠ[𝓝 z] Pj δ j := by
      filter_upwards [(isOpen_pos_affine δ).mem_nhds hz] with y hy
      exact ih y hy
    rw [hev.deriv_eq]
    exact (hasDerivAt_Pj δ j z (ne_of_gt hz)).deriv

/-- On `(−3, 3)` with `0 ≤ δ ≤ 1/8`: `1 + δz ≥ 5/8`. -/
theorem affine_ge (δ z : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 8) (hz : z ∈ Set.Ioo (-3 : ℝ) 3) :
    5 / 8 ≤ 1 + δ * z ∧ 1 + δ * z ≤ 11 / 8 := by
  obtain ⟨h1, h2⟩ := hz
  constructor
  · nlinarith [mul_nonneg hδ0 (by linarith : (0 : ℝ) ≤ z + 3)]
  · nlinarith [mul_nonneg hδ0 (by linarith : (0 : ℝ) ≤ 3 - z)]

theorem Pj_bound (δ : ℝ) (j : ℕ) (z : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 8)
    (hz : z ∈ Set.Ioo (-3 : ℝ) 3) :
    |Pj δ j z| ≤ ((j + 2).factorial : ℝ) * 2 ^ (j + 3) := by
  obtain ⟨hA, _⟩ := affine_ge δ z hδ0 hδ hz
  have hpos : 0 < 1 + δ * z := by linarith
  have hhalf : ((1 : ℝ) / 2) ^ (j + 3) ≤ (1 + δ * z) ^ (j + 3) :=
    pow_le_pow_left₀ (by norm_num) (by linarith) (j + 3)
  have hinv : ((1 + δ * z) ^ (j + 3))⁻¹ ≤ (2 : ℝ) ^ (j + 3) := by
    have := inv_anti₀ (by positivity) hhalf
    rwa [one_div, inv_pow, inv_inv] at this
  have hδj : δ ^ j ≤ 1 := pow_le_one₀ hδ0 (by linarith)
  have hδj0 : 0 ≤ δ ^ j := pow_nonneg hδ0 j
  have hinv0 : 0 ≤ ((1 + δ * z) ^ (j + 3))⁻¹ := by positivity
  have hfac : (0 : ℝ) ≤ ((j + 2).factorial : ℝ) := Nat.cast_nonneg _
  have hneg : |(-1 : ℝ) ^ (j + 3)| = 1 := by simp
  unfold Pj
  rw [mul_assoc, mul_assoc, abs_mul, hneg, one_mul,
    abs_of_nonneg (mul_nonneg hfac (mul_nonneg hδj0 hinv0))]
  calc ((j + 2).factorial : ℝ) * (δ ^ j * ((1 + δ * z) ^ (j + 3))⁻¹)
      ≤ ((j + 2).factorial : ℝ) * (1 * (2 : ℝ) ^ (j + 3)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul hδj hinv hinv0 zero_le_one) hfac
    _ = ((j + 2).factorial : ℝ) * 2 ^ (j + 3) := by ring

theorem fhat_bound0 (δ z : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 8) (hz : z ∈ Set.Ioo (-3 : ℝ) 3) :
    |fhat δ z| ≤ 32 := by
  obtain ⟨hA, _⟩ := affine_ge δ z hδ0 hδ hz
  obtain ⟨h1, h2⟩ := hz
  have hpos : 0 < 1 + δ * z := by linarith
  unfold fhat
  rw [abs_div, abs_neg, abs_of_pos hpos, div_le_iff₀ hpos]
  have hzz : |z * z| ≤ 9 := by
    rw [abs_mul]
    have h3 : |z| ≤ 3 := abs_le.mpr ⟨by linarith, by linarith⟩
    have := mul_le_mul h3 h3 (abs_nonneg z) (by norm_num)
    linarith
  linarith

theorem fhat1_bound (δ z : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 8) (hz : z ∈ Set.Ioo (-3 : ℝ) 3) :
    |fhat1 δ z| ≤ 32 := by
  obtain ⟨hA, hB⟩ := affine_ge δ z hδ0 hδ hz
  obtain ⟨h1, h2⟩ := hz
  have hpos : 0 < (1 + δ * z) ^ 2 := pow_pos (by linarith) 2
  have hsq : (25 : ℝ) / 64 ≤ (1 + δ * z) ^ 2 := by
    have := mul_le_mul hA hA (by norm_num) (by linarith)
    nlinarith
  have habs : |z| ≤ 3 := abs_le.mpr ⟨by linarith, by linarith⟩
  have h2dz : |2 + δ * z| ≤ 3 := abs_le.mpr ⟨by linarith, by linarith⟩
  unfold fhat1
  rw [abs_div, abs_neg, abs_mul, abs_of_pos hpos, div_le_iff₀ hpos]
  nlinarith [mul_le_mul habs h2dz (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 3),
    abs_nonneg z, abs_nonneg (2 + δ * z)]

theorem one_le_fact_pow (m : ℕ) : (1 : ℝ) ≤ ((m + 2).factorial : ℝ) * 2 ^ (m + 3) := by
  have h1 : (1 : ℝ) ≤ ((m + 2).factorial : ℝ) := by
    exact_mod_cast Nat.one_le_iff_ne_zero.mpr (Nat.factorial_ne_zero _)
  have h2 : (1 : ℝ) ≤ 2 ^ (m + 3) := one_le_pow₀ (by norm_num)
  nlinarith

/-- **Uniform derivative bound.**  `|f̂^{(m)}(z)| ≤ 32 (m+2)! 2^{m+3}` on `(−3, 3)`. -/
theorem fhat_iteratedDeriv_bound (δ : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 8) (m : ℕ) (z : ℝ)
    (hz : z ∈ Set.Ioo (-3 : ℝ) 3) :
    |iteratedDeriv m (fhat δ) z| ≤ 32 * ((m + 2).factorial : ℝ) * 2 ^ (m + 3) := by
  have hpos : 0 < 1 + δ * z := by linarith [(affine_ge δ z hδ0 hδ hz).1]
  match m with
  | 0 =>
    have hbig := one_le_fact_pow 0
    rw [iteratedDeriv_zero]
    have := fhat_bound0 δ z hδ0 hδ hz
    nlinarith
  | 1 =>
    have hbig := one_le_fact_pow 1
    rw [iteratedDeriv_one, (hasDerivAt_fhat δ z (ne_of_gt hpos)).deriv]
    have := fhat1_bound δ z hδ0 hδ hz
    unfold fhat1 at this
    nlinarith
  | j + 2 =>
    have hbig := one_le_fact_pow (j + 2)
    rw [iteratedDeriv_fhat δ j z hpos]
    have hP := Pj_bound δ j z hδ0 hδ hz
    have hfac : ((j + 2).factorial : ℝ) ≤ ((j + 2 + 2).factorial : ℝ) := by
      exact_mod_cast Nat.factorial_le (by omega)
    have hpow : (2 : ℝ) ^ (j + 3) ≤ 2 ^ (j + 2 + 3) :=
      pow_le_pow_right₀ (by norm_num) (by omega)
    have hprod : ((j + 2).factorial : ℝ) * 2 ^ (j + 3)
        ≤ ((j + 2 + 2).factorial : ℝ) * 2 ^ (j + 2 + 3) :=
      mul_le_mul hfac hpow (by positivity) (by positivity)
    nlinarith

/-- `f̂` is `C^∞` on `(−3, 3)` (for `0 ≤ δ ≤ 1/8`). -/
theorem fhat_contDiffOn (δ : ℝ) (hδ0 : 0 ≤ δ) (hδ : δ ≤ 1 / 8) (n : WithTop ℕ∞) :
    ContDiffOn ℝ n (fhat δ) (Set.Ioo (-3 : ℝ) 3) := by
  have hnum : ContDiffOn ℝ n (fun y : ℝ => -(y * y)) (Set.Ioo (-3 : ℝ) 3) :=
    ((contDiff_id.mul contDiff_id).neg).contDiffOn
  have hden : ContDiffOn ℝ n (fun y : ℝ => 1 + δ * y) (Set.Ioo (-3 : ℝ) 3) :=
    (contDiff_const.add (contDiff_const.mul contDiff_id)).contDiffOn
  have h := hnum.div hden (fun y hy => by
    have := (affine_ge δ y hδ0 hδ hy).1
    show 1 + δ * y ≠ 0
    exact ne_of_gt (by linarith))
  exact h

end ThreeTen
end DirichletDivisor
