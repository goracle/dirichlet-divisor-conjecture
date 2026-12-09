module

public import DirichletDivisor.ThreeTen.HadamardL1
public import DirichletDivisor.ThreeTen.QuadraticNormalForm
public import DirichletDivisor.ThreeTen.Oscillatory

set_option linter.style.whitespace false

@[expose] public section

/-!
# Exact window normal form and model stationary phase

The coordinate
  v = (x - x₀) / √(x x₀)
is a global diffeomorphism from (0, ∞) to ℝ.  Its inverse is
  X(v) = x₀ ((v + √(v² + 4))/2)².
For F(x) = -c/x - νx, this coordinate gives the exact phase
F(X(v)) = -2√(cν) - √(cν)v².  Thus a smooth window integral is an exact
constant phase times a compactly supported model chirp integral.  The
Hadamard-chain expansion then supplies its explicit stationary-phase
expansion and remainder, with no Hörmander input.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory

/-- The positive root of t² - v*t - 1 = 0. -/
noncomputable def r (v : ℝ) : ℝ :=
  (v + Real.sqrt (v ^ 2 + 4)) / 2

/-- The inverse Morse coordinate X(v) = x₀ r(v)². -/
noncomputable def X (x0 v : ℝ) : ℝ :=
  x0 * r v ^ 2

/-- The positive Jacobian X'(v) = 2 x₀ r(v)² / √(v²+4). -/
noncomputable def X' (x0 v : ℝ) : ℝ :=
  2 * x0 * r v ^ 2 / Real.sqrt (v ^ 2 + 4)

/-- The forward Morse coordinate vmap(x) = (x-x₀)/√(x x₀). -/
noncomputable def vmap (x0 x : ℝ) : ℝ :=
  (x - x0) / Real.sqrt (x * x0)

theorem r_pos (v : ℝ) : 0 < r v := by
  have hs : (Real.sqrt (v ^ 2 + 4)) ^ 2 = v ^ 2 + 4 :=
    Real.sq_sqrt (by positivity)
  have hlt : |v| < Real.sqrt (v ^ 2 + 4) := by
    by_contra h
    have hle : Real.sqrt (v ^ 2 + 4) ≤ |v| := le_of_not_gt h
    have hp : 0 ≤ (|v| - Real.sqrt (v ^ 2 + 4)) *
        (|v| + Real.sqrt (v ^ 2 + 4)) :=
      mul_nonneg (sub_nonneg.mpr hle)
        (add_nonneg (abs_nonneg v) (Real.sqrt_nonneg _))
    have hfactor :
        (|v| - Real.sqrt (v ^ 2 + 4)) *
          (|v| + Real.sqrt (v ^ 2 + 4))
          = |v| ^ 2 - (Real.sqrt (v ^ 2 + 4)) ^ 2 := by ring
    rw [hfactor] at hp
    nlinarith [hs, sq_abs v]
  have hlow := (abs_lt.mp hlt).1
  unfold r
  linarith

theorem r_quadratic (v : ℝ) : r v ^ 2 - v * r v - 1 = 0 := by
  unfold r
  have hs : (Real.sqrt (v ^ 2 + 4)) ^ 2 = v ^ 2 + 4 :=
    Real.sq_sqrt (by positivity)
  nlinarith [hs]

theorem X_pos (x0 v : ℝ) (hx0 : 0 < x0) : 0 < X x0 v := by
  unfold X
  exact mul_pos hx0 (pow_pos (r_pos v) 2)

theorem Xprime_pos (x0 v : ℝ) (hx0 : 0 < x0) : 0 < X' x0 v := by
  unfold X'
  apply div_pos
  · positivity [r_pos v]
  · exact Real.sqrt_pos.mpr (by positivity)

theorem contDiff_r : ContDiff ℝ ⊤ r := by
  have hbase : ContDiff ℝ ⊤ (fun v : ℝ => v ^ 2 + 4) := by
    fun_prop
  have hroot : ContDiff ℝ ⊤ (fun v : ℝ => Real.sqrt (v ^ 2 + 4)) :=
    hbase.sqrt (fun v => by positivity)
  unfold r
  exact (contDiff_id.add hroot).div_const 2

theorem contDiff_X (x0 : ℝ) : ContDiff ℝ ⊤ (X x0) := by
  unfold X
  exact contDiff_const.mul (contDiff_r.pow 2)

theorem contDiff_X' (x0 : ℝ) : ContDiff ℝ ⊤ (X' x0) := by
  have hroot : ContDiff ℝ ⊤ (fun v : ℝ => Real.sqrt (v ^ 2 + 4)) := by
    have hbase : ContDiff ℝ ⊤ (fun v : ℝ => v ^ 2 + 4) := by
      fun_prop
    exact hbase.sqrt (fun v => by positivity)
  unfold X'
  exact (contDiff_const.mul (contDiff_r.pow 2)).div hroot
    (fun v => (Real.sqrt_pos.mpr (by positivity : 0 < v ^ 2 + 4)).ne')

theorem hasDerivAt_r (v : ℝ) :
    HasDerivAt r (r v / Real.sqrt (v ^ 2 + 4)) v := by
  have hbase : HasDerivAt (fun t : ℝ => t ^ 2 + 4) (2 * v) v := by
    convert ((hasDerivAt_id' v).pow 2).const_add 4 using 1 <;> ring
  have hsqrt := hbase.sqrt (by positivity : v ^ 2 + 4 ≠ 0)
  have hsqrt' : HasDerivAt (fun t : ℝ => Real.sqrt (t ^ 2 + 4))
      (v / Real.sqrt (v ^ 2 + 4)) v := by
    apply hsqrt.congr_deriv
    have hpos : 0 < Real.sqrt (v ^ 2 + 4) :=
      Real.sqrt_pos.mpr (by positivity)
    field_simp [hpos.ne']
    <;> ring
  have hsum : HasDerivAt
      (fun t : ℝ => (t + Real.sqrt (t ^ 2 + 4)) / 2)
      ((1 + v / Real.sqrt (v ^ 2 + 4)) / 2) v :=
    ((hasDerivAt_id' v).add hsqrt').div_const 2
  have hderiv :
      (1 + v / Real.sqrt (v ^ 2 + 4)) / 2 =
        r v / Real.sqrt (v ^ 2 + 4) := by
    unfold r
    have hpos : Real.sqrt (v ^ 2 + 4) ≠ 0 :=
      (Real.sqrt_pos.mpr (by positivity : 0 < v ^ 2 + 4)).ne'
    field_simp [hpos]
    <;> ring
  unfold r
  exact hsum.congr_deriv hderiv

theorem hasDerivAt_X (x0 v : ℝ) : HasDerivAt (X x0) (X' x0 v) v := by
  have hpow : HasDerivAt (fun t : ℝ => r t ^ 2)
      (2 * r v * (r v / Real.sqrt (v ^ 2 + 4))) v := by
    convert (hasDerivAt_r v).pow 2 using 1 <;> norm_num <;> ring
  have hmul := hpow.const_mul x0
  apply hmul.congr_deriv
  unfold X'
  have hpos : Real.sqrt (v ^ 2 + 4) ≠ 0 :=
    (Real.sqrt_pos.mpr (by positivity : 0 < v ^ 2 + 4)).ne'
  field_simp [hpos]
  <;> ring

/-- vmap is the left inverse of X. -/
theorem vmap_X (x0 v : ℝ) (hx0 : 0 < x0) :
    vmap x0 (X x0 v) = v := by
  have hrpos := r_pos v
  have hsqrt : Real.sqrt (X x0 v * x0) = x0 * r v := by
    have hsquare : (x0 * r v) ^ 2 = X x0 v * x0 := by
      simp [X]
      ring
    rw [← hsquare, Real.sqrt_sq (le_of_lt (mul_pos hx0 hrpos))]
  unfold vmap
  rw [hsqrt, X]
  have hx0ne : x0 ≠ 0 := hx0.ne'
  have hrne : r v ≠ 0 := hrpos.ne'
  field_simp [hx0ne, hrne]
  nlinarith [r_quadratic v]

/-- X is the right inverse of vmap on the positive half-line. -/
theorem X_vmap (x0 x : ℝ) (hx0 : 0 < x0) (hx : 0 < x) :
    X x0 (vmap x0 x) = x := by
  let s : ℝ := Real.sqrt (x / x0)
  have hspos : 0 < s := by
    dsimp [s]
    exact Real.sqrt_pos.mpr (div_pos hx hx0)
  have hsquare : s ^ 2 = x / x0 := by
    dsimp [s]
    exact Real.sq_sqrt (div_nonneg hx.le hx0.le)
  have hxfactor : x0 * s ^ 2 = x := by
    calc
      x0 * s ^ 2 = x0 * (x / x0) := by rw [hsquare]
      _ = x := by field_simp [hx0.ne']
  have hsqrt : Real.sqrt (x * x0) = x0 * s := by
    have hsq : (x0 * s) ^ 2 = x * x0 := by
      calc
        (x0 * s) ^ 2 = x0 * (x0 * s ^ 2) := by ring
        _ = x0 * x := by rw [hxfactor]
        _ = x * x0 := by ring
    rw [← hsq, Real.sqrt_sq (le_of_lt (mul_pos hx0 hspos))]
  have hvm : vmap x0 x = s - s⁻¹ := by
    unfold vmap
    rw [hsqrt, ← hxfactor]
    field_simp [hx0.ne', hspos.ne']
    <;> ring
  have hroot : Real.sqrt ((s - s⁻¹) ^ 2 + 4) = s + s⁻¹ := by
    have hsq : (s - s⁻¹) ^ 2 + 4 = (s + s⁻¹) ^ 2 := by
      field_simp [hspos.ne']
      <;> ring
    rw [hsq, Real.sqrt_sq (by positivity : 0 ≤ s + s⁻¹)]
  have hr : r (vmap x0 x) = s := by
    unfold r
    rw [hvm, hroot]
    field_simp [hspos.ne']
    <;> ring
  unfold X
  rw [hr]
  exact hxfactor

/-- The image of X is exactly the positive half-line. -/
theorem image_X (x0 : ℝ) (hx0 : 0 < x0) :
    X x0 '' Set.univ = Set.Ioi 0 := by
  ext x
  constructor
  · rintro ⟨v, hv, rfl⟩
    exact X_pos x0 v hx0
  · intro hx
    exact ⟨vmap x0 x, Set.mem_univ _, X_vmap x0 x hx0 hx⟩

/-- Injectivity of X, from its left inverse. -/
theorem X_injective (x0 : ℝ) (hx0 : 0 < x0) : Function.Injective (X x0) := by
  intro a b hab
  have h := congrArg (vmap x0) hab
  rw [vmap_X x0 a hx0, vmap_X x0 b hx0] at h
  exact h

/-- The exact quadratic phase in the inverse coordinate. -/
theorem Fphase_X (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (v : ℝ) :
    Fphase c ν (X (Real.sqrt (c / ν)) v)
      = -2 * Real.sqrt (c * ν) - Real.sqrt (c * ν) * v ^ 2 := by
  let x0 : ℝ := Real.sqrt (c / ν)
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hcoord :
      (X x0 v - Real.sqrt (c / ν)) /
        Real.sqrt (X x0 v * Real.sqrt (c / ν)) = v := by
    simpa [x0, vmap] using vmap_X x0 v hx0
  have h := Fphase_quadratic c ν (X x0 v) hc hν (X_pos x0 v hx0)
  simpa [x0, hcoord] using h

/-- Factorization of the original oscillatory exponential in the new coordinate. -/
theorem eF_X (c ν : ℝ) (hc : 0 < c) (hν : 0 < ν) (v : ℝ) :
    eF (Fphase c ν) (X (Real.sqrt (c / ν)) v)
      = Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ))
          * chirp (Real.sqrt (c * ν)) v := by
  unfold eF chirp
  rw [Fphase_X c ν hc hν v]
  have harg :
      (2 * Real.pi * I) *
          ((-2 * Real.sqrt (c * ν) - Real.sqrt (c * ν) * v ^ 2 : ℝ) : ℂ)
        = (2 * Real.pi * I) * ((-2 * Real.sqrt (c * ν) : ℝ) : ℂ)
          + (-2 * Real.pi * I * Real.sqrt (c * ν) * (v : ℂ) ^ 2) := by
    push_cast
    ring
  rw [harg, Complex.exp_add]

/-- Smoothness of the transformed window amplitude. -/
noncomputable def windowG (w : ℝ → ℂ) (x0 : ℝ) : ℝ → ℂ :=
  fun v => w (X x0 v) * (X' x0 v : ℂ)

theorem contDiff_windowG (w : ℝ → ℂ) (x0 : ℝ) (hw : ContDiff ℝ ⊤ w) :
    ContDiff ℝ ⊤ (windowG w x0) := by
  unfold windowG
  exact (hw.comp (contDiff_X x0)).mul
    (Complex.ofRealCLM.contDiff.comp (contDiff_X' x0))

/-- vmap is continuous on the positive half-line. -/
theorem continuousOn_vmap (x0 : ℝ) (hx0 : 0 < x0) :
    ContinuousOn (vmap x0) (Set.Ioi 0) := by
  have hrad : ContinuousOn (fun x : ℝ => x * x0) (Set.Ioi 0) :=
    continuousOn_id.mul continuousOn_const
  have hroot : ContinuousOn (fun x : ℝ => Real.sqrt (x * x0)) (Set.Ioi 0) :=
    Real.continuous_sqrt.comp_continuousOn hrad
  apply ContinuousOn.div (continuousOn_id.sub continuousOn_const) hroot
  intro x hx
  exact (Real.sqrt_pos.mpr (mul_pos hx0 (Set.mem_Ioi.mp hx))).ne'

/-- The transformed window is compactly supported, inside vmap '' [A,B]. -/
theorem hasCompactSupport_windowG (w : ℝ → ℂ) (x0 A B : ℝ)
    (hx0 : 0 < x0) (hA : 0 < A)
    (hwzero : ∀ x, x ∉ Set.Icc A B → w x = 0) :
    HasCompactSupport (windowG w x0) := by
  have hmap : ContinuousOn (vmap x0) (Set.Icc A B) :=
    (continuousOn_vmap x0 hx0).mono (fun x hx =>
      Set.mem_Ioi.mpr (lt_of_lt_of_le hA hx.1))
  have hcompact : IsCompact (vmap x0 '' Set.Icc A B) :=
    isCompact_Icc.image_of_continuousOn hmap
  apply HasCompactSupport.intro hcompact
  intro v hv
  have hx : X x0 v ∉ Set.Icc A B := by
    intro hmem
    exact hv ⟨X x0 v, hmem, vmap_X x0 v hx0⟩
  simp [windowG, hwzero (X x0 v) hx]

/-- The window integral is exactly a constant phase times the model chirp integral. -/
theorem window_integral_change_of_variables
    (c ν A B : ℝ) (hc : 0 < c) (hν : 0 < ν) (hA : 0 < A)
    (w : ℝ → ℂ) (hwzero : ∀ x, x ∉ Set.Icc A B → w x = 0) :
    ∫ x : ℝ, w x * eF (Fphase c ν) x
      = Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ))
          * ∫ v : ℝ, windowG w (Real.sqrt (c / ν)) v
              * chirp (Real.sqrt (c * ν)) v := by
  let x0 : ℝ := Real.sqrt (c / ν)
  let lam : ℝ := Real.sqrt (c * ν)
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hzero : ∀ x, x ∉ Set.Ioi (0 : ℝ) →
      w x * eF (Fphase c ν) x = 0 := by
    intro x hx
    have hxle : x ≤ 0 := le_of_not_gt hx
    have hnot : x ∉ Set.Icc A B := by
      intro hmem
      exact (not_le_of_gt hA) (hmem.1.trans hxle)
    simp [hwzero x hnot]
  have hrestrict :
      ∫ x : ℝ, w x * eF (Fphase c ν) x =
        ∫ x in Set.Ioi (0 : ℝ), w x * eF (Fphase c ν) x :=
    (setIntegral_eq_integral_of_forall_compl_eq_zero hzero).symm
  have himage : X x0 '' Set.univ = Set.Ioi 0 := image_X x0 hx0
  have hcv :
      ∫ x in X x0 '' Set.univ, w x * eF (Fphase c ν) x =
        ∫ v in Set.univ, |X' x0 v| •
          (w (X x0 v) * eF (Fphase c ν) (X x0 v)) := by
    exact integral_image_eq_integral_abs_deriv_smul
      (s := Set.univ) (f := X x0) (f' := X' x0)
      measurableSet_univ
      (fun v hv => (hasDerivAt_X x0 v).hasDerivWithinAt)
      (by
        intro a ha b hb hab
        have h := congrArg (vmap x0) hab
        rw [vmap_X x0 a hx0, vmap_X x0 b hx0] at h
        exact h)
      (fun x => w x * eF (Fphase c ν) x)
  rw [himage] at hcv
  have hchange :
      ∫ x in Set.Ioi (0 : ℝ), w x * eF (Fphase c ν) x =
        ∫ v : ℝ, |X' x0 v| •
          (w (X x0 v) * eF (Fphase c ν) (X x0 v)) := by
    simpa using hcv
  have hfun :
      (fun v : ℝ => |X' x0 v| •
        (w (X x0 v) * eF (Fphase c ν) (X x0 v))) =
      (fun v : ℝ =>
        Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ)) *
          (windowG w x0 v * chirp lam v)) := by
    funext v
    rw [abs_of_pos (Xprime_pos x0 v hx0), Complex.real_smul,
      eF_X c ν hc hν v]
    simp only [windowG]
    ring
  calc
    ∫ x : ℝ, w x * eF (Fphase c ν) x
        = ∫ x in Set.Ioi (0 : ℝ), w x * eF (Fphase c ν) x := hrestrict
    _ = ∫ v : ℝ, |X' x0 v| •
        (w (X x0 v) * eF (Fphase c ν) (X x0 v)) := hchange
    _ = ∫ v : ℝ, Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ)) *
        (windowG w x0 v * chirp lam v) := by rw [hfun]
    _ = Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ)) *
        ∫ v : ℝ, windowG w x0 v * chirp lam v := by
          rw [integral_const_mul]

/-- Window normal form with explicit stationary-phase expansion and remainder.

For w smooth and supported in [A,B] with A>0, the transformed amplitude
G(v)=w(X(v))X'(v) is smooth and compactly supported.  The full K-term
Hadamard-chain expansion therefore gives the window main term and the explicit
(4πλ)^(-K) chainMaj error. -/
theorem window_normal_form
    (c ν A B : ℝ) (hc : 0 < c) (hν : 0 < ν) (hA : 0 < A)
    (w : ℝ → ℂ) (hw : ContDiff ℝ ⊤ w)
    (hwzero : ∀ x, x ∉ Set.Icc A B → w x = 0) (K : ℕ) :
    ‖(∫ x : ℝ, w x * eF (Fphase c ν) x)
        - Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ))
          * ((∑ k ∈ Finset.range K,
              stepFactor (Real.sqrt (c * ν)) ^ k
                * chainT (fun j => iteratedDeriv j
                    (windowG w (Real.sqrt (c / ν)))) k 0 0)
              * gammaChirp (Real.sqrt (c * ν)))‖
      ≤ (1 / (4 * Real.pi * Real.sqrt (c * ν))) ^ K
          * chainMaj (fun j => iteratedDeriv j
              (windowG w (Real.sqrt (c / ν))) ) K 0 := by
  let x0 : ℝ := Real.sqrt (c / ν)
  let lam : ℝ := Real.sqrt (c * ν)
  let G : ℝ → ℂ := windowG w x0
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hlam : 0 < lam := Real.sqrt_pos.mpr (mul_pos hc hν)
  have hGcont : ContDiff ℝ ⊤ G := by
    exact contDiff_windowG w x0 hw
  have hGcompact : HasCompactSupport G := by
    exact hasCompactSupport_windowG w x0 A B hx0 hA hwzero
  have hderivCompact : ∀ k, HasCompactSupport (iteratedDeriv k G) := by
    intro k
    induction k with
    | zero =>
        simpa using hGcompact
    | succ k ih =>
        rw [iteratedDeriv_succ]
        exact ih.deriv
  have hderivContinuous : ∀ k, Continuous (iteratedDeriv k G) := by
    intro k
    exact hGcont.continuous_iteratedDeriv k (by simp)
  have hderivIntegrable : ∀ k, Integrable (iteratedDeriv k G) := by
    intro k
    exact (hderivContinuous k).integrable_of_hasCompactSupport (hderivCompact k)
  have hGtower : IsTower (fun k => iteratedDeriv k G) :=
    isTower_iteratedDeriv hGcont
  have hmodel := chain_expansion_explicit lam hlam.ne'
    (fun k => iteratedDeriv k G) hGtower hderivIntegrable K
  have hmodel' :
      ‖(∫ v : ℝ, G v * chirp lam v)
          - (∑ k ∈ Finset.range K,
              stepFactor lam ^ k * chainT (fun j => iteratedDeriv j G) k 0 0)
              * gammaChirp lam‖
        ≤ (1 / (4 * Real.pi * lam)) ^ K
            * chainMaj (fun j => iteratedDeriv j G) K 0 := by
    simpa only [iteratedDeriv_zero, abs_of_pos hlam] using hmodel
  have hwindow : ∫ x : ℝ, w x * eF (Fphase c ν) x =
      Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ)) *
        ∫ v : ℝ, G v * chirp lam v := by
    simpa [x0, lam, G] using
      (window_integral_change_of_variables c ν A B hc hν hA w hwzero)
  have hunit : ‖Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ))‖ = 1 := by
    have harg :
        2 * Real.pi * I * (-2 * lam : ℝ) =
          ((2 * Real.pi * (-2 * lam) : ℝ) : ℂ) * I := by
      push_cast
      ring
    rw [harg]
    exact Complex.norm_exp_ofReal_mul_I _
  rw [hwindow, ← mul_sub, norm_mul, hunit, one_mul]
  simpa [G] using hmodel'

end ThreeTen
end DirichletDivisor
