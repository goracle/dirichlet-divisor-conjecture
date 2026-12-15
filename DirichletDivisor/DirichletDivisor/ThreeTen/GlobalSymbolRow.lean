module

public import Mathlib.Data.Nat.Log
public import Mathlib.Analysis.Complex.RealDeriv
public import DirichletDivisor.ThreeTen.FiniteChirpCoeff
public import DirichletDivisor.ThreeTen.GlobalSymbolRowSum
public import DirichletDivisor.ThreeTen.RowSplit
public import DirichletDivisor.ThreeTen.WindowNormalForm
public import DirichletDivisor.EndpointAlgebra.Bridge
public import DirichletDivisor.EndpointAlgebra.Morse
public import DirichletDivisor.EndpointAlgebra.MorseHalfLine
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.IntegrationByParts

@[expose] public section

set_option linter.style.whitespace false

/-!
# The actual stationary-row amplitude is the global symbol

For the Poisson-row amplitude
  A(t) = t * sinc(2π n h / t)^R,
the exact Morse coordinate t = X(x₀,v) gives
  A(X(v)) X'(v) = x₀² symGV(α,R,v),
  α = 2π n h / x₀.
Thus the order-16 global-symbol estimate applies to the true, uncut
transformed amplitude. The finite-interval chirp remainder can be bounded
without differentiating a compact window or discarding the incomplete
Fresnel endpoint.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology
open DirichletDivisor.EndpointAlgebra

/-- The sinc scale of a stationary row in Morse coordinates. -/
noncomputable def stationaryRowAlpha (h x0 : ℝ) (n : ℕ) : ℝ :=
  2 * Real.pi * (n : ℝ) * h / x0

/-- The square-root denominator in the inverse Morse-coordinate Jacobian. -/
theorem sqrt_v_sq_add_four (v : ℝ) :
    Real.sqrt (v ^ 2 + 4) = r v + (r v)⁻¹ := by
  have hr : 0 < r v := r_pos v
  have hrne : r v ≠ 0 := hr.ne'
  have hvEq : r v - v = (r v)⁻¹ := by
    field_simp [hrne]
    nlinarith [r_quadratic v]
  have hv : v = r v - (r v)⁻¹ := by linarith
  have hsum : 0 < r v + (r v)⁻¹ :=
    add_pos hr (inv_pos.mpr hr)
  have hv2 : v ^ 2 = (r v - (r v)⁻¹) ^ 2 := congrArg (fun z : ℝ => z ^ 2) hv
  have hsq : v ^ 2 + 4 = (r v + (r v)⁻¹) ^ 2 := by
    calc
      v ^ 2 + 4 = (r v - (r v)⁻¹) ^ 2 + 4 := by rw [hv2]
      _ = (r v + (r v)⁻¹) ^ 2 := by
        field_simp [hrne]
        <;> ring
  rw [hsq, Real.sqrt_sq hsum.le]

/-- The Jacobian product is the geometric prefactor times x₀². -/
theorem X_mul_X'_eq_symP (x0 v : ℝ) :
    X x0 v * X' x0 v = x0 ^ 2 * symP (r v) := by
  have hr : 0 < r v := r_pos v
  have hrne : r v ≠ 0 := hr.ne'
  have hden : r v + (r v)⁻¹ ≠ 0 :=
    (add_pos hr (inv_pos.mpr hr)).ne'
  have hden' : 1 + (r v) ^ 2 ≠ 0 := by positivity
  unfold X X' symP
  rw [sqrt_v_sq_add_four]
  field_simp [hrne, hden, hden']
  <;> ring

/-- The original sinc argument equals α ρ⁻² in the Morse coordinate. -/
theorem stationaryRow_sinc_arg (h x0 : ℝ) (n : ℕ) (v : ℝ)
    (hx0 : x0 ≠ 0) :
    2 * Real.pi * ((n : ℝ) / X x0 v) * h =
      stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2 := by
  unfold stationaryRowAlpha X
  have hrne : r v ≠ 0 := (r_pos v).ne'
  field_simp [hx0, hrne]
  <;> ring

/-- Exact identification of the transformed row amplitude with the global
symbol. This is the key bridge: no compactly supported cutoff appears. -/
theorem ampR_morse_identity (h x0 : ℝ) (R n : ℕ) (v : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) :
    ampR h R n (X x0 v) * X' x0 v =
      x0 ^ 2 * symGV (stationaryRowAlpha h x0 n) R v := by
  have hn0 : 0 < (n : ℝ) := by
    have hnat : 0 < n := by omega
    exact_mod_cast hnat
  have hX : 0 < X x0 v := X_pos x0 v hx0
  have hargPos : 0 < 2 * Real.pi * ((n : ℝ) / X x0 v) * h := by
    positivity
  have harg := stationaryRow_sinc_arg h x0 n v hx0.ne'
  have hsinc :
      Real.sin (2 * Real.pi * ((n : ℝ) / X x0 v) * h) /
          (2 * Real.pi * ((n : ℝ) / X x0 v) * h) =
        Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2) := by
    rw [← Real.sinc_of_ne_zero hargPos.ne', harg]
  calc
    ampR h R n (X x0 v) * X' x0 v
        = (X x0 v * (Real.sinc
            (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2)) ^ R) *
              X' x0 v := by
            simp only [ampR]
            rw [hsinc]
    _ = (X x0 v * X' x0 v) *
          (Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2)) ^ R := by
          ring
    _ = x0 ^ 2 *
          (symP (r v) *
            (Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2)) ^ R) := by
          rw [X_mul_X'_eq_symP]
          exact mul_assoc _ _ _
    _ = x0 ^ 2 * symGV (stationaryRowAlpha h x0 n) R v := by
          change x0 ^ 2 *
              (symP (r v) *
                Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2) ^ R) =
            x0 ^ 2 *
              (symP (r v) *
                Real.sinc (stationaryRowAlpha h x0 n * (r v)⁻¹ ^ 2) ^ R)
          rfl

/-- Complex-valued version of the transformed-amplitude identity. -/
theorem windowG_ampR_eq_symGV (h x0 : ℝ) (R n : ℕ) (v : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) :
    windowG (fun t => (ampR h R n t : ℂ)) x0 v =
      (x0 ^ 2 : ℂ) * (symGV (stationaryRowAlpha h x0 n) R v : ℂ) := by
  simpa [windowG, Complex.ofReal_mul, Complex.ofReal_pow] using
    congrArg Complex.ofReal (ampR_morse_identity h x0 R n v hh hx0 hn)

/-- The scaled global-symbol derivative tower for one stationary row. -/
noncomputable def stationaryRowTower (h x0 : ℝ) (R n : ℕ) :
    ℕ → ℝ → ℂ :=
  fun j v => (x0 ^ 2 : ℂ) *
    symGVComplexTower (stationaryRowAlpha h x0 n) R j v

theorem isTower_stationaryRowTower (h x0 : ℝ) (R n : ℕ) :
    IsTower (stationaryRowTower h x0 R n) := by
  intro j v
  change HasDerivAt
    (fun w => (x0 ^ 2 : ℂ) *
      symGVComplexTower (stationaryRowAlpha h x0 n) R j w)
    ((x0 ^ 2 : ℂ) *
      symGVComplexTower (stationaryRowAlpha h x0 n) R (j + 1) v) v
  exact (isTower_symGVComplex (stationaryRowAlpha h x0 n) R j v).const_mul
    (x0 ^ 2 : ℂ)

/-- The saddle data of the peeled stationary-row tower. -/
noncomputable def stationaryRowSaddleData
    (h x0 : ℝ) (R n : ℕ) : ℕ → ℂ :=
  fun j => chainF (stationaryRowTower h x0 R n) j 0 0

/-- The saddle values are the even derivatives of the original stationary-row
symbol, with the exact Gaussian normalization. -/
theorem stationaryRowSaddleData_eq_even_derivative
    (h x0 : ℝ) (R n j : ℕ) :
    stationaryRowSaddleData h x0 R n j =
      stationaryRowTower h x0 R n (2 * j) 0 /
        (2 ^ j * (j.factorial : ℂ)) := by
  exact chainF_coeff (stationaryRowTower h x0 R n) j

/-- The double-factorial recurrence for the central correction of the actual
stationary-row saddle coefficients, on either nonresonant half-line. -/
theorem stationaryRowCentralCorrection_succ
    (σ : ℝ) (hσ : σ ≠ 0) (h x0 : ℝ) (R n j : ℕ) :
    expCoordinateDeriv σ hσ
        (centralCorrection
          (fun m => constFn (stationaryRowSaddleData h x0 R n m))
          (expCoordinateInv σ hσ) j * expCoordinateInv σ hσ)
      + constFn (stationaryRowSaddleData h x0 R n j) *
          (expCoordinateInv σ hσ) ^ 2 =
        centralCorrection
          (fun m => constFn (stationaryRowSaddleData h x0 R n m))
          (expCoordinateInv σ hσ) (j + 1) := by
  exact expCoordinate_centralCorrection_succ σ hσ
    (stationaryRowSaddleData h x0 R n) j

/-- Evaluating the actual-row central correction at t gives the explicit
double-factorial sum in powers of the physical reciprocal 1/(σ exp t). -/
theorem stationaryRowCentralCorrection_apply
    (σ : ℝ) (hσ : σ ≠ 0) (h x0 : ℝ) (R n j : ℕ) (t : ℝ) :
    ((centralCorrection
        (fun m => constFn (stationaryRowSaddleData h x0 R n m))
        (expCoordinateInv σ hσ) j : smoothRing) : ℝ → ℂ) t =
      ∑ i ∈ Finset.range j,
        (-1 : ℂ) ^ i * (oddDoubleFactorial (i + 1) : ℂ) *
          stationaryRowSaddleData h x0 R n (j - (i + 1)) *
          (((σ * Real.exp t : ℝ) : ℂ)⁻¹) ^ (2 * (i + 1)) := by
  simp [centralCorrection, centralCorrectionTerm, stationaryRowSaddleData,
    expCoordinateInv, invFn_coe, constFn_coe, expCoordinate]
  -- `simp` leaves the numeral `(2 : smoothRing)` coerced to a function and applied
  -- at `t`; it is definitionally the complex numeral `2`.
  first
    | rfl
    | (apply Finset.sum_congr rfl
       intro x _
       simp
       done)

/-- The explicit value of the all-order saddle correction at a nonzero
Morse endpoint. This is the pointwise form of `centralCorrection` with
the actual stationary-row saddle data. -/
noncomputable def stationaryRowCentralCorrectionValue
    (h x0 : ℝ) (R n j : ℕ) (v : ℝ) : ℂ :=
  ∑ i ∈ Finset.range j,
    (-1 : ℂ) ^ i * (oddDoubleFactorial (i + 1) : ℂ) *
      stationaryRowSaddleData h x0 R n (j - (i + 1)) *
      ((v : ℂ)⁻¹) ^ (2 * (i + 1))

/-- On either logarithmic half-line, the smooth-ring central correction is
exactly the explicit finite sum in reciprocal powers of v. -/
theorem stationaryRowCentralCorrectionValue_eq_log_apply
    (σ : ℝ) (hσ : σ ≠ 0) (h x0 : ℝ) (R n j : ℕ) (t : ℝ) :
    ((centralCorrection
        (fun m => constFn (stationaryRowSaddleData h x0 R n m))
        (expCoordinateInv σ hσ) j : smoothRing) : ℝ → ℂ) t =
      stationaryRowCentralCorrectionValue h x0 R n j (σ * Real.exp t) := by
  simpa [stationaryRowCentralCorrectionValue] using
    stationaryRowCentralCorrection_apply σ hσ h x0 R n j t

/-- The ordinary part of the order-j finite-chirp endpoint coefficient:
subtract the explicit saddle correction from the peeled tower before
dividing by the endpoint coordinate. It is kept separate from the central
term only off resonance. -/
noncomputable def stationaryRowEndpointMainTerm
    (h x0 lam : ℝ) (R n j : ℕ) (v : ℝ) : ℂ :=
  -(stepFactor lam ^ (j + 1) *
      (chainF (stationaryRowTower h x0 R n) j 0 v -
        stationaryRowCentralCorrectionValue h x0 R n j v)) / (v : ℂ)

/-- The central endpoint correction R_j, in the exact convention
`-s^(j+1) q_j = B_j + R_j`. -/
noncomputable def stationaryRowEndpointCentralTerm
    (h x0 lam : ℝ) (R n j : ℕ) (v : ℝ) : ℂ :=
  -(stepFactor lam ^ (j + 1) *
      (stationaryRowCentralCorrectionValue h x0 R n j v -
        stationaryRowSaddleData h x0 R n j)) / (v : ℂ)

/-- The zeroth level of the row tower is exactly the transformed Poisson-row
amplitude. -/
theorem stationaryRowTower_zero_eq_windowG (h x0 : ℝ) (R n : ℕ) (v : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hn : 1 ≤ n) :
    stationaryRowTower h x0 R n 0 v =
      windowG (fun t => (ampR h R n t : ℂ)) x0 v := by
  change (x0 ^ 2 : ℂ) *
      symGVComplexTower (stationaryRowAlpha h x0 n) R 0 v = _
  rw [show symGVComplexTower (stationaryRowAlpha h x0 n) R 0 v =
      (symGV (stationaryRowAlpha h x0 n) R v : ℂ) by
        simp [symGVComplexTower]]
  rw [← windowG_ampR_eq_symGV h x0 R n v hh hx0 hn]




/-! ### Tie the half-line expansion to the actual Poisson row -/

/-- The physical saddle and oscillation scale of the Poisson row (n,k). -/
noncomputable def stationaryRowMorseX0 (N : ℝ) (n k : ℕ) : ℝ :=
  Real.sqrt ((n : ℝ) * N / (k : ℝ))

noncomputable def stationaryRowMorseLambda (N : ℝ) (n k : ℕ) : ℝ :=
  Real.sqrt ((n : ℝ) * N * (k : ℝ))

lemma stationaryRowMorseX0_pos (N : ℝ) (n k : ℕ)
    (hN : 0 < N) (hn : 1 ≤ n) (hk : 1 ≤ k) :
    0 < stationaryRowMorseX0 N n k := by
  apply Real.sqrt_pos.mpr
  have hn0 : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hk0 : 0 < (k : ℝ) := by exact_mod_cast (show 0 < k by omega)
  exact div_pos (mul_pos hn0 hN) hk0

lemma stationaryRowMorseLambda_pos (N : ℝ) (n k : ℕ)
    (hN : 0 < N) (hn : 1 ≤ n) (hk : 1 ≤ k) :
    0 < stationaryRowMorseLambda N n k := by
  apply Real.sqrt_pos.mpr
  have hn0 : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  have hk0 : 0 < (k : ℝ) := by exact_mod_cast (show 0 < k by omega)
  positivity

/-- The saddle parameters satisfy λ x₀ = nN and λ/x₀ = k. -/
theorem stationaryRowMorse_factors (N : ℝ) (n k : ℕ)
    (hN : 0 < N) (hn : 1 ≤ n) (hk : 1 ≤ k) :
    stationaryRowMorseLambda N n k * stationaryRowMorseX0 N n k =
        (n : ℝ) * N ∧
      stationaryRowMorseLambda N n k / stationaryRowMorseX0 N n k =
        (k : ℝ) := by
  have hc : 0 < (n : ℝ) * N := by
    have hn0 : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
    exact mul_pos hn0 hN
  have hν : 0 < (k : ℝ) := by
    exact_mod_cast (show 0 < k by omega)
  obtain ⟨hprod, hratio⟩ :=
    saddle_x0_lam ((n : ℝ) * N) (k : ℝ) hc hν
  constructor
  · simpa [stationaryRowMorseLambda, stationaryRowMorseX0, mul_comm] using hprod
  · have hx0ne : Real.sqrt ((n : ℝ) * N / (k : ℝ)) ≠ 0 :=
      (Real.sqrt_pos.mpr (div_pos hc hν)).ne'
    calc
      Real.sqrt ((n : ℝ) * N * (k : ℝ)) /
          Real.sqrt ((n : ℝ) * N / (k : ℝ)) =
        ((k : ℝ) * Real.sqrt ((n : ℝ) * N / (k : ℝ))) /
          Real.sqrt ((n : ℝ) * N / (k : ℝ)) := by
            rw [← hratio]
      _ = (k : ℝ) := by field_simp [hx0ne]

/-- The logarithmic density of the true Poisson-row amplitude is the Morse
coordinate times the stationary-row symbol tower. This is the exact
ampR(T) dT/dt = v * x₀² symGV(α,R,v) identity on either half-line. -/
theorem stationaryRow_morseLog_density_eq_coordinate_mul_tower
    (h x0 σ : ℝ) (R n : ℕ) (t : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hn : 1 ≤ n) :
    ((morseLogAmpRDensity h x0 σ R n hh hx0 hσ hn : smoothRing) : ℝ → ℂ) t =
      ((σ * Real.exp t : ℝ) : ℂ) *
        stationaryRowTower h x0 R n 0 (σ * Real.exp t) := by
  let v : ℝ := σ * Real.exp t
  have hrow :
      stationaryRowTower h x0 R n 0 v =
        ((ampR h R n (X x0 v) * X' x0 v : ℝ) : ℂ) := by
    rw [stationaryRowTower_zero_eq_windowG h x0 R n v hh hx0 hn]
    simp [windowG, Complex.ofReal_mul]
  change
    ((X' x0 v * v : ℝ) : ℂ) *
        ((ampR h R n (X x0 v) : ℝ) : ℂ) =
      ((v : ℝ) : ℂ) * stationaryRowTower h x0 R n 0 v
  rw [hrow]
  push_cast
  ring

/-- The actual Poisson-row amplitude, expressed as a function of the
logarithmic Morse parameter but differentiated in the `v` coordinate.
Multiplying the log-density by `1/v` removes the logarithmic Jacobian. -/
noncomputable def stationaryRowMorseAmplitudeOnLog
    (h x0 σ : ℝ) (R n : ℕ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hn : 1 ≤ n) :
    smoothRing :=
  morseLogAmpRDensity h x0 σ R n hh hx0 hσ hn *
    expCoordinateInv σ hσ

/-- Evaluation of the v-density recovers the original stationary-row
symbol tower at the corresponding Morse point. -/
theorem stationaryRowMorseAmplitudeOnLog_apply
    (h x0 σ : ℝ) (R n : ℕ) (t : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hn : 1 ≤ n) :
    ((stationaryRowMorseAmplitudeOnLog h x0 σ R n hh hx0 hσ hn :
        smoothRing) : ℝ → ℂ) t =
      stationaryRowTower h x0 R n 0 (σ * Real.exp t) := by
  change
    ((morseLogAmpRDensity h x0 σ R n hh hx0 hσ hn :
        smoothRing) : ℝ → ℂ) t *
      ((expCoordinateInv σ hσ : smoothRing) : ℝ → ℂ) t = _
  rw [stationaryRow_morseLog_density_eq_coordinate_mul_tower
    h x0 σ R n t hh hx0 hσ hn]
  have hvne : ((σ * Real.exp t : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (mul_ne_zero hσ (Real.exp_ne_zero t))
  simp only [expCoordinateInv, invFn_coe, expCoordinate]
  field_simp [hvne]

/-- The reciprocal of the stationary phase derivative in the Morse
coordinate, specialized to the actual row. -/
noncomputable def stationaryRowMorsePhasePlusVInv
    (N : ℝ) (n k : ℕ) (σ : ℝ)
    (hN : 0 < N) (hn : 1 ≤ n) (hk : 1 ≤ k) (hσ : σ ≠ 0) :
    smoothRing :=
  morseLogPhasePlusVInv
    (stationaryRowMorseX0 N n k) σ
    (stationaryRowMorseLambda N n k)
    (stationaryRowMorseX0_pos N n k hN hn hk) hσ
    (stationaryRowMorseLambda_pos N n k hN hn hk)

/-- The all-order physical Lemma-A sequence, once expressed in `v`
derivatives, is exactly the sequence for the transformed row symbol.
This is a single-phase identity; the paired sign-independent expansion
remains available in the physical variable. -/
theorem stationaryRow_morseLog_Qplus_eq_v_Q
    (h N σ : ℝ) (R n k j : ℕ)
    (hh : 0 < h) (hN : 0 < N) (hσ : σ ≠ 0)
    (hn : 1 ≤ n) (hk : 1 ≤ k) :
    Q smoothDeriv
        (morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
          hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn)
        morseLogEndpointScale
        (morseLogPhasePlusLogInv
          (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
          (stationaryRowMorseX0_pos N n k hN hn hk) hσ
          (stationaryRowMorseLambda_pos N n k hN hn hk)) j
      =
    Q (expCoordinateDeriv σ hσ)
        (stationaryRowMorseAmplitudeOnLog h
          (stationaryRowMorseX0 N n k) σ R n hh
          (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn)
        morseLogEndpointScale
        (stationaryRowMorsePhasePlusVInv N n k σ hN hn hk hσ) j := by
  let A := stationaryRowMorseAmplitudeOnLog h
    (stationaryRowMorseX0 N n k) σ R n hh
    (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn
  let u := stationaryRowMorsePhasePlusVInv N n k σ hN hn hk hσ
  have hmul : expCoordinate σ * expCoordinateInv σ hσ = 1 := by
    rw [mul_comm]
    exact invFn_mul (expCoordinate σ) (expCoordinate_ne_zero hσ)
  have hA : expCoordinate σ * A =
      morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
        hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn := by
    change expCoordinate σ *
      (morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
        hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn *
          expCoordinateInv σ hσ) = _
    calc
      _ = (expCoordinate σ * expCoordinateInv σ hσ) *
          morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
            hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn := by ring
      _ = _ := by rw [hmul]; simp
  have hu : u * expCoordinateInv σ hσ =
      morseLogPhasePlusLogInv
        (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
        (stationaryRowMorseX0_pos N n k hN hn hk) hσ
        (stationaryRowMorseLambda_pos N n k hN hn hk) := by
    change (morseLogPhasePlusLogInv
        (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
        (stationaryRowMorseX0_pos N n k hN hn hk) hσ
        (stationaryRowMorseLambda_pos N n k hN hn hk) *
          expCoordinate σ) * expCoordinateInv σ hσ = _
    calc
      _ = morseLogPhasePlusLogInv
          (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
          (stationaryRowMorseX0_pos N n k hN hn hk) hσ
          (stationaryRowMorseLambda_pos N n k hN hn hk) *
            (expCoordinate σ * expCoordinateInv σ hσ) := by ring
      _ = _ := by rw [hmul]; simp
  rw [← hA, ← hu]
  exact expCoordinate_Q_pullback σ hσ A morseLogEndpointScale u j
/-- The ordinary divided-difference derivative operator in Morse
coordinates. It is only used away from v = 0. -/
noncomputable def stationaryRowOrdinaryL (f : ℝ → ℂ) (v : ℝ) : ℂ :=
  deriv (f / fun x : ℝ => (x : ℂ)) v

/-- Away from the resonant point, the first Hadamard quotient is
the ordinary divided difference. -/
theorem finite_chirp_qF_eq_divided_difference
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) (hv : v ≠ 0) :
    qF G v = (G 0 v - G 0 0) / (v : ℂ) := by
  have h := hadamard_hadQ (G 0) (G 1) (hG 0) (hG.continuous 1) v
  have hv' : (v : ℂ) ≠ 0 := by exact_mod_cast hv
  calc
    qF G v = hadQ 0 (G 1) v := rfl
    _ = ((v : ℂ) * hadQ 0 (G 1) v) / (v : ℂ) := by
      field_simp [hv']
    _ = (G 0 v - G 0 0) / (v : ℂ) := by rw [h]

/-- The derivative of the first finite-chirp quotient is the ordinary
divided-difference derivative plus the central saddle correction. -/
theorem nextF_zero_eq_stationaryRowOrdinaryL_add
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (v : ℝ) (hv : v ≠ 0) :
    nextF G 0 v =
      stationaryRowOrdinaryL (G 0) v + G 0 0 / (v : ℂ) ^ 2 := by
  have hv' : (v : ℂ) ≠ 0 := by exact_mod_cast hv
  have hcast : HasDerivAt (fun x : ℝ => (x : ℂ)) (1 : ℂ) v :=
    (hasDerivAt_id v).ofReal_comp
  have hnum :
      HasDerivAt (G 0 - fun _ : ℝ => G 0 0) (G 1 v - 0) v :=
    (hG 0 v).sub (hasDerivAt_const v (G 0 0))
  have hquot :
      HasDerivAt
        ((G 0 - fun _ : ℝ => G 0 0) / fun x : ℝ => (x : ℂ))
        (((G 1 v - 0) * (v : ℂ) -
            ((G 0 v - G 0 0) * 1)) / (v : ℂ) ^ 2) v :=
    hnum.div hcast hv'
  have hquot0 :
      HasDerivAt (G 0 / fun x : ℝ => (x : ℂ))
        ((G 1 v * (v : ℂ) - G 0 v * 1) / (v : ℂ) ^ 2) v :=
    (hG 0 v).div hcast hv'
  have hq := hasDerivAt_qF hG v
  have hevent :
      ((G 0 - fun _ : ℝ => G 0 0) / fun x : ℝ => (x : ℂ))
        =ᶠ[𝓝 v] qF G := by
    filter_upwards [eventually_ne_nhds hv] with x hx
    change (G 0 x - G 0 0) / (x : ℂ) = qF G x
    exact (finite_chirp_qF_eq_divided_difference hG x hx).symm
  have hq' :
      HasDerivAt
        ((G 0 - fun _ : ℝ => G 0 0) / fun x : ℝ => (x : ℂ))
        (nextF G 0 v) v :=
    hq.congr_of_eventuallyEq hevent
  have hmain :
      nextF G 0 v =
        (((G 1 v - 0) * (v : ℂ) -
            ((G 0 v - G 0 0) * 1)) / (v : ℂ) ^ 2) :=
    hq'.unique hquot
  have hL :
      stationaryRowOrdinaryL (G 0) v =
        ((G 1 v * (v : ℂ) - G 0 v * 1) / (v : ℂ) ^ 2) := by
    simpa [stationaryRowOrdinaryL] using hquot0.deriv
  calc
    nextF G 0 v
        = ((G 1 v * (v : ℂ) - (G 0 v - G 0 0)) / (v : ℂ) ^ 2) := by
          rw [hmain]
          ring
    _ = stationaryRowOrdinaryL (G 0) v + G 0 0 / (v : ℂ) ^ 2 := by
      rw [hL]
      field_simp [hv']
      <;> ring

/-- The peeled tower obeys the same ordinary-plus-central recurrence at
every level, away from v = 0. -/
theorem chainF_succ_eq_ordinaryL_add
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (j : ℕ)
    (v : ℝ) (hv : v ≠ 0) :
    chainF G (j + 1) 0 v =
      stationaryRowOrdinaryL (chainF G j 0) v +
        chainF G j 0 0 / (v : ℂ) ^ 2 := by
  have h := nextF_zero_eq_stationaryRowOrdinaryL_add
    (isTower_chainF hG j) v hv
  simpa [chainF] using h

/-! ### Identify the ordinary finite-chirp endpoint with the transported Q-sequence -/

/-- Differentiation in the v = σ exp(t) coordinate, evaluated on a smooth
logarithmic pullback, is the ordinary derivative in v. -/
private theorem expCoordinateDeriv_apply_comp
    (σ : ℝ) (hσ : σ ≠ 0) (f : ℝ → ℂ) (f' : ℂ) (t : ℝ)
    (hf : HasDerivAt f f' (σ * Real.exp t))
    (H : smoothRing)
    (hH : ∀ y : ℝ, (H : ℝ → ℂ) y = f (σ * Real.exp y)) :
    ((expCoordinateDeriv σ hσ H : smoothRing) : ℝ → ℂ) t = f' := by
  have hcoord : HasDerivAt (fun y : ℝ => σ * Real.exp y)
      (σ * Real.exp t) t :=
    (Real.hasDerivAt_exp t).const_mul σ
  have hcomp := hf.scomp t hcoord
  have hcompFn :
      (f ∘ fun y : ℝ => σ * Real.exp y) =
        (fun y : ℝ => f (σ * Real.exp y)) := rfl
  rw [hcompFn] at hcomp
  have hcomp' : HasDerivAt (fun y : ℝ => f (σ * Real.exp y))
      (((σ * Real.exp t : ℝ) : ℂ) * f') t := by
    simpa only [Complex.real_smul] using hcomp
  have hfun : (H : ℝ → ℂ) = fun y : ℝ => f (σ * Real.exp y) := by
    funext y
    exact hH y
  have hderiv : deriv (H : ℝ → ℂ) t =
      ((σ * Real.exp t : ℝ) : ℂ) * f' := by
    rw [hfun]
    exact hcomp'.deriv
  change ((expCoordinateInv σ hσ : smoothRing) : ℝ → ℂ) t *
      deriv (H : ℝ → ℂ) t = f'
  rw [hderiv]
  simp only [expCoordinateInv, invFn_coe, expCoordinate]
  have hvne : ((σ * Real.exp t : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (mul_ne_zero hσ (Real.exp_ne_zero t))
  field_simp [hvne]
  <;> ring

/-- The ordinary-L tower, represented in the smooth logarithmic chart:
L f = (f/v)' is D_v (f/v) with D_v = v⁻¹ d/dt. -/
noncomputable def stationaryRowOrdinaryLogTower
    (σ : ℝ) (hσ : σ ≠ 0) (A : smoothRing) : ℕ → smoothRing
  | 0 => A
  | j + 1 =>
      expCoordinateDeriv σ hσ
        (stationaryRowOrdinaryLogTower σ hσ A j * expCoordinateInv σ hσ)

/-- At every order, the logarithmic ordinary-L tower is the peeled
finite-chirp tower minus its explicit central correction. This is the
all-order cancellation that turns the finite-chirp B_j into an ordinary
Lemma-A endpoint coefficient. -/
theorem stationaryRowOrdinaryLogTower_apply
    (h x0 σ : ℝ) (R n : ℕ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hn : 1 ≤ n)
    (j : ℕ) :
    ∀ t : ℝ,
      ((stationaryRowOrdinaryLogTower σ hσ
          (stationaryRowMorseAmplitudeOnLog h x0 σ R n hh hx0 hσ hn) j :
          smoothRing) : ℝ → ℂ) t =
        chainF (stationaryRowTower h x0 R n) j 0 (σ * Real.exp t) -
          stationaryRowCentralCorrectionValue h x0 R n j
            (σ * Real.exp t) := by
  let A := stationaryRowMorseAmplitudeOnLog h x0 σ R n hh hx0 hσ hn
  let G := stationaryRowTower h x0 R n
  let U := expCoordinateInv σ hσ
  let C : ℕ → smoothRing := fun m =>
    centralCorrection
      (fun ℓ => constFn (stationaryRowSaddleData h x0 R n ℓ)) U m
  induction j with
  | zero =>
      intro t
      simpa [stationaryRowOrdinaryLogTower, A, G,
        stationaryRowCentralCorrectionValue, chainF] using
        (stationaryRowMorseAmplitudeOnLog_apply
          h x0 σ R n t hh hx0 hσ hn)
  | succ j ih =>
      intro t
      let v : ℝ := σ * Real.exp t
      let H : smoothRing := stationaryRowOrdinaryLogTower σ hσ A j
      let Cj : smoothRing := C j
      let D : RingDeriv smoothRing := expCoordinateDeriv σ hσ
      have hIH (y : ℝ) :
          ((H : smoothRing) : ℝ → ℂ) y =
            chainF G j 0 (σ * Real.exp y) -
              ((Cj : smoothRing) : ℝ → ℂ) y := by
        have hy := ih y
        rw [← stationaryRowCentralCorrectionValue_eq_log_apply
          σ hσ h x0 R n j y] at hy
        simpa [A, G, H, Cj, C, U] using hy
      have hsumFun :
          ((H * U + Cj * U : smoothRing) : ℝ → ℂ) =
            fun y : ℝ =>
              chainF G j 0 (σ * Real.exp y) /
                ((σ * Real.exp y : ℝ) : ℂ) := by
        funext y
        have hy := hIH y
        change ((H : ℝ → ℂ) y) * ((U : ℝ → ℂ) y) +
            ((Cj : ℝ → ℂ) y) * ((U : ℝ → ℂ) y) =
          chainF G j 0 (σ * Real.exp y) /
            ((σ * Real.exp y : ℝ) : ℂ)
        rw [hy]
        simp [U, expCoordinateInv, invFn_coe, expCoordinate]
        have hvne : ((σ * Real.exp y : ℝ) : ℂ) ≠ 0 :=
          Complex.ofReal_ne_zero.mpr
            (mul_ne_zero hσ (Real.exp_ne_zero y))
        field_simp [hvne]
        <;> ring
      have hnum : HasDerivAt (fun y : ℝ => chainF G j 0 y)
          (chainF G j 1 v) v :=
        isTower_chainF (isTower_stationaryRowTower h x0 R n) j 0 v
      have hden : HasDerivAt (fun y : ℝ => (y : ℂ)) (1 : ℂ) v :=
        (hasDerivAt_id v).ofReal_comp
      have hvcomplex : (v : ℂ) ≠ 0 := by
        apply Complex.ofReal_ne_zero.mpr
        dsimp [v]
        exact mul_ne_zero hσ (Real.exp_ne_zero t)
      let f : ℝ → ℂ :=
        (fun y : ℝ => chainF G j 0 y) / (fun y : ℝ => (y : ℂ))
      have hquot : HasDerivAt f
          (((chainF G j 1 v) * (v : ℂ) -
            chainF G j 0 v * 1) / (v : ℂ) ^ 2) v := by
        exact hnum.div hden hvcomplex
      have hquot' : HasDerivAt f
          (stationaryRowOrdinaryL (chainF G j 0) v) v := by
        change HasDerivAt f (deriv f v) v
        rw [hquot.deriv]
        exact hquot
      have hordinary :
          ((D (H * U + Cj * U) : smoothRing) : ℝ → ℂ) t =
            stationaryRowOrdinaryL (chainF G j 0) v := by
        exact expCoordinateDeriv_apply_comp σ hσ f
          (stationaryRowOrdinaryL (chainF G j 0) v) t hquot'
          (H * U + Cj * U) (fun y => congrFun hsumFun y)
      have hDsum :
          ((D (H * U + Cj * U) : smoothRing) : ℝ → ℂ) t =
            ((D (H * U) : smoothRing) : ℝ → ℂ) t +
              ((D (Cj * U) : smoothRing) : ℝ → ℂ) t := by
        simp
      have hordinaryH :
          ((D (H * U) : smoothRing) : ℝ → ℂ) t =
            stationaryRowOrdinaryL (chainF G j 0) v -
              ((D (Cj * U) : smoothRing) : ℝ → ℂ) t := by
        calc
          _ = (((D (H * U) : smoothRing) : ℝ → ℂ) t +
                ((D (Cj * U) : smoothRing) : ℝ → ℂ) t) -
                ((D (Cj * U) : smoothRing) : ℝ → ℂ) t := by ring
          _ = _ := by rw [← hDsum, hordinary]
      have hCrec := stationaryRowCentralCorrection_succ σ hσ h x0 R n j
      have hCrecEval := congrArg
        (fun z : smoothRing => (z : ℝ → ℂ) t) hCrec
      have hCderiv :
          ((D (Cj * U) : smoothRing) : ℝ → ℂ) t =
            ((C (j + 1) : smoothRing) : ℝ → ℂ) t -
              (stationaryRowSaddleData h x0 R n j : ℂ) *
                (((v : ℝ) : ℂ)⁻¹) ^ 2 := by
        have hrec' :
            ((D (Cj * U) : smoothRing) : ℝ → ℂ) t +
                (stationaryRowSaddleData h x0 R n j : ℂ) *
                  (((v : ℝ) : ℂ)⁻¹) ^ 2 =
              ((C (j + 1) : smoothRing) : ℝ → ℂ) t := by
          simpa [D, Cj, C, U, expCoordinateInv, invFn_coe,
            expCoordinate, constFn_coe, v] using hCrecEval
        linear_combination hrec'
      have hlevel :
          ((D (H * U) : smoothRing) : ℝ → ℂ) t =
            chainF G (j + 1) 0 v -
              ((C (j + 1) : smoothRing) : ℝ → ℂ) t := by
        rw [hordinaryH, hCderiv]
        have hchain := chainF_succ_eq_ordinaryL_add
          (isTower_stationaryRowTower h x0 R n) j v (by
            dsimp [v]
            exact mul_ne_zero hσ (Real.exp_ne_zero t))
        have hsad : stationaryRowSaddleData h x0 R n j =
            chainF G j 0 0 := rfl
        have hinv :
            (stationaryRowSaddleData h x0 R n j : ℂ) *
                ((v : ℝ) : ℂ)⁻¹ ^ 2 =
              (chainF G j 0 0) / (((v : ℝ) : ℂ) ^ 2) := by
          rw [hsad]
          field_simp [hvcomplex]
          <;> ring
        calc
          _ = stationaryRowOrdinaryL (chainF G j 0) v +
                (chainF G j 0 0) / (((v : ℝ) : ℂ) ^ 2) -
                ((C (j + 1) : smoothRing) : ℝ → ℂ) t := by
              rw [hinv]
              ring
          _ = _ := by rw [← hchain]
      have hlast :
          ((C (j + 1) : smoothRing) : ℝ → ℂ) t =
            stationaryRowCentralCorrectionValue h x0 R n (j + 1) v := by
        simpa [C, v] using
          (stationaryRowCentralCorrectionValue_eq_log_apply
            σ hσ h x0 R n (j + 1) t)
      have hfinal :
          ((stationaryRowOrdinaryLogTower σ hσ A (j + 1) :
              smoothRing) : ℝ → ℂ) t =
            chainF G (j + 1) 0 v -
              stationaryRowCentralCorrectionValue h x0 R n (j + 1) v := by
        change ((D (H * U) : smoothRing) : ℝ → ℂ) t =
          chainF G (j + 1) 0 v -
            stationaryRowCentralCorrectionValue h x0 R n (j + 1) v
        rw [hlevel, hlast]
      exact hfinal

/-- In v-coordinates, the physical stationary-phase reciprocal contributes
exactly -stepFactor(λ)/v to the initial Lemma-A coefficient. -/
theorem morseLogEndpointScale_mul_phasePlusVInv
    (x0 σ lam : ℝ) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam) :
    morseLogEndpointScale *
      morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam =
        -(constFn (stepFactor lam) * expCoordinateInv σ hσ) := by
  rw [morseLogPhasePlusVInv_eq_expCoordinateInv x0 σ lam hx0 hσ hlam]
  unfold morseLogEndpointScale
  have hconst :
      constFn ((2 * Real.pi * Complex.I)⁻¹) *
          constFn (-(2 * (lam : ℂ))⁻¹) =
        -constFn (stepFactor lam) := by
    apply Subtype.ext
    funext t
    change (2 * Real.pi * Complex.I)⁻¹ *
        (-(2 * (lam : ℂ))⁻¹) = -stepFactor lam
    unfold stepFactor
    have hπ : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
    have hlamC : (lam : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr hlam.ne'
    field_simp [hπ, hlamC, Complex.I_ne_zero]
    <;> ring
  calc
    constFn ((2 * Real.pi * Complex.I)⁻¹) *
        (constFn (-(2 * (lam : ℂ))⁻¹) * expCoordinateInv σ hσ) =
      (constFn ((2 * Real.pi * Complex.I)⁻¹) *
        constFn (-(2 * (lam : ℂ))⁻¹)) * expCoordinateInv σ hσ := by
          rw [← mul_assoc]
    _ = (-constFn (stepFactor lam)) * expCoordinateInv σ hσ := by
          rw [hconst]
    _ = -(constFn (stepFactor lam) * expCoordinateInv σ hσ) := by
          rw [neg_mul]

/-- The all-order Lemma-A sequence in the Morse v-coordinate is the
scaled ordinary-L tower. Its recurrence is precisely Q_{j+1}=s v⁻¹ Q'_j,
and the central correction has already been removed from the finite-chirp
tower by stationaryRowOrdinaryLogTower_apply. -/
theorem stationaryRow_Q_v_eq_ordinaryLogTower
    (x0 σ lam : ℝ) (hx0 : 0 < x0) (hσ : σ ≠ 0) (hlam : 0 < lam)
    (A : smoothRing) (j : ℕ) :
    Q (expCoordinateDeriv σ hσ) A morseLogEndpointScale
        (morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam) j =
      -(constFn (stepFactor lam) ^ (j + 1) *
        (stationaryRowOrdinaryLogTower σ hσ A j *
          expCoordinateInv σ hσ)) := by
  let D : RingDeriv smoothRing := expCoordinateDeriv σ hσ
  let S : smoothRing := constFn (stepFactor lam)
  let U : smoothRing := expCoordinateInv σ hσ
  have hscale := morseLogEndpointScale_mul_phasePlusVInv
    x0 σ lam hx0 hσ hlam
  have hscaleA :
      A * morseLogEndpointScale *
          morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam =
        A * -(S * U) := by
    calc
      _ = A * (morseLogEndpointScale *
          morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam) := by ring
      _ = A * -(S * U) := by
        simpa [S, U] using congrArg (fun z : smoothRing => A * z) hscale
  have hDpow (m : ℕ) : D (S ^ m) = 0 := by
    have hpow : S ^ m = constFn (stepFactor lam ^ m) := by
      apply Subtype.ext
      funext t
      simp [S, constFn_coe]
    rw [hpow]
    exact expCoordinateDeriv_const σ hσ _
  induction j with
  | zero =>
      rw [Q_zero, hscaleA]
      simp [S, U, stationaryRowOrdinaryLogTower]
      ring
  | succ j ih =>
      let H : smoothRing := stationaryRowOrdinaryLogTower σ hσ A j
      have hDmodel :
          D (-(S ^ (j + 1) * (H * U))) =
            -(S ^ (j + 1) *
              stationaryRowOrdinaryLogTower σ hσ A (j + 1)) := by
        calc
          _ = -(D (S ^ (j + 1) * (H * U))) := D.map_neg _
          _ = -(D (S ^ (j + 1)) * (H * U) +
                S ^ (j + 1) * D (H * U)) := by rw [D.leibniz]
          _ = -(S ^ (j + 1) * D (H * U)) := by rw [hDpow]; ring
          _ = _ := by rfl
      rw [Q_succ, ih, hDmodel]
      calc
        _ = (S ^ (j + 1) *
            stationaryRowOrdinaryLogTower σ hσ A (j + 1)) *
              (morseLogEndpointScale *
                morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam) := by ring
        _ = (S ^ (j + 1) *
            stationaryRowOrdinaryLogTower σ hσ A (j + 1)) *
              (-(S * U)) := by rw [hscale]
        _ = -(S ^ (j + 2) *
            (stationaryRowOrdinaryLogTower σ hσ A (j + 1) * U)) := by
              rw [show S ^ (j + 2) = S ^ (j + 1) * S by
                rw [show j + 2 = (j + 1) + 1 by omega, pow_succ]]
              ring

/-- The ordinary finite-chirp endpoint B_j is exactly the transported
single-phase Lemma-A coefficient on either nonresonant half-line. -/
theorem stationaryRowEndpointMainTerm_eq_v_Q
    (h x0 σ lam : ℝ) (R n j : ℕ) (t : ℝ)
    (hh : 0 < h) (hx0 : 0 < x0) (hσ : σ ≠ 0)
    (hlam : 0 < lam) (hn : 1 ≤ n) :
    stationaryRowEndpointMainTerm h x0 lam R n j (σ * Real.exp t) =
      ((Q (expCoordinateDeriv σ hσ)
          (stationaryRowMorseAmplitudeOnLog h x0 σ R n hh hx0 hσ hn)
          morseLogEndpointScale
          (morseLogPhasePlusVInv x0 σ lam hx0 hσ hlam) j :
          smoothRing) : ℝ → ℂ) t := by
  rw [stationaryRow_Q_v_eq_ordinaryLogTower
    x0 σ lam hx0 hσ hlam
    (stationaryRowMorseAmplitudeOnLog h x0 σ R n hh hx0 hσ hn) j]
  have hOrd := stationaryRowOrdinaryLogTower_apply
    h x0 σ R n hh hx0 hσ hn j t
  change -(stepFactor lam ^ (j + 1) *
      (chainF (stationaryRowTower h x0 R n) j 0 (σ * Real.exp t) -
        stationaryRowCentralCorrectionValue h x0 R n j (σ * Real.exp t))) /
      ((σ * Real.exp t : ℝ) : ℂ) =
    -((stepFactor lam) ^ (j + 1) *
      ((((stationaryRowOrdinaryLogTower σ hσ
        (stationaryRowMorseAmplitudeOnLog h x0 σ R n hh hx0 hσ hn) j :
        smoothRing) : ℝ → ℂ) t) *
        (((expCoordinateInv σ hσ : smoothRing) : ℝ → ℂ) t)))
  rw [hOrd]
  simp [expCoordinateInv, invFn_coe, expCoordinate]
  <;> ring

/-- Specialization of B_j = Q_j to the actual Poisson row. The first
expression is the original physical-variable Lemma-A coefficient, and the
second is the finite-chirp ordinary endpoint term. -/
theorem stationaryRowEndpointMainTerm_eq_physical_Qplus
    (h N σ : ℝ) (R n k j : ℕ) (t : ℝ)
    (hh : 0 < h) (hN : 0 < N) (hσ : σ ≠ 0)
    (hn : 1 ≤ n) (hk : 1 ≤ k) :
    ((Q smoothDeriv
        (morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
          hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn)
        morseLogEndpointScale
        (morseLogPhasePlusLogInv
          (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
          (stationaryRowMorseX0_pos N n k hN hn hk) hσ
          (stationaryRowMorseLambda_pos N n k hN hn hk)) j :
          smoothRing) : ℝ → ℂ) t =
      stationaryRowEndpointMainTerm h
        (stationaryRowMorseX0 N n k)
        (stationaryRowMorseLambda N n k) R n j (σ * Real.exp t) := by
  rw [stationaryRow_morseLog_Qplus_eq_v_Q
    h N σ R n k j hh hN hσ hn hk]
  exact (stationaryRowEndpointMainTerm_eq_v_Q
    h (stationaryRowMorseX0 N n k) σ
    (stationaryRowMorseLambda N n k) R n j t
    hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ
    (stationaryRowMorseLambda_pos N n k hN hn hk) hn).symm

/-- With the saddle choice x₀=√(nN/k), λ=√(nNk), the two phase
functions used in the half-line coefficient algebra are exactly the
stationary and nonstationary Poisson-row phases. -/
theorem stationaryRow_morseLog_phasePlus_eq_Fphase
    (N : ℝ) (n k : ℕ) (σ t : ℝ)
    (hN : 0 < N) (hn : 1 ≤ n) (hk : 1 ≤ k) :
    ((morseLogPhasePlus
        (stationaryRowMorseX0 N n k) σ
        (stationaryRowMorseLambda N n k)
        (stationaryRowMorseX0_pos N n k hN hn hk) : smoothRing) :
          ℝ → ℂ) t =
      ((Fphase ((n : ℝ) * N) (k : ℝ)
        (X (stationaryRowMorseX0 N n k) (σ * Real.exp t)) : ℝ) : ℂ) := by
  obtain ⟨hcx, hνx⟩ := stationaryRowMorse_factors N n k hN hn hk
  simp [morseLogPhasePlus, morseLogCoordinate, invFn_coe, constFn_coe,
    Fphase, hcx, hνx, div_eq_mul_inv]

theorem stationaryRow_morseLog_phaseMinus_eq_FmR
    (N : ℝ) (n k : ℕ) (σ t : ℝ)
    (hN : 0 < N) (hn : 1 ≤ n) (hk : 1 ≤ k) :
    ((morseLogPhaseMinus
        (stationaryRowMorseX0 N n k) σ
        (stationaryRowMorseLambda N n k)
        (stationaryRowMorseX0_pos N n k hN hn hk) : smoothRing) :
          ℝ → ℂ) t =
      ((FmR ((n : ℝ) * N) (k : ℝ)
        (X (stationaryRowMorseX0 N n k) (σ * Real.exp t)) : ℝ) : ℂ) := by
  obtain ⟨hcx, hνx⟩ := stationaryRowMorse_factors N n k hN hn hk
  simp [morseLogPhaseMinus, morseLogCoordinate, invFn_coe, constFn_coe,
    FmR, hcx, hνx, div_eq_mul_inv]

/-- The all-order paired endpoint identity now specialized to the actual
row (n,k), with its true saddle and frequency. Together with the preceding
density and phase identities, this is the row-specific Lemma-A expansion on
each nonresonant Morse half-line. -/
theorem stationaryRow_morseLog_Q_add_eq_sum
    (h N σ : ℝ) (R n k j : ℕ)
    (hh : 0 < h) (hN : 0 < N) (hσ : σ ≠ 0)
    (hn : 1 ≤ n) (hk : 1 ≤ k) :
    Q smoothDeriv
        (morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
          hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn)
        morseLogEndpointScale
        (morseLogPhasePlusLogInv
          (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
          (stationaryRowMorseX0_pos N n k hN hn hk) hσ
          (stationaryRowMorseLambda_pos N n k hN hn hk)) j
      + Q smoothDeriv
        (morseLogAmpRDensity h (stationaryRowMorseX0 N n k) σ R n
          hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ hn)
        morseLogEndpointScale
        (morseLogPhaseMinusLogInv
          (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
          (stationaryRowMorseX0_pos N n k hN hn hk) hσ
          (stationaryRowMorseLambda_pos N n k hN hn hk)) j
      =
      ∑ m ∈ Finset.range (2 * j + 2),
        Cf (morseLogPhysicalDeriv
            (stationaryRowMorseX0 N n k) σ
            (stationaryRowMorseX0_pos N n k hN hn hk) hσ)
          (morseLogAmpR h (stationaryRowMorseX0 N n k) σ R n
            hh (stationaryRowMorseX0_pos N n k hN hn hk) hn)
          (morseLogRowX (stationaryRowMorseX0 N n k) σ
            (stationaryRowMorseLambda N n k)
            (stationaryRowMorseX0_pos N n k hN hn hk))
          morseLogEndpointScale j m *
          ((morseLogPhasePlusInv
              (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
              (stationaryRowMorseX0_pos N n k hN hn hk) hσ
              (stationaryRowMorseLambda_pos N n k hN hn hk)) ^ m +
            (morseLogPhaseMinusInv
              (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
              (stationaryRowMorseX0_pos N n k hN hn hk) hσ
              (stationaryRowMorseLambda_pos N n k hN hn hk)) ^ m) := by
  exact morseLog_ampR_transported_Q_add_eq_sum
    h (stationaryRowMorseX0 N n k) σ (stationaryRowMorseLambda N n k)
    R n j hh (stationaryRowMorseX0_pos N n k hN hn hk) hσ
    (stationaryRowMorseLambda_pos N n k hN hn hk) hn

/-- The complete finite-chirp ledger for a stationary row in Morse
coordinates. The boundary sum contains every q_j endpoint correction
(j = 0, ..., K-1); neither endpoint is suppressed. -/
noncomputable def stationaryRowChirpExpansion
    (h x0 lam : ℝ) (R n K : ℕ) (a b : ℝ) : ℂ :=
  finitePhi lam a b *
      (∑ j ∈ Finset.range K,
        stepFactor lam ^ j * chainF (stationaryRowTower h x0 R n) j 0 0)
    - ∑ j ∈ Finset.range K, stepFactor lam ^ (j + 1) *
        (qF (chainF (stationaryRowTower h x0 R n) j) b * chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) j) a * chirp lam a)
    + stepFactor lam ^ K *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) K 0 v * chirp lam v

/-- Exact K-term finite-chirp expansion for the actual stationary-row
amplitude after the Morse substitution. This is the q-term ledger used for
endpoint accounting. -/
theorem stationaryRow_finite_chirp_expansion
    (h x0 lam : ℝ) (R n K : ℕ) (a b : ℝ) (hlam : lam ≠ 0) :
    ∫ v in a..b, stationaryRowTower h x0 R n 0 v * chirp lam v =
      stationaryRowChirpExpansion h x0 lam R n K a b := by
  unfold stationaryRowChirpExpansion
  exact finite_chirp_expansion lam hlam
    (stationaryRowTower h x0 R n)
    (isTower_stationaryRowTower h x0 R n) a b K

/-! ### First endpoint: ordinary term plus the central correction -/

/-- Away from the resonant point v = 0, the first Hadamard quotient is the
ordinary divided difference. At v = 0 we keep qF itself and do not split it. -/
theorem finite_chirp_first_endpoint_split
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (lam v : ℝ) (hv : v ≠ 0) :
    -stepFactor lam * qF G v =
      -(stepFactor lam * G 0 v) / (v : ℂ) +
        (stepFactor lam * G 0 0) / (v : ℂ) := by
  have hv' : (v : ℂ) ≠ 0 := by exact_mod_cast hv
  rw [finite_chirp_qF_eq_divided_difference hG v hv]
  field_simp [hv']
  <;> ring

/-- **All-order finite-chirp/Lemma-A endpoint split.** For every nonzero
endpoint, the q_j boundary coefficient is the ordinary part plus the
explicit double-factorial central correction. The two summands are individually
singular at v = 0; the unsplit q_j expression remains the object at resonance. -/
theorem stationaryRow_endpoint_qF_eq_main_add_central
    (h x0 lam : ℝ) (R n j : ℕ) (v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ (j + 1)) *
        qF (chainF (stationaryRowTower h x0 R n) j) v =
      stationaryRowEndpointMainTerm h x0 lam R n j v +
        stationaryRowEndpointCentralTerm h x0 lam R n j v := by
  rw [finite_chirp_qF_eq_divided_difference
    (isTower_chainF (isTower_stationaryRowTower h x0 R n) j) v hv]
  have hv' : (v : ℂ) ≠ 0 := by exact_mod_cast hv
  unfold stationaryRowEndpointMainTerm stationaryRowEndpointCentralTerm
    stationaryRowSaddleData
  field_simp [hv']
  <;> ring

/-- The second finite-chirp endpoint coefficient, split away from
v = 0. With s = (4πiλ)⁻¹, its central correction is
s²·(f₁(0)/v - G(0)/v³), where f₁(0) is the first peeled saddle value. -/
theorem finite_chirp_second_endpoint_split
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (lam v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ 2) * qF (chainF G 1) v =
      -(stepFactor lam ^ 2 * stationaryRowOrdinaryL (G 0) v) / (v : ℂ) +
        (stepFactor lam ^ 2 * chainF G 1 0 0) / (v : ℂ) -
        (stepFactor lam ^ 2 * G 0 0) / (v : ℂ) ^ 3 := by
  have hv' : (v : ℂ) ≠ 0 := by exact_mod_cast hv
  rw [finite_chirp_qF_eq_divided_difference (isTower_chainF hG 1) v hv]
  rw [show chainF G 1 0 v = nextF G 0 v by rfl]
  rw [nextF_zero_eq_stationaryRowOrdinaryL_add hG v hv]
  field_simp [hv']
  <;> ring

/-! ### Arbitrary peeled level: one successor identity -/

/-- Uniform endpoint splitting at every positive peeled level.  The q₁
identity is the base case; applying it to the once-peeled tower and multiplying
by s^j gives the formula at level j + 1.  The two singular central terms are
only used off resonance. -/
theorem finite_chirp_endpoint_split_succ
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (j : ℕ)
    (lam v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ (j + 2)) *
        qF (chainF G (j + 1)) v =
      -(stepFactor lam ^ (j + 2) *
          stationaryRowOrdinaryL (chainF G j 0) v) / (v : ℂ) +
        (stepFactor lam ^ (j + 2) *
          chainF G (j + 1) 0 0) / (v : ℂ) -
        (stepFactor lam ^ (j + 2) *
          chainF G j 0 0) / (v : ℂ) ^ 3 := by
  have hsplit := finite_chirp_second_endpoint_split
    (isTower_chainF hG j) lam v hv
  have hsplit' :
      -(stepFactor lam ^ 2) * qF (chainF G (j + 1)) v =
        -(stepFactor lam ^ 2 *
            stationaryRowOrdinaryL (chainF G j 0) v) / (v : ℂ) +
          (stepFactor lam ^ 2 * chainF G (j + 1) 0 0) / (v : ℂ) -
          (stepFactor lam ^ 2 * chainF G j 0 0) / (v : ℂ) ^ 3 := by
    simpa [chainF] using hsplit
  calc
    -(stepFactor lam ^ (j + 2)) *
        qF (chainF G (j + 1)) v =
        stepFactor lam ^ j *
          (-(stepFactor lam ^ 2) *
            qF (chainF G (j + 1)) v) := by
      rw [pow_add]
      ring
    _ = stepFactor lam ^ j *
          (-(stepFactor lam ^ 2 *
              stationaryRowOrdinaryL (chainF G j 0) v) / (v : ℂ) +
            (stepFactor lam ^ 2 * chainF G (j + 1) 0 0) / (v : ℂ) -
            (stepFactor lam ^ 2 * chainF G j 0 0) / (v : ℂ) ^ 3) := by
          rw [hsplit']
    _ = _ := by
      rw [pow_add]
      ring

/-- Sum the complete finite q_j endpoint ledger at one nonresonant
Morse endpoint. The first term is the unpeeled divided difference; every
later term is split into its ordinary derivative contribution and the two
successive saddle corrections. This is the finite-order bridge from the
q_j ledger to the all-order endpoint coefficient package. -/
theorem finite_chirp_endpoint_sum_split
    {G : ℕ → ℝ → ℂ} (hG : IsTower G)
    (lam v : ℝ) (K : ℕ) (hv : v ≠ 0) :
    (∑ j ∈ Finset.range (K + 1),
      -(stepFactor lam ^ (j + 1)) * qF (chainF G j) v) =
      -(stepFactor lam * G 0 v) / (v : ℂ) +
        (stepFactor lam * G 0 0) / (v : ℂ) +
        ∑ j ∈ Finset.range K,
          (-(stepFactor lam ^ (j + 2) *
              stationaryRowOrdinaryL (chainF G j 0) v) / (v : ℂ) +
            (stepFactor lam ^ (j + 2) *
              chainF G (j + 1) 0 0) / (v : ℂ) -
            (stepFactor lam ^ (j + 2) *
              chainF G j 0 0) / (v : ℂ) ^ 3) := by
  induction K with
  | zero =>
      simpa [chainF, pow_one] using
        (finite_chirp_first_endpoint_split hG lam v hv)
  | succ K ih =>
      have hindex : K.succ + 1 = (K + 1) + 1 := by omega
      rw [hindex]
      conv_lhs => rw [Finset.sum_range_succ]
      rw [ih]
      rw [Finset.sum_range_succ]
      have hlast :
          -(stepFactor lam ^ ((K + 1) + 1)) *
              qF (chainF G (K + 1)) v =
            -(stepFactor lam ^ (K + 2) *
                stationaryRowOrdinaryL (chainF G K 0) v) / (v : ℂ) +
              (stepFactor lam ^ (K + 2) *
                chainF G (K + 1) 0 0) / (v : ℂ) -
              (stepFactor lam ^ (K + 2) *
                chainF G K 0 0) / (v : ℂ) ^ 3 := by
        simpa [Nat.add_assoc] using
          (finite_chirp_endpoint_split_succ hG K lam v hv)
      rw [hlast]
      ring

/-- The same complete finite endpoint ledger with every central saddle
value replaced by its even-derivative coefficient
G^(2j)(0)/(2^j j!). -/
theorem finite_chirp_endpoint_sum_split_derivatives
    {G : ℕ → ℝ → ℂ} (hG : IsTower G)
    (lam v : ℝ) (K : ℕ) (hv : v ≠ 0) :
    (∑ j ∈ Finset.range (K + 1),
      -(stepFactor lam ^ (j + 1)) * qF (chainF G j) v) =
      -(stepFactor lam * G 0 v) / (v : ℂ) +
        (stepFactor lam * G 0 0) / (v : ℂ) +
        ∑ j ∈ Finset.range K,
          (-(stepFactor lam ^ (j + 2) *
              stationaryRowOrdinaryL (chainF G j 0) v) / (v : ℂ) +
            (stepFactor lam ^ (j + 2) *
              (G (2 * (j + 1)) 0 /
                (2 ^ (j + 1) * ((j + 1).factorial : ℂ)))) /
              (v : ℂ) -
            (stepFactor lam ^ (j + 2) *
              (G (2 * j) 0 / (2 ^ j * (j.factorial : ℂ)))) /
              (v : ℂ) ^ 3) := by
  rw [finite_chirp_endpoint_sum_split hG lam v K hv]
  simp_rw [chainF_coeff]

/-- The complete finite-chirp endpoint ledger, with all q_j terms collected
at the two true Morse endpoints. The two endpoint packages are kept intact:
this identity is valid when both endpoints are off resonance, and asks for no
termwise estimate or artificial cutoff in the q_j index. -/
theorem finite_chirp_endpoint_boundary_sum_split
    {G : ℕ → ℝ → ℂ} (hG : IsTower G)
    (lam a b : ℝ) (K : ℕ) (ha : a ≠ 0) (hb : b ≠ 0) :
    -(∑ j ∈ Finset.range (K + 1),
        stepFactor lam ^ (j + 1) *
          (qF (chainF G j) b * chirp lam b -
            qF (chainF G j) a * chirp lam a)) =
      (-(stepFactor lam * G 0 b) / (b : ℂ) +
        (stepFactor lam * G 0 0) / (b : ℂ) +
        ∑ j ∈ Finset.range K,
          (-(stepFactor lam ^ (j + 2) *
              stationaryRowOrdinaryL (chainF G j 0) b) / (b : ℂ) +
            (stepFactor lam ^ (j + 2) *
              chainF G (j + 1) 0 0) / (b : ℂ) -
            (stepFactor lam ^ (j + 2) *
              chainF G j 0 0) / (b : ℂ) ^ 3)) * chirp lam b -
      (-(stepFactor lam * G 0 a) / (a : ℂ) +
        (stepFactor lam * G 0 0) / (a : ℂ) +
        ∑ j ∈ Finset.range K,
          (-(stepFactor lam ^ (j + 2) *
              stationaryRowOrdinaryL (chainF G j 0) a) / (a : ℂ) +
            (stepFactor lam ^ (j + 2) *
              chainF G (j + 1) 0 0) / (a : ℂ) -
            (stepFactor lam ^ (j + 2) *
              chainF G j 0 0) / (a : ℂ) ^ 3)) * chirp lam a := by
  have hBmul :
      (∑ j ∈ Finset.range (K + 1),
          -(stepFactor lam ^ (j + 1)) * qF (chainF G j) b) *
          chirp lam b =
        -(∑ j ∈ Finset.range (K + 1),
          stepFactor lam ^ (j + 1) *
            (qF (chainF G j) b * chirp lam b)) := by
    calc
      _ = ∑ j ∈ Finset.range (K + 1),
            (-(stepFactor lam ^ (j + 1)) * qF (chainF G j) b) *
              chirp lam b := by rw [Finset.sum_mul]
      _ = ∑ j ∈ Finset.range (K + 1),
            -(stepFactor lam ^ (j + 1) *
              (qF (chainF G j) b * chirp lam b)) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = _ := by rw [Finset.sum_neg_distrib]
  have hAmul :
      (∑ j ∈ Finset.range (K + 1),
          -(stepFactor lam ^ (j + 1)) * qF (chainF G j) a) *
          chirp lam a =
        -(∑ j ∈ Finset.range (K + 1),
          stepFactor lam ^ (j + 1) *
            (qF (chainF G j) a * chirp lam a)) := by
    calc
      _ = ∑ j ∈ Finset.range (K + 1),
            (-(stepFactor lam ^ (j + 1)) * qF (chainF G j) a) *
              chirp lam a := by rw [Finset.sum_mul]
      _ = ∑ j ∈ Finset.range (K + 1),
            -(stepFactor lam ^ (j + 1) *
              (qF (chainF G j) a * chirp lam a)) := by
            apply Finset.sum_congr rfl
            intro j hj
            ring
      _ = _ := by rw [Finset.sum_neg_distrib]
  have hdistrib :
      (∑ j ∈ Finset.range (K + 1),
        stepFactor lam ^ (j + 1) *
          (qF (chainF G j) b * chirp lam b -
            qF (chainF G j) a * chirp lam a)) =
        (∑ j ∈ Finset.range (K + 1),
          stepFactor lam ^ (j + 1) *
            (qF (chainF G j) b * chirp lam b)) -
        (∑ j ∈ Finset.range (K + 1),
          stepFactor lam ^ (j + 1) *
            (qF (chainF G j) a * chirp lam a)) := by
    calc
      _ = ∑ j ∈ Finset.range (K + 1),
            (stepFactor lam ^ (j + 1) *
                (qF (chainF G j) b * chirp lam b) -
              stepFactor lam ^ (j + 1) *
                (qF (chainF G j) a * chirp lam a)) := by
          apply Finset.sum_congr rfl
          intro j hj
          ring
      _ = _ := by rw [Finset.sum_sub_distrib]
  have hsplit :
      -(∑ j ∈ Finset.range (K + 1),
        stepFactor lam ^ (j + 1) *
          (qF (chainF G j) b * chirp lam b -
            qF (chainF G j) a * chirp lam a)) =
        (∑ j ∈ Finset.range (K + 1),
          -(stepFactor lam ^ (j + 1)) * qF (chainF G j) b) *
            chirp lam b -
        (∑ j ∈ Finset.range (K + 1),
          -(stepFactor lam ^ (j + 1)) * qF (chainF G j) a) *
            chirp lam a := by
    rw [hdistrib, neg_sub]
    have hA :
        (∑ j ∈ Finset.range (K + 1),
          stepFactor lam ^ (j + 1) *
            (qF (chainF G j) a * chirp lam a)) =
          -((∑ j ∈ Finset.range (K + 1),
              -(stepFactor lam ^ (j + 1)) * qF (chainF G j) a) *
              chirp lam a) := by
      calc
        _ = -(-∑ j ∈ Finset.range (K + 1),
              stepFactor lam ^ (j + 1) *
                (qF (chainF G j) a * chirp lam a)) := by ring
        _ = _ := by rw [← hAmul]
    have hB :
        (∑ j ∈ Finset.range (K + 1),
          stepFactor lam ^ (j + 1) *
            (qF (chainF G j) b * chirp lam b)) =
          -((∑ j ∈ Finset.range (K + 1),
              -(stepFactor lam ^ (j + 1)) * qF (chainF G j) b) *
              chirp lam b) := by
      calc
        _ = -(-∑ j ∈ Finset.range (K + 1),
              stepFactor lam ^ (j + 1) *
                (qF (chainF G j) b * chirp lam b)) := by ring
        _ = _ := by rw [← hBmul]
    rw [hA, hB]
    ring
  rw [hsplit,
    finite_chirp_endpoint_sum_split hG lam b K hb,
    finite_chirp_endpoint_sum_split hG lam a K ha]

/-- The full two-endpoint q_j boundary package for an actual stationary row.
The saddle values remain in chainF form here; the companion endpoint sum
theorem replaces them by the explicit even derivatives G^(2j)(0)/(2^j j!). -/
theorem stationaryRow_endpoint_boundary_sum_split
    (h x0 lam : ℝ) (R n K : ℕ) (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) :
    -(∑ j ∈ Finset.range (K + 1),
        stepFactor lam ^ (j + 1) *
          (qF (chainF (stationaryRowTower h x0 R n) j) b * chirp lam b -
            qF (chainF (stationaryRowTower h x0 R n) j) a * chirp lam a)) =
      (-(stepFactor lam * stationaryRowTower h x0 R n 0 b) / (b : ℂ) +
        (stepFactor lam * stationaryRowTower h x0 R n 0 0) / (b : ℂ) +
        ∑ j ∈ Finset.range K,
          (-(stepFactor lam ^ (j + 2) *
              stationaryRowOrdinaryL
                (chainF (stationaryRowTower h x0 R n) j 0) b) / (b : ℂ) +
            (stepFactor lam ^ (j + 2) *
              chainF (stationaryRowTower h x0 R n) (j + 1) 0 0) / (b : ℂ) -
            (stepFactor lam ^ (j + 2) *
              chainF (stationaryRowTower h x0 R n) j 0 0) / (b : ℂ) ^ 3)) *
          chirp lam b -
      (-(stepFactor lam * stationaryRowTower h x0 R n 0 a) / (a : ℂ) +
        (stepFactor lam * stationaryRowTower h x0 R n 0 0) / (a : ℂ) +
        ∑ j ∈ Finset.range K,
          (-(stepFactor lam ^ (j + 2) *
              stationaryRowOrdinaryL
                (chainF (stationaryRowTower h x0 R n) j 0) a) / (a : ℂ) +
            (stepFactor lam ^ (j + 2) *
              chainF (stationaryRowTower h x0 R n) (j + 1) 0 0) / (a : ℂ) -
            (stepFactor lam ^ (j + 2) *
              chainF (stationaryRowTower h x0 R n) j 0 0) / (a : ℂ) ^ 3)) *
          chirp lam a :=
  finite_chirp_endpoint_boundary_sum_split
    (isTower_stationaryRowTower h x0 R n) lam a b K ha hb

/-- The complete endpoint coefficient for a stationary row, with every
central saddle value written as an even derivative of the original symbol.
The ordinary derivative term is deliberately retained in Morse coordinates;
its identification with the original Lemma-A derivative sequence is the
next change-of-variable obligation. -/
noncomputable def stationaryRowEndpointLedger
    (h x0 lam : ℝ) (R n K : ℕ) (v : ℝ) : ℂ :=
  -(stepFactor lam * stationaryRowTower h x0 R n 0 v) / (v : ℂ) +
    (stepFactor lam * stationaryRowTower h x0 R n 0 0) / (v : ℂ) +
    ∑ j ∈ Finset.range K,
      (-(stepFactor lam ^ (j + 2) *
          stationaryRowOrdinaryL
            (chainF (stationaryRowTower h x0 R n) j 0) v) / (v : ℂ) +
        (stepFactor lam ^ (j + 2) *
          (stationaryRowTower h x0 R n (2 * (j + 1)) 0 /
            (2 ^ (j + 1) * ((j + 1).factorial : ℂ)))) / (v : ℂ) -
        (stepFactor lam ^ (j + 2) *
          (stationaryRowTower h x0 R n (2 * j) 0 /
            (2 ^ j * (j.factorial : ℂ)))) / (v : ℂ) ^ 3)

/-- Two-endpoint aggregation with the full q_j ledger expressed directly
through even derivatives of the stationary-row symbol at the saddle. This
is the finite-K endpoint package used by the later paired-lattice evaluator. -/
theorem stationaryRow_endpoint_boundary_ledger
    (h x0 lam : ℝ) (R n K : ℕ) (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) :
    -(∑ j ∈ Finset.range (K + 1),
        stepFactor lam ^ (j + 1) *
          (qF (chainF (stationaryRowTower h x0 R n) j) b * chirp lam b -
            qF (chainF (stationaryRowTower h x0 R n) j) a * chirp lam a)) =
      stationaryRowEndpointLedger h x0 lam R n K b * chirp lam b -
        stationaryRowEndpointLedger h x0 lam R n K a * chirp lam a := by
  rw [stationaryRow_endpoint_boundary_sum_split h x0 lam R n K a b ha hb]
  simp [stationaryRowEndpointLedger, chainF_coeff]

/-! ### Third boundary coefficient: the q₂ split -/

/-- The q₂ endpoint coefficient splits off the ordinary derivative of the
once-peeled amplitude. Its two central corrections are the saddle values of
the once- and twice-peeled towers. This is the next instance of the same
recurrence as the q₁ identity above. -/
theorem finite_chirp_third_endpoint_split
    {G : ℕ → ℝ → ℂ} (hG : IsTower G) (lam v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ 3) * qF (chainF G 2) v =
      -(stepFactor lam ^ 3 *
          stationaryRowOrdinaryL (chainF G 1 0) v) / (v : ℂ) +
        (stepFactor lam ^ 3 * chainF G 2 0 0) / (v : ℂ) -
        (stepFactor lam ^ 3 * chainF G 1 0 0) / (v : ℂ) ^ 3 := by
  simpa using finite_chirp_endpoint_split_succ hG 1 lam v hv

/-- The first peeled saddle value is G''(0)/2. This names the coefficient
appearing in the j = 1 central endpoint correction. -/
theorem chainF_first_peeled_at_zero (G : ℕ → ℝ → ℂ) :
    chainF G 1 0 0 = G 2 0 / 2 := by
  simpa using (chainF_coeff G 1)

/-- The second peeled saddle value is G⁽⁴⁾(0)/8. -/
theorem chainF_second_peeled_at_zero (G : ℕ → ℝ → ℂ) :
    chainF G 2 0 0 = G 4 0 / 8 := by
  rw [chainF_coeff]
  norm_num


/-- The second endpoint split specialized to the actual stationary-row
global symbol. The central coefficient is explicitly its second derivative
at the saddle, divided by two. -/
theorem stationaryRow_second_endpoint_split
    (h x0 lam : ℝ) (R n : ℕ) (v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ 2) *
        qF (chainF (stationaryRowTower h x0 R n) 1) v =
      -(stepFactor lam ^ 2 *
          (stationaryRowOrdinaryL (stationaryRowTower h x0 R n 0) v)) /
          (v : ℂ) +
        (stepFactor lam ^ 2 *
          (stationaryRowTower h x0 R n 2 0 / 2)) / (v : ℂ) -
        (stepFactor lam ^ 2 *
          stationaryRowTower h x0 R n 0 0) / (v : ℂ) ^ 3 := by
  rw [finite_chirp_second_endpoint_split
    (isTower_stationaryRowTower h x0 R n) lam v hv,
    chainF_first_peeled_at_zero]
  


/-- Uniform successor-level endpoint split for the actual
stationary-row symbol. The saddle coefficients are kept as chainF values
here so this theorem is uniform in the derivative order. -/
theorem stationaryRow_endpoint_split_succ
    (h x0 lam : ℝ) (R n j : ℕ) (v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ (j + 2)) *
        qF (chainF (stationaryRowTower h x0 R n) (j + 1)) v =
      -(stepFactor lam ^ (j + 2) *
          (stationaryRowOrdinaryL
            (chainF (stationaryRowTower h x0 R n) j 0) v)) /
          (v : ℂ) +
        (stepFactor lam ^ (j + 2) *
          chainF (stationaryRowTower h x0 R n) (j + 1) 0 0) /
          (v : ℂ) -
        (stepFactor lam ^ (j + 2) *
          chainF (stationaryRowTower h x0 R n) j 0 0) /
          (v : ℂ) ^ 3 :=
  finite_chirp_endpoint_split_succ
    (isTower_stationaryRowTower h x0 R n) j lam v hv

/-- All-order stationary-row split with the central corrections
written as even derivatives at the saddle. This is the form used to compare
the finite-chirp endpoint ledger with the all-order endpoint coefficients. -/
theorem stationaryRow_endpoint_split_succ_derivatives
    (h x0 lam : ℝ) (R n j : ℕ) (v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ (j + 2)) *
        qF (chainF (stationaryRowTower h x0 R n) (j + 1)) v =
      -(stepFactor lam ^ (j + 2) *
          (stationaryRowOrdinaryL
            (chainF (stationaryRowTower h x0 R n) j 0) v)) /
          (v : ℂ) +
        (stepFactor lam ^ (j + 2) *
          (stationaryRowTower h x0 R n (2 * (j + 1)) 0 /
            (2 ^ (j + 1) * ((j + 1).factorial : ℂ)))) /
          (v : ℂ) -
        (stepFactor lam ^ (j + 2) *
          (stationaryRowTower h x0 R n (2 * j) 0 /
            (2 ^ j * (j.factorial : ℂ)))) /
          (v : ℂ) ^ 3 := by
  rw [stationaryRow_endpoint_split_succ h x0 lam R n j v hv,
    chainF_coeff (stationaryRowTower h x0 R n) (j + 1),
    chainF_coeff (stationaryRowTower h x0 R n) j]

/-- The q₂ split for the actual stationary-row global symbol. Both saddle
corrections are expressed directly through the second and fourth derivatives
of the original symbol at the saddle. -/
theorem stationaryRow_third_endpoint_split
    (h x0 lam : ℝ) (R n : ℕ) (v : ℝ) (hv : v ≠ 0) :
    -(stepFactor lam ^ 3) *
        qF (chainF (stationaryRowTower h x0 R n) 2) v =
      -(stepFactor lam ^ 3 *
          (stationaryRowOrdinaryL
            (chainF (stationaryRowTower h x0 R n) 1 0) v)) /
          (v : ℂ) +
        (stepFactor lam ^ 3 *
          (stationaryRowTower h x0 R n 4 0 / 8)) / (v : ℂ) -
        (stepFactor lam ^ 3 *
          (stationaryRowTower h x0 R n 2 0 / 2)) / (v : ℂ) ^ 3 := by
  rw [finite_chirp_third_endpoint_split
    (isTower_stationaryRowTower h x0 R n) lam v hv,
    chainF_second_peeled_at_zero,
    chainF_first_peeled_at_zero]

/-- The same first-endpoint split for the actual stationary-row symbol.
At a resonant endpoint (v = 0), use qF without separating its two summands. -/
theorem stationaryRow_first_endpoint_split
    (h x0 lam : ℝ) (R n : ℕ) (v : ℝ) (hv : v ≠ 0) :
    -stepFactor lam *
        qF (stationaryRowTower h x0 R n) v =
      -(stepFactor lam * stationaryRowTower h x0 R n 0 v) / (v : ℂ) +
        (stepFactor lam * stationaryRowTower h x0 R n 0 0) / (v : ℂ) :=
  finite_chirp_first_endpoint_split
    (isTower_stationaryRowTower h x0 R n) lam v hv

/-- Rewrite the first boundary term at both true Morse endpoints. The
identity keeps the central corrections paired with the ordinary coefficients;
it is deliberately restricted to nonzero endpoints and makes no claim that
either summand can be evaluated at the transition v = 0. -/
theorem stationaryRow_first_boundary_rewrite
    (h x0 lam : ℝ) (R n : ℕ) (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) :
    -stepFactor lam ^ 1 *
        (qF (stationaryRowTower h x0 R n) b * chirp lam b -
          qF (stationaryRowTower h x0 R n) a * chirp lam a)
      =
      ((-(stepFactor lam *
            stationaryRowTower h x0 R n 0 b) / (b : ℂ) +
          (stepFactor lam *
            stationaryRowTower h x0 R n 0 0) / (b : ℂ)) * chirp lam b)
        - ((-(stepFactor lam *
            stationaryRowTower h x0 R n 0 a) / (a : ℂ) +
          (stepFactor lam *
            stationaryRowTower h x0 R n 0 0) / (a : ℂ)) * chirp lam a) := by
  rw [pow_one]
  calc
    -stepFactor lam *
        (qF (stationaryRowTower h x0 R n) b * chirp lam b -
          qF (stationaryRowTower h x0 R n) a * chirp lam a)
      = (-stepFactor lam * qF (stationaryRowTower h x0 R n) b) *
            chirp lam b -
          (-stepFactor lam * qF (stationaryRowTower h x0 R n) a) *
            chirp lam a := by ring
    _ = _ := by
      rw [stationaryRow_first_endpoint_split h x0 lam R n b hb,
        stationaryRow_first_endpoint_split h x0 lam R n a ha]

/-- Rewrite the second boundary term at both true Morse endpoints.
As for j = 0, each split is valid only off resonance; the combined q₁
expression remains the object to use when either endpoint is v = 0. -/
theorem stationaryRow_second_boundary_rewrite
    (h x0 lam : ℝ) (R n : ℕ) (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) :
    -(stepFactor lam ^ 2) *
        (qF (chainF (stationaryRowTower h x0 R n) 1) b * chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) 1) a * chirp lam a)
      =
      ((-(stepFactor lam ^ 2 *
            (stationaryRowOrdinaryL (stationaryRowTower h x0 R n 0) b)) /
            (b : ℂ) +
          (stepFactor lam ^ 2 *
            (stationaryRowTower h x0 R n 2 0 / 2)) / (b : ℂ) -
          (stepFactor lam ^ 2 *
            stationaryRowTower h x0 R n 0 0) / (b : ℂ) ^ 3) * chirp lam b)
        - ((-(stepFactor lam ^ 2 *
            (stationaryRowOrdinaryL (stationaryRowTower h x0 R n 0) a)) /
            (a : ℂ) +
          (stepFactor lam ^ 2 *
            (stationaryRowTower h x0 R n 2 0 / 2)) / (a : ℂ) -
          (stepFactor lam ^ 2 *
            stationaryRowTower h x0 R n 0 0) / (a : ℂ) ^ 3) * chirp lam a) := by
  calc
    -(stepFactor lam ^ 2) *
        (qF (chainF (stationaryRowTower h x0 R n) 1) b * chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) 1) a * chirp lam a)
      = (-(stepFactor lam ^ 2) *
            qF (chainF (stationaryRowTower h x0 R n) 1) b) * chirp lam b -
          (-(stepFactor lam ^ 2) *
            qF (chainF (stationaryRowTower h x0 R n) 1) a) * chirp lam a := by
              ring
    _ = _ := by
      rw [stationaryRow_second_endpoint_split h x0 lam R n b hb,
        stationaryRow_second_endpoint_split h x0 lam R n a ha]



/-- Rewrite the q₂ boundary contribution at both true Morse endpoints.
As at the previous orders, this is an off-resonance identity; when an endpoint
is v = 0, retain the original smooth q₂ expression. -/
theorem stationaryRow_third_boundary_rewrite
    (h x0 lam : ℝ) (R n : ℕ) (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) :
    -(stepFactor lam ^ 3) *
        (qF (chainF (stationaryRowTower h x0 R n) 2) b * chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) 2) a * chirp lam a)
      =
      ((-(stepFactor lam ^ 3 *
            (stationaryRowOrdinaryL
              (chainF (stationaryRowTower h x0 R n) 1 0) b)) / (b : ℂ) +
          (stepFactor lam ^ 3 *
            (stationaryRowTower h x0 R n 4 0 / 8)) / (b : ℂ) -
          (stepFactor lam ^ 3 *
            (stationaryRowTower h x0 R n 2 0 / 2)) / (b : ℂ) ^ 3) *
            chirp lam b)
        - ((-(stepFactor lam ^ 3 *
            (stationaryRowOrdinaryL
              (chainF (stationaryRowTower h x0 R n) 1 0) a)) / (a : ℂ) +
          (stepFactor lam ^ 3 *
            (stationaryRowTower h x0 R n 4 0 / 8)) / (a : ℂ) -
          (stepFactor lam ^ 3 *
            (stationaryRowTower h x0 R n 2 0 / 2)) / (a : ℂ) ^ 3) *
            chirp lam a) := by
  calc
    -(stepFactor lam ^ 3) *
        (qF (chainF (stationaryRowTower h x0 R n) 2) b * chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) 2) a * chirp lam a)
      = (-(stepFactor lam ^ 3) *
            qF (chainF (stationaryRowTower h x0 R n) 2) b) * chirp lam b -
          (-(stepFactor lam ^ 3) *
            qF (chainF (stationaryRowTower h x0 R n) 2) a) * chirp lam a := by
              ring
    _ = _ := by
      rw [stationaryRow_third_endpoint_split h x0 lam R n b hb,
        stationaryRow_third_endpoint_split h x0 lam R n a ha]

/-- Uniform successor-level rewrite of the q_j boundary term at both
true Morse endpoints. It remains an off-resonance formula: if either endpoint
is zero, retain the original smooth q_j expression there. -/
theorem stationaryRow_boundary_rewrite_succ
    (h x0 lam : ℝ) (R n j : ℕ) (a b : ℝ)
    (ha : a ≠ 0) (hb : b ≠ 0) :
    -(stepFactor lam ^ (j + 2)) *
        (qF (chainF (stationaryRowTower h x0 R n) (j + 1)) b *
            chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) (j + 1)) a *
            chirp lam a)
      =
      ((-(stepFactor lam ^ (j + 2) *
            (stationaryRowOrdinaryL
              (chainF (stationaryRowTower h x0 R n) j 0) b)) /
            (b : ℂ) +
          (stepFactor lam ^ (j + 2) *
            chainF (stationaryRowTower h x0 R n) (j + 1) 0 0) /
            (b : ℂ) -
          (stepFactor lam ^ (j + 2) *
            chainF (stationaryRowTower h x0 R n) j 0 0) /
            (b : ℂ) ^ 3) * chirp lam b)
        - ((-(stepFactor lam ^ (j + 2) *
            (stationaryRowOrdinaryL
              (chainF (stationaryRowTower h x0 R n) j 0) a)) /
            (a : ℂ) +
          (stepFactor lam ^ (j + 2) *
            chainF (stationaryRowTower h x0 R n) (j + 1) 0 0) /
            (a : ℂ) -
          (stepFactor lam ^ (j + 2) *
            chainF (stationaryRowTower h x0 R n) j 0 0) /
            (a : ℂ) ^ 3) * chirp lam a) := by
  calc
    -(stepFactor lam ^ (j + 2)) *
        (qF (chainF (stationaryRowTower h x0 R n) (j + 1)) b *
            chirp lam b -
          qF (chainF (stationaryRowTower h x0 R n) (j + 1)) a *
            chirp lam a)
      = (-(stepFactor lam ^ (j + 2)) *
            qF (chainF (stationaryRowTower h x0 R n) (j + 1)) b) *
            chirp lam b -
          (-(stepFactor lam ^ (j + 2)) *
            qF (chainF (stationaryRowTower h x0 R n) (j + 1)) a) *
            chirp lam a := by
              ring
    _ = _ := by
      rw [stationaryRow_endpoint_split_succ h x0 lam R n j b hb,
        stationaryRow_endpoint_split_succ h x0 lam R n j a ha]

/-- Exact finite-interval change of variables for an actual Poisson row.
The original t-integral becomes an incomplete Fresnel integral on the
corresponding Morse-coordinate interval. -/
theorem stationaryRow_integral_change_variables
    (h c ν : ℝ) (R n : ℕ) (m Y : ℝ)
    (hh : 0 < h) (hc : 0 < c) (hν : 0 < ν)
    (hn : 1 ≤ n) (hm : 0 < m) (hmY : m ≤ Y) :
    ∫ t in m..Y, (ampR h R n t : ℂ) * eF (Fphase c ν) t =
      Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ)) *
        ∫ v in
          vmap (Real.sqrt (c / ν)) m..vmap (Real.sqrt (c / ν)) Y,
          stationaryRowTower h (Real.sqrt (c / ν)) R n 0 v *
            chirp (Real.sqrt (c * ν)) v := by
  let x0 : ℝ := Real.sqrt (c / ν)
  let lam : ℝ := Real.sqrt (c * ν)
  let a : ℝ := vmap x0 m
  let b : ℝ := vmap x0 Y
  let phaseConst : ℂ := Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ))
  let g : ℝ → ℂ := fun t => (ampR h R n t : ℂ) * eF (Fphase c ν) t
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hY : 0 < Y := lt_of_lt_of_le hm hmY
  have hXa : X x0 a = m := by
    exact X_vmap x0 m hx0 hm
  have hXb : X x0 b = Y := by
    exact X_vmap x0 Y hx0 hY
  have hAmp : ContinuousOn (fun t : ℝ => (ampR h R n t : ℂ)) (Set.Ioi 0) :=
    Complex.continuous_ofReal.comp_continuousOn (continuousOn_ampR hh R hn)
  have hPhase : ContinuousOn (Fphase c ν) (Set.Ioi 0) :=
    continuousOn_Fphase c ν
  have hOsc : ContinuousOn (eF (Fphase c ν)) (Set.Ioi 0) :=
    continuousOn_eF (Fphase c ν) (Set.Ioi 0) hPhase
  have hgpos : ContinuousOn g (Set.Ioi 0) := by
    change ContinuousOn
      (fun t : ℝ => (ampR h R n t : ℂ) * eF (Fphase c ν) t) (Set.Ioi 0)
    exact hAmp.mul hOsc
  have himage_pos : X x0 '' Set.uIcc a b ⊆ Set.Ioi 0 := by
    rintro t ⟨v, hv, rfl⟩
    exact X_pos x0 v hx0
  have hg : ContinuousOn g (X x0 '' Set.uIcc a b) :=
    hgpos.mono himage_pos
  have hderiv : ∀ v ∈ Set.uIcc a b,
      HasDerivAt (X x0) (X' x0 v) v :=
    fun v _ => hasDerivAt_X x0 v
  have hderivCont : ContinuousOn (X' x0) (Set.uIcc a b) :=
    (contDiff_X' x0).continuous.continuousOn
  have hsub := intervalIntegral.integral_deriv_smul_comp'
    (f := X x0) (f' := X' x0) (g := g) hderiv hderivCont hg
  have hsub' :
      ∫ v in a..b, (X' x0 v : ℝ) • (g ∘ X x0) v =
        ∫ t in m..Y, g t := by
    simpa [a, b, hXa, hXb] using hsub
  have hpt : ∀ v : ℝ,
      (X' x0 v : ℝ) • g (X x0 v) =
        phaseConst *
          (stationaryRowTower h x0 R n 0 v * chirp lam v) := by
    intro v
    rw [Complex.real_smul]
    change (X' x0 v : ℂ) *
      ((ampR h R n (X x0 v) : ℂ) * eF (Fphase c ν) (X x0 v)) = _
    rw [eF_X c ν hc hν v]
    rw [stationaryRowTower_zero_eq_windowG h x0 R n v hh hx0 hn]
    simp only [windowG]
    ring
  have hfinal : ∫ t in m..Y, g t =
      phaseConst * ∫ v in a..b,
        stationaryRowTower h x0 R n 0 v * chirp lam v := by
    calc
      ∫ t in m..Y, g t =
          ∫ v in a..b, (X' x0 v : ℝ) • (g ∘ X x0) v :=
        hsub'.symm
      _ = ∫ v in a..b,
          phaseConst *
            (stationaryRowTower h x0 R n 0 v * chirp lam v) := by
          exact intervalIntegral.integral_congr (fun v _ => hpt v)
      _ = phaseConst * ∫ v in a..b,
          stationaryRowTower h x0 R n 0 v * chirp lam v := by
          rw [intervalIntegral.integral_const_mul]
  simpa [x0, lam, a, b, phaseConst, g] using hfinal

/-- The original Poisson-row integral, with the complete finite-chirp
expansion inserted. The endpoints are the true transformed endpoints
vmap(x₀,m) and vmap(x₀,Y). -/
theorem stationaryRow_integral_expansion
    (h c ν : ℝ) (R n K : ℕ) (m Y : ℝ)
    (hh : 0 < h) (hc : 0 < c) (hν : 0 < ν)
    (hn : 1 ≤ n) (hm : 0 < m) (hmY : m ≤ Y) :
    ∫ t in m..Y, (ampR h R n t : ℂ) * eF (Fphase c ν) t =
      Complex.exp (2 * Real.pi * I * (-2 * Real.sqrt (c * ν) : ℝ)) *
        stationaryRowChirpExpansion h
          (Real.sqrt (c / ν)) (Real.sqrt (c * ν)) R n K
          (vmap (Real.sqrt (c / ν)) m) (vmap (Real.sqrt (c / ν)) Y) := by
  let x0 : ℝ := Real.sqrt (c / ν)
  let lam : ℝ := Real.sqrt (c * ν)
  let a : ℝ := vmap x0 m
  let b : ℝ := vmap x0 Y
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos hc hν)
  have hlam : lam ≠ 0 :=
    (Real.sqrt_pos.mpr (mul_pos hc hν)).ne'
  have hrow := stationaryRow_finite_chirp_expansion
    h x0 lam R n K a b hlam
  calc
    ∫ t in m..Y, (ampR h R n t : ℂ) * eF (Fphase c ν) t =
        Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ)) *
          ∫ v in a..b, stationaryRowTower h x0 R n 0 v * chirp lam v := by
          simpa [x0, lam, a, b] using
            (stationaryRow_integral_change_variables h c ν R n m Y
              hh hc hν hn hm hmY)
    _ = Complex.exp (2 * Real.pi * I * (-2 * lam : ℝ)) *
          stationaryRowChirpExpansion h x0 lam R n K a b := by
          rw [← hrow]

/-- K=8 finite-interval remainder for the actual transformed row amplitude.
Only the 16th derivative is required to be integrable; no compact cutoff or
lower-derivative L¹ hypotheses are introduced. -/
theorem exists_finite_chirp_stationaryRow_remainder
    (h x0 lam : ℝ) (R n : ℕ)
    (hR : 16 ≤ R) (hα : 0 ≤ stationaryRowAlpha h x0 n)
    (hx0 : 0 < x0)
    {a b : ℝ} (hab : a ≤ b) :
    ∃ C : ℝ, 0 ≤ C ∧
      ‖stepFactor lam ^ 8 *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
        ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 *
            (x0 ^ 2 * (C * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))) := by
  obtain ⟨C, hC, hL1⟩ :=
    exists_integral_norm_iteratedDeriv_symGV_16_le R
      (stationaryRowAlpha h x0 n) hR hα
  have hx02 : 0 < x0 ^ 2 := sq_pos_of_pos hx0
  have htop : Integrable (stationaryRowTower h x0 R n 16) := by
    change Integrable (fun v : ℝ =>
      (x0 ^ 2 : ℂ) *
        symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v)
    exact (integrable_iteratedDeriv_symGV_16 R
      (stationaryRowAlpha h x0 n) hR hα).const_mul
      (x0 ^ 2 : ℂ)
  have hscale :
      (∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) =
        x0 ^ 2 *
          (∫ v : ℝ, ‖symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v‖) := by
    rw [show (fun v : ℝ => ‖stationaryRowTower h x0 R n 16 v‖) =
        (fun v : ℝ => x0 ^ 2 *
          ‖symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v‖) by
          funext v
          simp [stationaryRowTower, Complex.norm_real, Real.norm_eq_abs],
      integral_const_mul]
  have hscaleLe :
      (∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) ≤
        x0 ^ 2 * (C * (R : ℝ) ^ 16 *
          ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12) := by
    rw [hscale]
    exact mul_le_mul_of_nonneg_left hL1 hx02.le
  have hrem := finite_chirp_remainder_G_top_le lam
    (isTower_stationaryRowTower h x0 R n) 8 htop hab
  refine ⟨C, hC, ?_⟩
  calc
    ‖stepFactor lam ^ 8 *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
        ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
            (hadNorm 8 0 *
              ∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) := hrem
    _ ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 *
            (x0 ^ 2 * (C * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hscaleLe (hadNorm_nonneg 8 0))
        (by positivity)

/-- One fixed constant controls the order-16 global-symbol envelope
for every R, every nonnegative sinc parameter, and every Morse coordinate. -/
noncomputable def stationaryRowOrder16Constant : ℝ :=
  Classical.choose exists_symGV_order16_envelope

theorem stationaryRowOrder16Constant_spec :
    0 ≤ stationaryRowOrder16Constant ∧
      ∀ (R : ℕ) (α v : ℝ), 16 ≤ R → 0 ≤ α →
        |iteratedDeriv 16 (symGV α R) v| ≤
          stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
            ((1 + |v|)⁻¹) ^ 12 := by
  unfold stationaryRowOrder16Constant
  exact Classical.choose_spec exists_symGV_order16_envelope

/-- The L¹ norm of the top complex symbol derivative is bounded using the
same fixed constant for all rows. -/
theorem integral_norm_symGVComplexTower_16_le_fixed_constant
    (R : ℕ) (α : ℝ) (hR : 16 ≤ R) (hα : 0 ≤ α) :
    ∫ v : ℝ, ‖symGVComplexTower α R 16 v‖ ≤
      stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
        ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12 := by
  have hconst := stationaryRowOrder16Constant_spec
  have hnorm : Integrable (fun v : ℝ => ‖symGVComplexTower α R 16 v‖) :=
    (integrable_iteratedDeriv_symGV_16 R α hR hα).norm
  have hmajor : Integrable (fun v : ℝ =>
      (stationaryRowOrder16Constant * (R : ℝ) ^ 16) *
        ((1 + |v|)⁻¹) ^ 12) :=
    (integrable_symGV_order16_envelope).const_mul
      (stationaryRowOrder16Constant * (R : ℝ) ^ 16)
  calc
    ∫ v : ℝ, ‖symGVComplexTower α R 16 v‖
        ≤ ∫ v : ℝ,
            (stationaryRowOrder16Constant * (R : ℝ) ^ 16) *
              ((1 + |v|)⁻¹) ^ 12 :=
          integral_mono hnorm hmajor (fun v => by
            have hv := hconst.2 R α v hR hα
            change ‖symGVComplexTower α R 16 v‖ ≤ _
            change ‖((iteratedDeriv 16
              (fun x : ℝ => symGV α R x) v : ℝ) : ℂ)‖ ≤ _
            rw [Complex.norm_real, Real.norm_eq_abs]
            simpa [mul_assoc, mul_comm, mul_left_comm] using hv)
    _ = stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
          ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12 := by
          rw [integral_const_mul]

/-- Fixed-constant K=8 remainder for an actual stationary row. Unlike the
existential envelope theorem above, this bound uses one and the same
constant for every row, which is what permits summation over a call set. -/
theorem finite_chirp_stationaryRow_remainder_le_fixed_constant
    (h x0 lam : ℝ) (R n : ℕ)
    (hR : 16 ≤ R) (hα : 0 ≤ stationaryRowAlpha h x0 n)
    (hx0 : 0 < x0)
    {a b : ℝ} (hab : a ≤ b) :
    ‖stepFactor lam ^ 8 *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
        (hadNorm 8 0 *
          (x0 ^ 2 *
            (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))) := by
  have hx02 : 0 < x0 ^ 2 := sq_pos_of_pos hx0
  have htop : Integrable (stationaryRowTower h x0 R n 16) := by
    change Integrable (fun v : ℝ =>
      (x0 ^ 2 : ℂ) *
        symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v)
    exact (integrable_iteratedDeriv_symGV_16 R
      (stationaryRowAlpha h x0 n) hR hα).const_mul
      (x0 ^ 2 : ℂ)
  have hscale :
      (∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) =
        x0 ^ 2 *
          (∫ v : ℝ,
            ‖symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v‖) := by
    rw [show (fun v : ℝ => ‖stationaryRowTower h x0 R n 16 v‖) =
        (fun v : ℝ => x0 ^ 2 *
          ‖symGVComplexTower (stationaryRowAlpha h x0 n) R 16 v‖) by
          funext v
          simp [stationaryRowTower, Complex.norm_real, Real.norm_eq_abs],
      integral_const_mul]
  have hscaleLe :
      (∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) ≤
        x0 ^ 2 *
          (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
            ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12) := by
    rw [hscale]
    exact mul_le_mul_of_nonneg_left
      (integral_norm_symGVComplexTower_16_le_fixed_constant R
        (stationaryRowAlpha h x0 n) hR hα)
      hx02.le
  have hrem := finite_chirp_remainder_G_top_le lam
    (isTower_stationaryRowTower h x0 R n) 8 htop hab
  calc
    ‖stepFactor lam ^ 8 *
        ∫ v in a..b,
          chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
      ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 *
            ∫ v : ℝ, ‖stationaryRowTower h x0 R n 16 v‖) := hrem
    _ ≤ (1 / (4 * Real.pi * |lam|)) ^ 8 *
          (hadNorm 8 0 *
            (x0 ^ 2 *
              (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
                ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))) :=
      mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hscaleLe (hadNorm_nonneg 8 0))
        (by positivity)

/-- The universal K=8 coefficient after separating the chirp scale
from the row geometry. Its dependence on the smoothing order is R^16. -/
noncomputable def stationaryRowRemainderCoefficient (R : ℕ) : ℝ :=
  (1 / (4 * Real.pi)) ^ 8 * hadNorm 8 0 *
    (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
      ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12)

noncomputable def stationaryRowRemainderBudgetConstant : ℝ :=
  (1 / (4 * Real.pi)) ^ 8 * hadNorm 8 0 *
    (stationaryRowOrder16Constant *
      (∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12) * rowZetaFive ^ 2)

theorem stationaryRowRemainderCoefficient_nonneg (R : ℕ) :
    0 ≤ stationaryRowRemainderCoefficient R := by
  have hC : 0 ≤ stationaryRowOrder16Constant :=
    stationaryRowOrder16Constant_spec.1
  have hH : 0 ≤ hadNorm 8 0 := hadNorm_nonneg 8 0
  have hI : 0 ≤ ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12 := by
    exact integral_nonneg (fun v => by positivity)
  unfold stationaryRowRemainderCoefficient
  positivity

theorem stationaryRowRemainderBudgetConstant_nonneg :
    0 ≤ stationaryRowRemainderBudgetConstant := by
  have hC : 0 ≤ stationaryRowOrder16Constant :=
    stationaryRowOrder16Constant_spec.1
  have hH : 0 ≤ hadNorm 8 0 := hadNorm_nonneg 8 0
  have hI : 0 ≤ ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12 := by
    exact integral_nonneg (fun v => by positivity)
  have hZ : 0 ≤ rowZetaFive := rowZetaFive_nonneg
  unfold stationaryRowRemainderBudgetConstant
  positivity

/-- The entire reciprocal-fifth mass of the K=8 coefficient is a fixed
constant times R^16. The N-dependence is only the external N^-3. -/
theorem stationaryRowRemainderCoefficient_budget_identity (R : ℕ) :
    stationaryRowRemainderCoefficient R * rowZetaFive ^ 2 =
      stationaryRowRemainderBudgetConstant * (R : ℝ) ^ 16 := by
  unfold stationaryRowRemainderCoefficient stationaryRowRemainderBudgetConstant
  ring

/-- Sum the K=8 stationary-row remainder majorant over every positive
analytic pair (n,k), represented by the full zero-based lattice. This
matches the untruncated k-domain in gcol_poisson. -/
theorem stationaryRowRemainder_full_lattice_budget
    (R : ℕ) (N : ℝ) (hN : 0 < N)
    (hscale : stationaryRowRemainderBudgetConstant * (R : ℝ) ^ 16 ≤ N ^ 2) :
    (∑' p : ℕ × ℕ,
      rowKernel (stationaryRowRemainderCoefficient R) N p) ≤ N⁻¹ := by
  apply tsum_rowKernel_le_one_div
  · exact hN
  · calc
      stationaryRowRemainderCoefficient R * rowZetaFive ^ 2
          = stationaryRowRemainderBudgetConstant * (R : ℝ) ^ 16 :=
            stationaryRowRemainderCoefficient_budget_identity R
      _ ≤ N ^ 2 := hscale

/-! ### A concrete logarithmic smoothing order -/

/-- For n ≥ 64, one step of the elementary induction
n^8 ≤ 2^n. -/
private theorem nat_pow_eight_step (n : ℕ) (hn : 64 ≤ n) :
    (n + 1) ^ 8 ≤ 2 * n ^ 8 := by
  have hnR : (16 : ℝ) ≤ (n : ℝ) := by exact_mod_cast (show 16 ≤ n by omega)
  have hlin : (n : ℝ) + 1 ≤ (17 / 16 : ℝ) * (n : ℝ) := by
    nlinarith
  have hpow :
      ((n : ℝ) + 1) ^ 8 ≤ ((17 / 16 : ℝ) * (n : ℝ)) ^ 8 :=
    pow_le_pow_left₀ (by positivity) hlin 8
  have hratio : (17 / 16 : ℝ) ^ 8 ≤ 2 := by norm_num
  have hreal : (((n + 1 : ℕ) : ℝ) ^ 8) ≤ 2 * (n : ℝ) ^ 8 := by
    rw [Nat.cast_add, Nat.cast_one]
    calc
      ((n : ℝ) + 1) ^ 8 ≤ ((17 / 16 : ℝ) * (n : ℝ)) ^ 8 := hpow
      _ = (17 / 16 : ℝ) ^ 8 * (n : ℝ) ^ 8 := by ring
      _ ≤ 2 * (n : ℝ) ^ 8 :=
        mul_le_mul_of_nonneg_right hratio (by positivity)
  exact_mod_cast hreal

/-- The eighth power of n is at most 2^n once n ≥ 64. -/
private theorem nat_pow_eight_le_two_pow (n : ℕ) (hn : 64 ≤ n) :
    n ^ 8 ≤ 2 ^ n := by
  have haux : ∀ m : ℕ, (64 + m) ^ 8 ≤ 2 ^ (64 + m) := by
    intro m
    induction m with
    | zero =>
        norm_num
    | succ m ih =>
        have hs := nat_pow_eight_step (64 + m) (by omega)
        calc
          (64 + (m + 1)) ^ 8 = ((64 + m) + 1) ^ 8 := by congr 1 <;> omega
          _ ≤ 2 * (64 + m) ^ 8 := hs
          _ ≤ 2 * 2 ^ (64 + m) :=
            Nat.mul_le_mul_left 2 ih
          _ = 2 ^ (64 + (m + 1)) := by
            rw [show 64 + (m + 1) = (64 + m) + 1 by omega, pow_succ]
            ring
  have heq : 64 + (n - 64) = n := by omega
  simpa [heq] using haux (n - 64)

/-- The chosen integer smoothing order: one half of log₂ N, rounded down.
It is Θ(log N), and the fixed factor 1/2 leaves room in the row-remainder
budget. -/
noncomputable def stationaryRowLogOrder (N : ℕ) : ℕ :=
  Nat.log 2 N / 2

theorem stationaryRowLogOrder_ge64 (N : ℕ) (hN : 2 ^ 128 ≤ N) :
    64 ≤ stationaryRowLogOrder N := by
  have hlog : 128 ≤ Nat.log 2 N :=
    Nat.le_log_of_pow_le (by norm_num) hN
  unfold stationaryRowLogOrder
  omega

/-- For the half-log order, r^16 ≤ N. This follows from
r^8 ≤ 2^r and 2^(2r) ≤ 2^(log₂ N) ≤ N. -/
theorem stationaryRowLogOrder_pow16_le (N : ℕ) (hN : 2 ^ 128 ≤ N) :
    (stationaryRowLogOrder N) ^ 16 ≤ N := by
  let r : ℕ := stationaryRowLogOrder N
  have hr64 : 64 ≤ r := by
    dsimp [r]
    exact stationaryRowLogOrder_ge64 N hN
  have hr8 : r ^ 8 ≤ 2 ^ r := nat_pow_eight_le_two_pow r hr64
  have hr2 : 2 * r ≤ Nat.log 2 N := by
    dsimp [r, stationaryRowLogOrder]
    simpa [Nat.mul_comm] using
      (Nat.div_mul_le_self (Nat.log 2 N) 2)
  have hpow : 2 ^ (2 * r) ≤ N := by
    calc
      2 ^ (2 * r) ≤ 2 ^ (Nat.log 2 N) :=
        Nat.pow_le_pow_right (by norm_num) hr2
      _ ≤ N := Nat.pow_log_le_self 2 (by omega)
  calc
    r ^ 16 = r ^ 8 * r ^ 8 := by ring
    _ ≤ 2 ^ r * 2 ^ r := Nat.mul_le_mul hr8 hr8
    _ = 2 ^ (2 * r) := by rw [← pow_add]; congr 1 <;> omega
    _ ≤ N := hpow

/-- A completely explicit threshold beyond which the fixed row coefficient
is absorbed by the power of N. -/
noncomputable def stationaryRowBudgetThreshold : ℕ :=
  max (2 ^ 128) (Nat.floor stationaryRowRemainderBudgetConstant + 1)

theorem stationaryRowLogOrder_scale_budget
    (N : ℕ) (hN : stationaryRowBudgetThreshold ≤ N) :
    stationaryRowRemainderBudgetConstant *
        (stationaryRowLogOrder N : ℝ) ^ 16 ≤ (N : ℝ) ^ 2 := by
  have hC : 0 ≤ stationaryRowRemainderBudgetConstant :=
    stationaryRowRemainderBudgetConstant_nonneg
  have hN128 : 2 ^ 128 ≤ N :=
    (le_max_left _ _).trans hN
  have hfloor : stationaryRowRemainderBudgetConstant <
      (Nat.floor stationaryRowRemainderBudgetConstant : ℝ) + 1 :=
    Nat.lt_floor_add_one _
  have hfloorN : Nat.floor stationaryRowRemainderBudgetConstant + 1 ≤ N :=
    (le_max_right _ _).trans hN
  have hCN : stationaryRowRemainderBudgetConstant ≤ (N : ℝ) := by
    have hcast :
        (Nat.floor stationaryRowRemainderBudgetConstant : ℝ) + 1 ≤ (N : ℝ) := by
      exact_mod_cast hfloorN
    exact (le_of_lt hfloor).trans hcast
  have hR16 : (stationaryRowLogOrder N : ℝ) ^ 16 ≤ (N : ℝ) := by
    exact_mod_cast stationaryRowLogOrder_pow16_le N hN128
  calc
    stationaryRowRemainderBudgetConstant *
        (stationaryRowLogOrder N : ℝ) ^ 16
      ≤ (N : ℝ) * (N : ℝ) :=
        mul_le_mul hCN hR16 (by positivity) (by positivity)
    _ = (N : ℝ) ^ 2 := by ring

/-- After the n⁻² outer weight, the fixed-constant stationary-row remainder
is bounded by the existing reciprocal-fifth row kernel. Here the positive
analytic indices n,k correspond to zero-based call-set coordinates n-1,k-1. -/
theorem stationaryRow_remainder_le_rowKernel
    (h N : ℝ) (R n k : ℕ)
    (hh : 0 < h) (hN : 0 < N) (hR : 16 ≤ R)
    (hn : 1 ≤ n) (hk : 1 ≤ k)
    {a b : ℝ} (hab : a ≤ b) :
    ((n : ℝ) ^ 2)⁻¹ *
      ‖stepFactor (Real.sqrt ((n : ℝ) * N * (k : ℝ))) ^ 8 *
        ∫ v in a..b,
          chainF
            (stationaryRowTower h
              (Real.sqrt ((n : ℝ) * N / (k : ℝ))) R n) 8 0 v *
            chirp (Real.sqrt ((n : ℝ) * N * (k : ℝ))) v‖
      ≤ rowKernel (stationaryRowRemainderCoefficient R) N (n - 1, k - 1) := by
  let nr : ℝ := (n : ℝ)
  let kr : ℝ := (k : ℝ)
  let x0 : ℝ := Real.sqrt (nr * N / kr)
  let lam : ℝ := Real.sqrt (nr * N * kr)
  have hn0 : 0 < nr := by
    dsimp [nr]
    exact_mod_cast (show 0 < n by omega)
  have hk0 : 0 < kr := by
    dsimp [kr]
    exact_mod_cast (show 0 < k by omega)
  have hx0 : 0 < x0 := Real.sqrt_pos.mpr (div_pos (mul_pos hn0 hN) hk0)
  have hlam : 0 < lam := Real.sqrt_pos.mpr (mul_pos (mul_pos hn0 hN) hk0)
  have hα : 0 ≤ stationaryRowAlpha h x0 n := by
    unfold stationaryRowAlpha
    positivity
  have hrem := finite_chirp_stationaryRow_remainder_le_fixed_constant
    h x0 lam R n hR hα hx0 hab
  have hx0sq : x0 ^ 2 = nr * N / kr := by
    dsimp [x0]
    rw [Real.sq_sqrt (div_nonneg (mul_nonneg hn0.le hN.le) hk0.le)]
  have hlamsq : lam ^ 2 = nr * N * kr := by
    dsimp [lam]
    rw [Real.sq_sqrt (mul_nonneg (mul_nonneg hn0.le hN.le) hk0.le)]
  have hlam8 : lam ^ 8 = (nr * N * kr) ^ 4 := by
    calc
      lam ^ 8 = (lam ^ 2) ^ 4 := by ring
      _ = (nr * N * kr) ^ 4 := by rw [hlamsq]
  have hpi : 4 * Real.pi ≠ 0 := by positivity
  have hchirp :
      (1 / (4 * Real.pi * |lam|)) ^ 8 =
        (1 / (4 * Real.pi)) ^ 8 * ((nr * N * kr) ^ 4)⁻¹ := by
    rw [abs_of_pos hlam]
    calc
      (1 / (4 * Real.pi * lam)) ^ 8 =
          (1 / (4 * Real.pi)) ^ 8 * (lam ^ 8)⁻¹ := by
            field_simp [hpi, hlam.ne']
            <;> ring
      _ = (1 / (4 * Real.pi)) ^ 8 * ((nr * N * kr) ^ 4)⁻¹ := by
            rw [hlam8]
  have hcore := stationary_row_weight_identity_pos N n k hN hn hk
  have hscale :
      (nr ^ 2)⁻¹ *
          ((1 / (4 * Real.pi * |lam|)) ^ 8 *
            (hadNorm 8 0 *
              (x0 ^ 2 *
                (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
                  ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12))))
        = rowKernel (stationaryRowRemainderCoefficient R) N (n - 1, k - 1) := by
    calc
      _ = ((1 / (4 * Real.pi)) ^ 8 * hadNorm 8 0 *
            (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12)) *
          ((nr ^ 2)⁻¹ * (nr * N / kr) *
            ((nr * N * kr) ^ 4)⁻¹) := by
              rw [hchirp, hx0sq]
              ring
      _ = ((1 / (4 * Real.pi)) ^ 8 * hadNorm 8 0 *
            (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
              ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12)) *
          ((N ^ 3)⁻¹ * rowInvFive (n - 1) * rowInvFive (k - 1)) := by
              rw [hcore]
      _ = rowKernel (stationaryRowRemainderCoefficient R) N (n - 1, k - 1) := by
              simp [rowKernel, stationaryRowRemainderCoefficient, div_eq_mul_inv]
              <;> ring
  calc
    ((n : ℝ) ^ 2)⁻¹ *
        ‖stepFactor lam ^ 8 *
          ∫ v in a..b,
            chainF (stationaryRowTower h x0 R n) 8 0 v * chirp lam v‖
      ≤ (nr ^ 2)⁻¹ *
          ((1 / (4 * Real.pi * |lam|)) ^ 8 *
            (hadNorm 8 0 *
              (x0 ^ 2 *
                (stationaryRowOrder16Constant * (R : ℝ) ^ 16 *
                  ∫ v : ℝ, ((1 + |v|)⁻¹) ^ 12)))) :=
        mul_le_mul_of_nonneg_left hrem (by positivity)
    _ = rowKernel (stationaryRowRemainderCoefficient R) N (n - 1, k - 1) := by
        exact hscale


/-! ### Summing the actual row remainders on the full Poisson lattice -/

/-- The weighted K=8 remainder for the row indexed by the zero-based pair
p. Its analytic indices are n = p.1 + 1 and k = p.2 + 1, matching
gcol_poisson's convention. The endpoint functions may be chosen separately
for each row; only a p ≤ b p is needed. -/
noncomputable def stationaryRowRemainderMass
    (h N : ℝ) (R : ℕ) (a b : ℕ × ℕ → ℝ) (p : ℕ × ℕ) : ℝ :=
  let n : ℕ := p.1 + 1
  let k : ℕ := p.2 + 1
  (((n : ℝ) ^ 2)⁻¹ *
    ‖stepFactor (Real.sqrt ((n : ℝ) * N * (k : ℝ))) ^ 8 *
      ∫ v in a p..b p,
        chainF
          (stationaryRowTower h
            (Real.sqrt ((n : ℝ) * N / (k : ℝ))) R n) 8 0 v *
          chirp (Real.sqrt ((n : ℝ) * N * (k : ℝ))) v‖)

/-- Each actual weighted row remainder is dominated by its reciprocal-fifth
kernel term, with no restriction to the stationary cone k ≥ Qn. -/
theorem stationaryRowRemainderMass_le_rowKernel
    (h N : ℝ) (R : ℕ) (a b : ℕ × ℕ → ℝ)
    (hh : 0 < h) (hN : 0 < N) (hR : 16 ≤ R)
    (p : ℕ × ℕ) (hab : a p ≤ b p) :
    stationaryRowRemainderMass h N R a b p ≤
      rowKernel (stationaryRowRemainderCoefficient R) N p := by
  have hn : 1 ≤ p.1 + 1 := by omega
  have hk : 1 ≤ p.2 + 1 := by omega
  simpa [stationaryRowRemainderMass, Nat.add_sub_cancel] using
    (stationaryRow_remainder_le_rowKernel h N R
      (p.1 + 1) (p.2 + 1) hh hN hR hn hk (hab))

/-- The actual K=8 row-remainder family is summable whenever its integration
intervals are correctly oriented. -/
theorem summable_stationaryRowRemainderMass
    (h N : ℝ) (R : ℕ) (a b : ℕ × ℕ → ℝ)
    (hh : 0 < h) (hN : 0 < N) (hR : 16 ≤ R)
    (hab : ∀ p : ℕ × ℕ, a p ≤ b p) :
    Summable (stationaryRowRemainderMass h N R a b) := by
  apply Summable.of_nonneg_of_le
  · intro p
    simp only [stationaryRowRemainderMass]
    positivity
  · intro p
    exact stationaryRowRemainderMass_le_rowKernel
      h N R a b hh hN hR p (hab p)
  · exact summable_rowKernel (stationaryRowRemainderCoefficient R) N

/-- The sum of the actual weighted K=8 stationary-row remainders over all
positive frequencies n and all positive Poisson indices k is at most 1/N,
provided the explicit polylogarithmic coefficient budget holds. -/
theorem tsum_stationaryRowRemainderMass_le_one_div
    (h N : ℝ) (R : ℕ) (a b : ℕ × ℕ → ℝ)
    (hh : 0 < h) (hN : 0 < N) (hR : 16 ≤ R)
    (hscale : stationaryRowRemainderBudgetConstant * (R : ℝ) ^ 16 ≤ N ^ 2)
    (hab : ∀ p : ℕ × ℕ, a p ≤ b p) :
    (∑' p : ℕ × ℕ, stationaryRowRemainderMass h N R a b p) ≤ N⁻¹ := by
  have hmajor : Summable
      (fun p : ℕ × ℕ =>
        rowKernel (stationaryRowRemainderCoefficient R) N p) :=
    summable_rowKernel (stationaryRowRemainderCoefficient R) N
  have hmass : Summable (stationaryRowRemainderMass h N R a b) :=
    summable_stationaryRowRemainderMass h N R a b hh hN hR hab
  calc
    (∑' p : ℕ × ℕ, stationaryRowRemainderMass h N R a b p)
        ≤ ∑' p : ℕ × ℕ,
            rowKernel (stationaryRowRemainderCoefficient R) N p :=
          hmass.tsum_le_tsum
            (fun p => stationaryRowRemainderMass_le_rowKernel
              h N R a b hh hN hR p (hab p)) hmajor
    _ ≤ N⁻¹ :=
      stationaryRowRemainder_full_lattice_budget R N hN hscale


/-- The full-Poisson K=8 remainder is O(1/N) with the explicit
half-logarithmic smoothing order, once N exceeds the fixed threshold above. -/
theorem tsum_stationaryRowRemainderMass_log_order_le_one_div
    (h N : ℝ) (a b : ℕ × ℕ → ℝ)
    (hh : 0 < h) (hab : ∀ p : ℕ × ℕ, a p ≤ b p)
    (Nnat : ℕ) (hN : stationaryRowBudgetThreshold ≤ Nnat)
    (hNcast : (Nnat : ℝ) = N) :
    (∑' p : ℕ × ℕ,
      stationaryRowRemainderMass h N (stationaryRowLogOrder Nnat) a b p) ≤ N⁻¹ := by
  have hNpos : 0 < N := by
    rw [← hNcast]
    have : 0 < Nnat := by
      have hlarge : 0 < 2 ^ 128 := by positivity
      exact lt_of_lt_of_le hlarge (le_trans (le_max_left _ _) hN)
    exact_mod_cast this
  have hR : 16 ≤ stationaryRowLogOrder Nnat := by
    exact (by norm_num : 16 ≤ 64).trans
      (stationaryRowLogOrder_ge64 Nnat ((le_max_left _ _).trans hN))
  have hscale :
      stationaryRowRemainderBudgetConstant *
        (stationaryRowLogOrder Nnat : ℝ) ^ 16 ≤ N ^ 2 := by
    rw [← hNcast]
    exact stationaryRowLogOrder_scale_budget Nnat hN
  exact tsum_stationaryRowRemainderMass_le_one_div
    h N (stationaryRowLogOrder Nnat) a b hh hNpos hR hscale hab

end ThreeTen
end DirichletDivisor
