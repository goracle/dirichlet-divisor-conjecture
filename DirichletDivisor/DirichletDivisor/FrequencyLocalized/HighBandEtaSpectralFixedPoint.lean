module

public import DirichletDivisor.FrequencyLocalized.HighBandEtaSpectralDFT

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

open GFx

/-- The rounded integer numerator for the DFT character
`exp(-pi * I * m * x_j)`, where `x_j` is the j-th dyadic eta point.
The integer numerator of x_j is exactly `bumpMassGridNumerator`. -/
def highBandEtaSpectralPhaseNumerator
    (p0 r pArg j : ℕ) (m : ℤ) : ℤ :=
  rdivG
    (-(piFx p0) * m * bumpMassGridNumerator r pArg j)
    ((2 : ℤ) ^ pArg)

/-- A DFT character at a dyadic eta node, evaluated by a range-reduced
fixed-point exponential followed by k rounded squarings. -/
def highBandEtaSpectralFixedPointPhase
    (p0 k r pArg j : ℕ) (m : ℤ) : GFx :=
  squareN (p0 + k + 2) k
    (expIwide (p0 + k)
      (highBandEtaSpectralPhaseNumerator p0 r pArg j m))

/-- Exact rational coordinate of a mass-grid point, expressed using the
integer that is already fed to the normalized eta evaluator. -/
theorem bumpMassGridPoint_eq_numerator_div
    (r pArg j : ℕ) :
    bumpMassGridPoint r pArg j =
      (bumpMassGridNumerator r pArg j : ℝ) / 2 ^ pArg := by
  simp [bumpMassGridPoint]

/-- The dyadic mass-grid points are all in the closed interval [-1,1]. -/
theorem bumpMassGridPoint_mem_unit_interval
    (r pArg j : ℕ) (hrArg : r ≤ pArg)
    (hj : j < 2 ^ (r + 1)) :
    -1 ≤ bumpMassGridPoint r pArg j ∧
      bumpMassGridPoint r pArg j ≤ 1 := by
  rw [bumpMassGridPoint_eq_uniform r pArg j hrArg]
  have hjR : (j : ℝ) < (2 : ℝ) ^ (r + 1) := by
    exact_mod_cast hj
  have hpow : (2 : ℝ) ^ (r + 1) = 2 * (2 : ℝ) ^ r := by
    rw [pow_succ]
    ring
  have hden : 0 < (2 : ℝ) ^ r := by positivity
  constructor
  · have hnonneg : 0 ≤ (j : ℝ) / (2 : ℝ) ^ r := by positivity
    linarith
  · rw [hpow] at hjR
    have hfrac : (j : ℝ) / (2 : ℝ) ^ r < 2 :=
      (div_lt_iff₀ hden).2 hjR
    linarith

/-- One rounded division and the Machin pi certificate give a small-angle
approximation for every DFT character. The error is uniform in the dyadic
node; only |m| appears. -/
theorem highBandEtaSpectralPhaseNumerator_angle_error
    (p0 r pArg j : ℕ) (m : ℤ)
    (hrArg : r ≤ pArg) (hj : j < 2 ^ (r + 1)) :
    |((highBandEtaSpectralPhaseNumerator p0 r pArg j m : ℤ) : ℝ) /
          2 ^ p0 -
        (-Real.pi * (m : ℝ) * bumpMassGridPoint r pArg j)| ≤
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) := by
  let T : ℝ := highBandEtaSpectralPhaseNumerator p0 r pArg j m
  let x : ℝ := bumpMassGridPoint r pArg j
  let A : ℝ := (bumpMassGridNumerator r pArg j : ℝ)
  let D : ℝ := (2 : ℝ) ^ pArg
  have hDpos : 0 < D := by positivity
  have hdenInt : (0 : ℤ) < (2 : ℤ) ^ pArg := by positivity
  have hround :=
    rdivG_error
      (-(piFx p0) * m * bumpMassGridNumerator r pArg j)
      ((2 : ℤ) ^ pArg) hdenInt
  have hroundCast :
      |T - (-(piFx p0 : ℝ) * (m : ℝ) * A / D)| ≤ 1 / 2 := by
    simpa [T, A, D, highBandEtaSpectralPhaseNumerator,
      div_eq_mul_inv, mul_assoc, mul_left_comm, mul_comm] using hround
  have hx : x = A / D := by
    dsimp [x, A, D]
    exact bumpMassGridPoint_eq_numerator_div r pArg j
  have hscale :
      (-(piFx p0 : ℝ) * (m : ℝ) * A / D) / 2 ^ p0 =
        -((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * (A / D) := by
    field_simp
    try ring
  have hroundScaled :
      |T / 2 ^ p0 -
        (-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x)| ≤
        1 / (2 * 2 ^ p0) := by
    rw [hx, ← hscale]
    rw [← sub_div, abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ p0)]
    calc
      |T - (-(piFx p0 : ℝ) * (m : ℝ) * A / D)| / 2 ^ p0
        ≤ (1 / 2) / 2 ^ p0 :=
          div_le_div_of_nonneg_right hroundCast (by positivity)
      _ = 1 / (2 * 2 ^ p0) := by ring
  have hxmem := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
  have hxabs : |x| ≤ 1 := by
    rw [abs_le]
    constructor <;> linarith
  have hpi := piFx_error p0
  have hpiScaled :
      |(-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
        (-Real.pi * (m : ℝ) * x)| ≤
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 := by
    have hfactor :
        |(-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
            (-Real.pi * (m : ℝ) * x)| =
          (|(m : ℝ)| * |x|) *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| := by
      have heq :
          (-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
              (-Real.pi * (m : ℝ) * x) =
            ((m : ℝ) * x) *
              (Real.pi - (piFx p0 : ℝ) / 2 ^ p0) := by ring
      rw [heq, abs_mul, abs_mul, abs_sub_comm]
    rw [hfactor]
    calc
      (|(m : ℝ)| * |x|) *
          |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi|
        ≤ (|(m : ℝ)| * 1) *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| :=
          mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hxabs (abs_nonneg _))
            (abs_nonneg _)
      _ = |(m : ℝ)| *
            |(piFx p0 : ℝ) / 2 ^ p0 - Real.pi| := by ring
      _ ≤ |(m : ℝ)| *
            (20 * ((p0 : ℝ) + 1) / 2 ^ p0) :=
          mul_le_mul_of_nonneg_left hpi (abs_nonneg _)
      _ = 20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 := by ring
  calc
    |T / 2 ^ p0 - (-Real.pi * (m : ℝ) * x)|
      ≤ |T / 2 ^ p0 -
            (-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x)| +
          |(-((piFx p0 : ℝ) / 2 ^ p0) * (m : ℝ) * x) -
            (-Real.pi * (m : ℝ) * x)| :=
        abs_sub_le _ _ _
    _ ≤ 1 / (2 * 2 ^ p0) +
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 :=
      add_le_add hroundScaled hpiScaled
    _ = 20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) := by ring

/-- Certified fixed-point DFT phase. The exponential is initialized after
k dyadic range-reduction bits and then squared k times, so large mode
numbers do not require an out-of-range Taylor evaluation. -/
theorem highBandEtaSpectralFixedPointPhase_error
    (p0 k r pArg j : ℕ) (m : ℤ)
    (hrArg : r ≤ pArg) (hj : j < 2 ^ (r + 1))
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
      Complex.exp
        (Complex.I *
          ((-Real.pi * (m : ℝ) *
            bumpMassGridPoint r pArg j : ℝ) : ℂ))‖ ≤
      realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
  let q : ℕ := p0 + k + 2
  let T : ℤ := highBandEtaSpectralPhaseNumerator p0 r pArg j m
  let e0 : ℝ :=
    (18 * ((q : ℝ) + 4) + 4) / 2 ^ q
  let θ : ℝ :=
    -Real.pi * (m : ℝ) * bumpMassGridPoint r pArg j
  have hAngle :=
    highBandEtaSpectralPhaseNumerator_angle_error
      p0 r pArg j m hrArg hj
  have hTbound : |(T : ℝ)| ≤ 4 * 2 ^ (p0 + k) := by
    have htheta : |θ| ≤ 2 ^ (k + 1) := by
      dsimp [θ]
      rw [abs_mul, abs_mul, abs_neg, abs_of_pos Real.pi_pos]
      have hxmem := bumpMassGridPoint_mem_unit_interval r pArg j hrArg hj
      have hxabs : |bumpMassGridPoint r pArg j| ≤ 1 := by
        rw [abs_le]
        constructor <;> linarith
      have hpi4 : Real.pi ≤ 4 := Real.pi_lt_four.le
      have hpim : Real.pi * |(m : ℝ)| ≤ 4 * |(m : ℝ)| :=
        mul_le_mul_of_nonneg_right hpi4 (abs_nonneg _)
      calc
        Real.pi * |(m : ℝ)| *
            |bumpMassGridPoint r pArg j|
          ≤ 4 * |(m : ℝ)| * 1 :=
            mul_le_mul hpim hxabs (by positivity) (by positivity)
        _ ≤ 16 * |(m : ℝ)| := by
          have := abs_nonneg (m : ℝ)
          linarith
        _ ≤ 2 ^ (k + 1) := hRange
    have hAngleBound :
        20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0) ≤ 1 := hAngleSmall
    have hTscaled :
        |(T : ℝ) / 2 ^ p0| ≤
          (2 : ℝ) ^ (k + 1) + 1 := by
      have htriangle :
          |(T : ℝ) / 2 ^ p0| ≤
            |(T : ℝ) / 2 ^ p0 - θ| + |θ| := by
        have := abs_sub_abs_le_abs_sub ((T : ℝ) / 2 ^ p0) θ
        linarith
      have hA1 := le_trans hAngle hAngleBound
      linarith [htriangle, hA1, htheta]
    have hpow : (2 : ℝ) ^ (k + 1) + 1 ≤
        4 * (2 : ℝ) ^ k := by
      have hk : 1 ≤ (2 : ℝ) ^ k :=
        one_le_pow₀ (by norm_num)
      rw [pow_succ]
      linarith
    have hfinal : |(T : ℝ) / 2 ^ p0| ≤
        4 * (2 : ℝ) ^ k :=
      le_trans hTscaled (by linarith)
    have hscalePos : 0 < (2 : ℝ) ^ p0 := by positivity
    have hfinal' :
        |(T : ℝ)| ≤
          (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := by
      have := hfinal
      rw [abs_div, abs_of_pos hscalePos] at this
      exact (div_le_iff₀ hscalePos).mp this
    calc
      |(T : ℝ)| ≤
          (4 * (2 : ℝ) ^ k) * (2 : ℝ) ^ p0 := hfinal'
      _ = 4 * 2 ^ (p0 + k) := by
        rw [pow_add]
        ring
  have hbase :=
    expIwide_error (p0 + k) hp0 T hTbound
  have hbase' :
      ‖val q (expIwide (p0 + k) T) -
        Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ))‖ ≤ e0 := by
    simpa [q, e0] using hbase
  have he0 : 0 ≤ e0 := by
    dsimp [e0]
    positivity
  have htargetNorm :
      ‖Complex.exp
        (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ))‖ = 1 :=
    norm_exp_I_mul _
  have hsquare :=
    squareN_error q k (expIwide (p0 + k) T)
      (Complex.exp
        (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ)))
      e0 (by rw [htargetNorm]) he0 hbase'
  have htarget :
      Complex.exp
          (Complex.I * (((T : ℝ) / 2 ^ (p0 + k) : ℝ) : ℂ)) ^
          (2 ^ k) =
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ)) := by
    rw [← Complex.exp_natCast_mul]
    congr 1
    push_cast
    field_simp [pow_add]
    ring
  have hangleSmall' :
      |(T : ℝ) / 2 ^ p0 - θ| ≤ 1 :=
    hAngle.trans hAngleSmall
  have hexpAngle := complexExp_I_angle_sub_le
    ((T : ℝ) / 2 ^ p0) θ hangleSmall'
  have hsquare' :
      ‖val q (squareN q k (expIwide (p0 + k) T)) -
        Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ))‖ ≤
        realExpSquareError q e0 k := by
    rw [htarget] at hsquare
    exact hsquare
  have hdef : highBandEtaSpectralFixedPointPhase
      p0 k r pArg j m =
        squareN q k (expIwide (p0 + k) T) := by
    simp [highBandEtaSpectralFixedPointPhase, q, T]
  rw [hdef]
  calc
    ‖val q (squareN q k (expIwide (p0 + k) T)) -
        Complex.exp (Complex.I * (θ : ℂ))‖
      ≤ ‖val q (squareN q k (expIwide (p0 + k) T)) -
            Complex.exp (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ))‖ +
          ‖Complex.exp
            (Complex.I * (((T : ℝ) / 2 ^ p0 : ℝ) : ℂ)) -
              Complex.exp (Complex.I * (θ : ℂ))‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ realExpSquareError q e0 k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
          apply add_le_add hsquare'
          have h2 :
              2 * |(T : ℝ) / 2 ^ p0 - θ| ≤
                2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                  1 / (2 * 2 ^ p0)) := by
            linarith
          exact le_trans hexpAngle h2

/-- Finite sum of the fixed-point eta samples multiplied by their
fixed-point DFT characters. Addition of the real and imaginary components
is exact; only the individual Gaussian products are rounded. -/
noncomputable def highBandEtaSpectralFixedPointDFTSum
    (r pArg p0 k : ℕ) (m : ℤ) : GFx :=
  let q := p0 + k + 2
  let M := 2 ^ (r + 1)
  ⟨(Finset.range M).sum fun j =>
      (GFx.mulR q
        (highBandKernelFixedPointEtaGridSample r pArg q j)
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)).re,
   (Finset.range M).sum fun j =>
      (GFx.mulR q
        (highBandKernelFixedPointEtaGridSample r pArg q j)
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)).im⟩

/-- Product-error ledger for one fixed-point DFT summand. It combines
the already-certified eta sample and circle-character approximations with
one rounded Gaussian multiplication. The constant H is any uniform bound
for the exact eta sample magnitude. -/
theorem highBandEtaSpectralFixedPointProduct_error
    (q : ℕ) (sample phase : GFx) (η χ : ℂ)
    (εη εχ H : ℝ)
    (hεη : 0 ≤ εη) (hεχ : 0 ≤ εχ) (hH : 0 ≤ H)
    (hη : ‖η‖ ≤ H) (hχ : ‖χ‖ = 1)
    (hsample : ‖val q sample - η‖ ≤ εη)
    (hphase : ‖val q phase - χ‖ ≤ εχ) :
    ‖val q (GFx.mulR q sample phase) - η * χ‖ ≤
      1 / 2 ^ q + εη * (1 + εχ) + H * εχ := by
  let a : ℂ := val q sample
  let b : ℂ := val q phase
  have hb : ‖b‖ ≤ 1 + εχ := by
    calc
      ‖b‖ = ‖χ + (b - χ)‖ := by congr 1; ring
      _ ≤ ‖χ‖ + ‖b - χ‖ := norm_add_le _ _
      _ ≤ 1 + εχ := by dsimp [b]; rw [hχ]; linarith
  have hprod : ‖a * b - η * χ‖ ≤
      εη * (1 + εχ) + H * εχ := by
    have hdecomp : a * b - η * χ =
        (a - η) * b + η * (b - χ) := by ring
    rw [hdecomp]
    calc
      ‖(a - η) * b + η * (b - χ)‖
        ≤ ‖(a - η) * b‖ + ‖η * (b - χ)‖ :=
          norm_add_le _ _
      _ = ‖a - η‖ * ‖b‖ + ‖η‖ * ‖b - χ‖ := by
          rw [norm_mul, norm_mul]
      _ ≤ εη * (1 + εχ) + H * εχ := by
          apply add_le_add
          · exact mul_le_mul hsample hb (norm_nonneg _) (by linarith)
          · exact mul_le_mul hη hphase (norm_nonneg _) hH
  calc
    ‖val q (GFx.mulR q sample phase) - η * χ‖
      ≤ ‖val q (GFx.mulR q sample phase) -
            val q sample * val q phase‖ +
          ‖val q sample * val q phase - η * χ‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q + (εη * (1 + εχ) + H * εχ) :=
      add_le_add (GFx.mulR_error q sample phase) hprod
    _ = 1 / 2 ^ q + εη * (1 + εχ) + H * εχ := by ring

/-- The value of the fixed-point spectral DFT sum is exactly the sum of
the represented complex summands. -/
theorem val_highBandEtaSpectralFixedPointDFTSum
    (r pArg p0 k : ℕ) (m : ℤ) :
    val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) =
      ∑ j ∈ Finset.range (2 ^ (r + 1)),
        val (p0 + k + 2)
          (GFx.mulR (p0 + k + 2)
            (highBandKernelFixedPointEtaGridSample
              r pArg (p0 + k + 2) j)
            (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)) := by
  apply Complex.ext
  · simp [val, highBandEtaSpectralFixedPointDFTSum, Finset.sum_div]
  · simp [val, highBandEtaSpectralFixedPointDFTSum, Finset.sum_div]

/-- End-to-end finite DFT numerator error. This theorem combines the eta
sample certificate, the direct fixed-point character certificate, and the
rounded Gaussian product error, then charges exactly one summand error per
dyadic sample. The exact DFT normalization by M is intentionally left for
the next lemma. -/
theorem highBandEtaSpectralFixedPointDFTSum_error
    (r pArg p0 k : ℕ) (m : ℤ)
    (εη εχ H : ℝ)
    (hεη : 0 ≤ εη) (hεχ : 0 ≤ εχ) (hH : 0 ≤ H)
    (hsample : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖val (p0 + k + 2)
          (highBandKernelFixedPointEtaGridSample
            r pArg (p0 + k + 2) j) -
        (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤ εη)
    (hphase : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
        AddCircle.fourier (-m)
          (bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod)‖ ≤ εχ)
    (hetaBound : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖(eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤ H) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) -
      ∑ j ∈ Finset.range (2 ^ (r + 1)),
        (eta (bumpMassGridPoint r pArg j) : ℂ) *
          AddCircle.fourier (-m)
            (bumpMassGridPoint r pArg j :
              AddCircle highBandEtaPeriod)‖ ≤
      ((2 ^ (r + 1) : ℕ) : ℝ) *
        (1 / 2 ^ (p0 + k + 2) +
          εη * (1 + εχ) + H * εχ) := by
  let q : ℕ := p0 + k + 2
  let M : ℕ := 2 ^ (r + 1)
  let target : ℕ → ℂ := fun j =>
    (eta (bumpMassGridPoint r pArg j) : ℂ) *
      AddCircle.fourier (-m)
        (bumpMassGridPoint r pArg j :
          AddCircle highBandEtaPeriod)
  let summand : ℕ → GFx := fun j =>
    GFx.mulR q
      (highBandKernelFixedPointEtaGridSample r pArg q j)
      (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)
  have hterm : ∀ j ∈ Finset.range M,
      ‖val q (summand j) - target j‖ ≤
        1 / 2 ^ q + εη * (1 + εχ) + H * εχ := by
    intro j hj
    exact highBandEtaSpectralFixedPointProduct_error
      q
      (highBandKernelFixedPointEtaGridSample r pArg q j)
      (highBandEtaSpectralFixedPointPhase p0 k r pArg j m)
      (eta (bumpMassGridPoint r pArg j) : ℂ)
      (AddCircle.fourier (-m)
        (bumpMassGridPoint r pArg j :
          AddCircle highBandEtaPeriod))
      εη εχ H hεη hεχ hH
      (hetaBound j hj)
      (by
        first
          | exact Circle.norm_coe _
          | (rw [AddCircle.fourier_apply]; exact Circle.norm_coe _))
      (by simpa [q] using hsample j hj)
      (by simpa [q] using hphase j hj)
  have hdiff :
      val q (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) -
          ∑ j ∈ Finset.range M, target j =
        ∑ j ∈ Finset.range M, (val q (summand j) - target j) := by
    rw [show val q
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) =
          ∑ j ∈ Finset.range M, val q (summand j) by
            simpa [q, M, summand] using
              val_highBandEtaSpectralFixedPointDFTSum r pArg p0 k m]
    rw [← Finset.sum_sub_distrib]
  have hnorm :
      ‖∑ j ∈ Finset.range M, (val q (summand j) - target j)‖ ≤
        ∑ j ∈ Finset.range M, ‖val q (summand j) - target j‖ :=
    norm_sum_le _ _
  calc
    ‖val q (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m) -
        ∑ j ∈ Finset.range M, target j‖
      = ‖∑ j ∈ Finset.range M, (val q (summand j) - target j)‖ := by
          rw [hdiff]
    _ ≤ ∑ j ∈ Finset.range M, ‖val q (summand j) - target j‖ := hnorm
    _ ≤ ∑ _j ∈ Finset.range M,
          (1 / 2 ^ q + εη * (1 + εχ) + H * εχ) := by
          apply Finset.sum_le_sum
          intro j hj
          exact hterm j hj
    _ = (M : ℝ) *
          (1 / 2 ^ q + εη * (1 + εχ) + H * εχ) := by
          first
            | (simp [M]; done)
            | (simp [M]; ring)
    _ = ((2 ^ (r + 1) : ℕ) : ℝ) *
          (1 / 2 ^ (p0 + k + 2) +
            εη * (1 + εχ) + H * εχ) := by simp [M, q]

/-- The circle character is the exact oscillatory phase at its real
representative. -/
theorem highBandEtaSpectralCircleCharacter_eq
    (m : ℤ) (x : ℝ) :
    AddCircle.fourier (-m) (x : AddCircle highBandEtaPeriod) =
      Complex.exp
        (Complex.I * ((-Real.pi * (m : ℝ) * x : ℝ) : ℂ)) := by
  rw [AddCircle.fourier_coe_apply]
  simp only [highBandEtaPeriod]
  congr 1
  push_cast
  ring

/-- The fixed-point phase is directly certified against the
`AddCircle.fourier` character used in the exact DFT alias identity. -/
theorem highBandEtaSpectralFixedPointPhase_circle_error
    (p0 k r pArg j : ℕ) (m : ℤ)
    (hrArg : r ≤ pArg) (hj : j < 2 ^ (r + 1))
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
      AddCircle.fourier (-m)
        (bumpMassGridPoint r pArg j :
          AddCircle highBandEtaPeriod)‖ ≤
      realExpSquareError (p0 + k + 2)
        ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
          2 ^ (p0 + k + 2)) k +
        2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
          1 / (2 * 2 ^ p0)) := by
  rw [highBandEtaSpectralCircleCharacter_eq]
  exact highBandEtaSpectralFixedPointPhase_error
    p0 k r pArg j m hrArg hj hRange hAngleSmall hp0


/-- Fixed-point encoding of the reciprocal of the spectral grid size
M = 2^(r+1). It rounds 2^q/M to an integer before interpreting the result
at scale 2^-q. -/
def highBandEtaSpectralInverseGridScale (q r : ℕ) : GFx :=
  ⟨rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)), 0⟩

/-- The reciprocal grid-scale approximation has one half-ulp error. -/
theorem highBandEtaSpectralInverseGridScale_error
    (q r : ℕ) :
    ‖val q (highBandEtaSpectralInverseGridScale q r) -
      ((((2 ^ (r + 1) : ℕ) : ℝ)⁻¹ : ℝ) : ℂ)‖ ≤
      1 / (2 * (2 : ℝ) ^ q) := by
  let M : ℝ := (2 ^ (r + 1) : ℕ)
  have hM : 0 < M := by dsimp [M]; positivity
  have hq : 0 < (2 : ℝ) ^ q := by positivity
  have hMZ : 0 < ((2 : ℤ) ^ (r + 1) : ℤ) := by positivity
  have hround :=
    rdivG_error ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) hMZ
  have hpow : (((2 : ℤ) ^ q : ℤ) : ℝ) = (2 : ℝ) ^ q := by
    push_cast
    rfl
  have hden : (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ) = M := by
    simp [M]
  have hquot :
      |((rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ) /
          (2 : ℝ) ^ q - M⁻¹| ≤ 1 / (2 * (2 : ℝ) ^ q) := by
    have hscaled :
        |((rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ) /
            (2 : ℝ) ^ q -
          ((((2 : ℤ) ^ q : ℤ) : ℝ) /
            (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ)) /
            (2 : ℝ) ^ q| ≤
          1 / (2 * (2 : ℝ) ^ q) := by
      rw [← sub_div, abs_div, abs_of_pos hq]
      calc
        |((rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ) -
            (((2 : ℤ) ^ q : ℤ) : ℝ) /
              (((2 : ℤ) ^ (r + 1) : ℤ) : ℝ)| /
              (2 : ℝ) ^ q
          ≤ (1 / 2) / (2 : ℝ) ^ q :=
            div_le_div_of_nonneg_right hround (by positivity)
        _ = 1 / (2 * (2 : ℝ) ^ q) := by ring
    rw [hpow, hden] at hscaled
    have htarget :
        ((2 : ℝ) ^ q / M) / (2 : ℝ) ^ q = M⁻¹ := by
      field_simp
    rw [htarget] at hscaled
    exact hscaled
  have hval :
      val q (highBandEtaSpectralInverseGridScale q r) =
        ((((rdivG ((2 : ℤ) ^ q) ((2 : ℤ) ^ (r + 1)) : ℤ) : ℝ) /
          (2 : ℝ) ^ q : ℝ) : ℂ) := by
    apply Complex.ext
    · first
        | (simp only [val, highBandEtaSpectralInverseGridScale, Complex.ofReal_re]; done)
        | simp [val, highBandEtaSpectralInverseGridScale, Complex.ofReal_re]
    · first
        | (simp only [val, highBandEtaSpectralInverseGridScale, Complex.ofReal_im,
            Int.cast_zero, zero_div]; done)
        | simp [val, highBandEtaSpectralInverseGridScale, Complex.ofReal_im]
  rw [hval, ← Complex.ofReal_sub, Complex.norm_real, Real.norm_eq_abs]
  simpa [M] using hquot

/-- The normalized fixed-point DFT coefficient: one rounded multiplication
of the unnormalized spectral numerator by the fixed-point reciprocal of M. -/
noncomputable def highBandEtaSpectralFixedPointDFTCoefficient
    (r pArg p0 k : ℕ) (m : ℤ) : GFx :=
  GFx.mulR (p0 + k + 2)
    (highBandEtaSpectralInverseGridScale (p0 + k + 2) r)
    (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)

/-- The four-bound for eta is already available from the bump-mass lower
bound: eta = bump / bumpMass, bump ≤ 1 and bumpMass⁻¹ ≤ 4. -/
theorem highBandEtaSpectral_eta_norm_le_four (x : ℝ) :
    ‖(eta x : ℂ)‖ ≤ 4 := by
  have hx := highBandEta_le_four x
  rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hx.1]
  exact hx.2

/-- The exact finite DFT numerator has magnitude at most 4M. -/
theorem highBandEtaSpectralExactDFTSum_norm_le
    (r pArg : ℕ) (m : ℤ) :
    ‖∑ j ∈ Finset.range (2 ^ (r + 1)),
        (eta (bumpMassGridPoint r pArg j) : ℂ) *
          AddCircle.fourier (-m)
            (bumpMassGridPoint r pArg j :
              AddCircle highBandEtaPeriod)‖ ≤
      (2 ^ (r + 1) : ℕ) * 4 := by
  have hnorm :
      ∀ j ∈ Finset.range (2 ^ (r + 1)),
        ‖(eta (bumpMassGridPoint r pArg j) : ℂ) *
            AddCircle.fourier (-m)
              (bumpMassGridPoint r pArg j :
                AddCircle highBandEtaPeriod)‖ ≤ 4 := by
    intro j hj
    rw [norm_mul]
    have heta := highBandEtaSpectral_eta_norm_le_four
      (bumpMassGridPoint r pArg j)
    have hchar :
        ‖AddCircle.fourier (-m)
            (bumpMassGridPoint r pArg j :
              AddCircle highBandEtaPeriod)‖ = 1 := by
      first
        | exact Circle.norm_coe _
        | (rw [AddCircle.fourier_apply]; exact Circle.norm_coe _)
    rw [hchar, mul_one]
    exact heta
  calc
    ‖∑ j ∈ Finset.range (2 ^ (r + 1)),
        (eta (bumpMassGridPoint r pArg j) : ℂ) *
          AddCircle.fourier (-m)
            (bumpMassGridPoint r pArg j :
              AddCircle highBandEtaPeriod)‖
      ≤ ∑ j ∈ Finset.range (2 ^ (r + 1)),
          ‖(eta (bumpMassGridPoint r pArg j) : ℂ) *
            AddCircle.fourier (-m)
              (bumpMassGridPoint r pArg j :
                AddCircle highBandEtaPeriod)‖ :=
        norm_sum_le _ _
    _ ≤ ∑ _j ∈ Finset.range (2 ^ (r + 1)), (4 : ℝ) := by
          apply Finset.sum_le_sum
          intro j hj
          exact hnorm j hj
    _ = (2 ^ (r + 1) : ℕ) * 4 := by simp

/-- Fully normalized finite-DFT error. The first term is the final rounded
product, the second is the grid-reciprocal ulp propagated across the exact
DFT numerator (bounded by 4M), and the last is the normalized unnormalized-
sum error. The size hypothesis M ≤ 2^q keeps the reciprocal approximation
within 2/M. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_error
    (r pArg p0 k : ℕ) (m : ℤ)
    (εη εχ : ℝ)
    (hεη : 0 ≤ εη) (hεχ : 0 ≤ εχ)
    (hrArg : r ≤ pArg)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hsample : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖val (p0 + k + 2)
          (highBandKernelFixedPointEtaGridSample
            r pArg (p0 + k + 2) j) -
        (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤ εη)
    (hphase : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
        AddCircle.fourier (-m)
          (bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod)‖ ≤ εχ) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) -
      highBandEtaSpectralGridCoefficient (2 ^ (r + 1)) m‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        2 * (1 / 2 ^ (p0 + k + 2) +
          εη * (1 + εχ) + 4 * εχ) +
        4 * (2 ^ (r + 1) : ℝ) /
          (2 * 2 ^ (p0 + k + 2)) := by
  let q : ℕ := p0 + k + 2
  let M : ℕ := 2 ^ (r + 1)
  let SR : ℝ := (M : ℝ)
  let c : ℂ := ((SR⁻¹ : ℝ) : ℂ)
  let S : ℂ := ∑ j ∈ Finset.range M,
    (eta (bumpMassGridPoint r pArg j) : ℂ) *
      AddCircle.fourier (-m)
        (bumpMassGridPoint r pArg j :
          AddCircle highBandEtaPeriod)
  let A : ℂ := val q (highBandEtaSpectralInverseGridScale q r)
  let T : ℂ := val q (highBandEtaSpectralFixedPointDFTSum
    r pArg p0 k m)
  have hδ : 0 ≤ 1 / 2 ^ q + εη * (1 + εχ) + 4 * εχ := by
    positivity
  have hsumError :
      ‖T - S‖ ≤ (M : ℝ) *
        (1 / 2 ^ q + εη * (1 + εχ) + 4 * εχ) := by
    have h := highBandEtaSpectralFixedPointDFTSum_error
      r pArg p0 k m εη εχ 4 hεη hεχ (by norm_num)
      hsample hphase
      (fun j hj => by
        rw [Complex.norm_real, Real.norm_eq_abs]
        have he := highBandEtaSpectral_eta_norm_le_four
          (bumpMassGridPoint r pArg j)
        simpa [abs_of_nonneg (highBandEta_le_four
          (bumpMassGridPoint r pArg j)).1] using he)
    simpa [A, T, S, q, M] using h
  have hSBound : ‖S‖ ≤ (M : ℝ) * 4 := by
    dsimp [S]
    simpa [M] using highBandEtaSpectralExactDFTSum_norm_le r pArg m
  have hInvError : ‖A - c‖ ≤ 1 / (2 * (2 : ℝ) ^ q) := by
    dsimp [A, c, SR]
    simpa [q, M] using highBandEtaSpectralInverseGridScale_error q r
  have hsizeR : (M : ℝ) ≤ 2 ^ q := by
    exact_mod_cast hsize
  have hMpos : 0 < (M : ℝ) := by positivity
  have hInvNorm : ‖A‖ ≤ 2 / (M : ℝ) := by
    calc
      ‖A‖ = ‖c + (A - c)‖ := by congr 1; ring
      _ ≤ ‖c‖ + ‖A - c‖ := norm_add_le _ _
      _ ≤ (M : ℝ)⁻¹ + 1 / (2 * (2 : ℝ) ^ q) := by
        have hc : ‖c‖ = (M : ℝ)⁻¹ := by
          show ‖((SR⁻¹ : ℝ) : ℂ)‖ = (M : ℝ)⁻¹
          rw [Complex.norm_real, Real.norm_eq_abs]
          exact abs_of_pos (inv_pos.mpr hMpos)
        rw [hc]
        linarith [hInvError]
      _ ≤ 2 / (M : ℝ) := by
        have hrecip :
            1 / (2 * (2 : ℝ) ^ q) ≤ 1 / (2 * (M : ℝ)) := by
          apply one_div_le_one_div_of_le
          · positivity
          · linarith
        have h3 : 1 / (2 * (M : ℝ)) ≤ 1 / (M : ℝ) :=
          one_div_le_one_div_of_le hMpos (by linarith)
        have e : (M : ℝ)⁻¹ = 1 / (M : ℝ) := by rw [one_div]
        have e2 : 2 / (M : ℝ) = 1 / (M : ℝ) + 1 / (M : ℝ) := by ring
        rw [e, e2]
        linarith [hrecip, h3]
  have hproduct :
      ‖A * T - c * S‖ ≤
        2 * (1 / 2 ^ q + εη * (1 + εχ) + 4 * εχ) +
          4 * (M : ℝ) / (2 * (2 : ℝ) ^ q) := by
    have hdecomp : A * T - c * S =
        A * (T - S) + (A - c) * S := by ring
    rw [hdecomp]
    calc
      ‖A * (T - S) + (A - c) * S‖
        ≤ ‖A * (T - S)‖ + ‖(A - c) * S‖ := norm_add_le _ _
      _ = ‖A‖ * ‖T - S‖ + ‖A - c‖ * ‖S‖ := by
            rw [norm_mul, norm_mul]
      _ ≤ (2 / (M : ℝ)) *
            ((M : ℝ) *
              (1 / 2 ^ q + εη * (1 + εχ) + 4 * εχ)) +
            (1 / (2 * (2 : ℝ) ^ q)) * ((M : ℝ) * 4) := by
              apply add_le_add
              · exact mul_le_mul hInvNorm hsumError
                  (norm_nonneg _) (by positivity)
              · exact mul_le_mul hInvError hSBound
                  (norm_nonneg _) (by positivity)
      _ = 2 * (1 / 2 ^ q + εη * (1 + εχ) + 4 * εχ) +
            4 * (M : ℝ) / (2 * (2 : ℝ) ^ q) := by
              first
                | (field_simp; done)
                | (field_simp; ring)
  have hrounded :
      ‖val q (GFx.mulR q
          (highBandEtaSpectralInverseGridScale q r)
          (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)) -
        A * T‖ ≤ 1 / 2 ^ q := by
    simpa [A, T] using
      (GFx.mulR_error q
        (highBandEtaSpectralInverseGridScale q r)
        (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m))
  have htarget :
      c * S = highBandEtaSpectralGridCoefficient M m := by
    rw [highBandEtaSpectralGridCoefficient_eq_dyadic_eta_sum
      r pArg hrArg m]
    simp [c, S, M, SR, Complex.ofReal_inv]
  change ‖val q
      (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m) -
        highBandEtaSpectralGridCoefficient M m‖ ≤ _
  rw [highBandEtaSpectralFixedPointDFTCoefficient, ← htarget]
  calc
    ‖val q (GFx.mulR q
          (highBandEtaSpectralInverseGridScale q r)
          (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)) -
        c * S‖
      ≤ ‖val q (GFx.mulR q
            (highBandEtaSpectralInverseGridScale q r)
            (highBandEtaSpectralFixedPointDFTSum r pArg p0 k m)) -
          A * T‖ + ‖A * T - c * S‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ 1 / 2 ^ q +
          (2 * (1 / 2 ^ q + εη * (1 + εχ) + 4 * εχ) +
            4 * (M : ℝ) / (2 * (2 : ℝ) ^ q)) :=
      add_le_add hrounded hproduct
    _ = 1 / 2 ^ (p0 + k + 2) +
          2 * (1 / 2 ^ (p0 + k + 2) +
            εη * (1 + εχ) + 4 * εχ) +
          4 * (2 ^ (r + 1) : ℝ) /
            (2 * (2 : ℝ) ^ (p0 + k + 2)) := by
          simp [q, M]
          ring

/-- Specialization of the normalized DFT error with the genuine global
eta bound H=4, rather than an independent sample-magnitude assumption. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_error_of_eta_samples
    (r pArg p0 k : ℕ) (m : ℤ)
    (εη εχ : ℝ)
    (hεη : 0 ≤ εη) (hεχ : 0 ≤ εχ)
    (hrArg : r ≤ pArg)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hsample : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖val (p0 + k + 2)
          (highBandKernelFixedPointEtaGridSample
            r pArg (p0 + k + 2) j) -
        (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤ εη)
    (hphase : ∀ j ∈ Finset.range (2 ^ (r + 1)),
      ‖val (p0 + k + 2)
          (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
        AddCircle.fourier (-m)
          (bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod)‖ ≤ εχ) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) -
      highBandEtaSpectralGridCoefficient (2 ^ (r + 1)) m‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        2 * (1 / 2 ^ (p0 + k + 2) +
          εη * (1 + εχ) + 4 * εχ) +
        4 * (2 ^ (r + 1) : ℝ) /
          (2 * (2 : ℝ) ^ (p0 + k + 2)) := by
  exact highBandEtaSpectralFixedPointDFTCoefficient_error
    r pArg p0 k m εη εχ hεη hεχ hrArg hsize hsample hphase



/-- Parameter-specialized normalized DFT certificate. Both numerical
tables are now the actual tables already present in the repository:
the eta samples use the Fourier-certified bump-mass reciprocal, and the
phase samples use the fixed-point pi/exponential evaluator. The only
remaining hypotheses are the explicit precision/range conditions of those
two component theorems. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_error_of_fourier_samples
    (r pArg p0 k : ℕ) (m : ℤ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ p0 + k + 2) (hqp : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) -
      highBandEtaSpectralGridCoefficient (2 ^ (r + 1)) m‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        2 * (1 / 2 ^ (p0 + k + 2) +
          highBandEtaDyadicFourierError pArg pArg
            (p0 + k + 2) r *
            (1 +
              realExpSquareError (p0 + k + 2)
                ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                  2 ^ (p0 + k + 2)) k +
              2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0))) +
          4 * (realExpSquareError (p0 + k + 2)
                ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                  2 ^ (p0 + k + 2)) k +
              2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0)))) +
        4 * (2 ^ (r + 1) : ℝ) /
          (2 * (2 : ℝ) ^ (p0 + k + 2)) := by
  let q : ℕ := p0 + k + 2
  let εη : ℝ := highBandEtaDyadicFourierError pArg pArg q r
  let εχ : ℝ :=
    realExpSquareError q
      ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) k +
      2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0))
  have hεη : 0 ≤ εη :=
    highBandEtaDyadicFourierError_nonneg pArg pArg q r
  have hεχ : 0 ≤ εχ := by
    have he0 : 0 ≤ (18 * ((q : ℝ) + 4) + 4) / 2 ^ q := by positivity
    have hexp := realExpSquareError_nonneg q ((18 * ((q : ℝ) + 4) + 4) / 2 ^ q) he0 k
    have hrest : 0 ≤ 2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0)) := by positivity
    exact add_nonneg hexp hrest
  have hsample :
      ∀ j ∈ Finset.range (2 ^ (r + 1)),
        ‖val q
            (highBandKernelFixedPointEtaGridSample r pArg q j) -
          (eta (bumpMassGridPoint r pArg j) : ℂ)‖ ≤ εη := by
    intro j hj
    exact highBandKernelFixedPointEtaGridSample_error_of_fourier_alias
      r pArg q j hr hrArg hrq hqp
      (by simpa [q] using hbudget)
      hA (by simpa [q] using hsmall)
      (Finset.mem_range.mp hj)
  have hphase :
      ∀ j ∈ Finset.range (2 ^ (r + 1)),
        ‖val q
            (highBandEtaSpectralFixedPointPhase p0 k r pArg j m) -
          AddCircle.fourier (-m)
            (bumpMassGridPoint r pArg j :
              AddCircle highBandEtaPeriod)‖ ≤ εχ := by
    intro j hj
    exact highBandEtaSpectralFixedPointPhase_circle_error
      p0 k r pArg j m hrArg (Finset.mem_range.mp hj)
      hRange hAngleSmall hp0
  have hresult :=
    highBandEtaSpectralFixedPointDFTCoefficient_error_of_eta_samples
      r pArg p0 k m εη εχ hεη hεχ hrArg hsize hsample hphase
  refine le_trans hresult (le_of_eq ?_)
  simp only [εη, εχ, q]
  ring


/-- The power-of-two spectral grid size is even, so its finite DFT
coefficient is exactly the integer-frequency alias sum. -/
theorem highBandEtaSpectralGridSize_even (r : ℕ) :
    Even (2 ^ (r + 1) : ℕ) := by
  refine ⟨2 ^ r, ?_⟩
  rw [pow_succ, Nat.mul_two]

/-- The parameter-specialized fixed-point coefficient approximates the
actual infinite alias sum, not merely the finite DFT notation. -/
theorem highBandEtaSpectralFixedPointDFTCoefficient_error_of_fourier_samples_alias
    (r pArg p0 k : ℕ) (m : ℤ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ p0 + k + 2) (hqp : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) -
      ∑' a : ℤ,
        highBandEtaPeriodicFourierCoeff
          (m + ((2 ^ (r + 1) : ℕ) : ℤ) * a)‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        2 * (1 / 2 ^ (p0 + k + 2) +
          highBandEtaDyadicFourierError pArg pArg
            (p0 + k + 2) r *
            (1 +
              realExpSquareError (p0 + k + 2)
                ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                  2 ^ (p0 + k + 2)) k +
              2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0))) +
          4 * (realExpSquareError (p0 + k + 2)
                ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                  2 ^ (p0 + k + 2)) k +
              2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0)))) +
        4 * (2 ^ (r + 1) : ℝ) /
          (2 * (2 : ℝ) ^ (p0 + k + 2)) := by
  have hdf :=
    highBandEtaSpectralFixedPointDFTCoefficient_error_of_fourier_samples
      r pArg p0 k m hr hrArg hrq hqp hbudget hA hsmall hsize
      hRange hAngleSmall hp0
  rw [highBandEtaSpectralGridCoefficient_eq_alias_tsum
    (2 ^ (r + 1)) (by positivity)
    (highBandEtaSpectralGridSize_even r) m] at hdf
  exact hdf


/-- Uniform exponential bound for all noncentral aliases of a low mode.
If |m|≤L and M>L, then the positive and negative aliases indexed by j
have absolute frequency at least (M-L)+Mj, hence at least R+j+1 for
R=M-L-1. The two one-sided alias sums are therefore dominated by the
same reciprocal-square majorant. -/
theorem highBandEtaSpectralGridCoefficient_noncentral_alias_bound :
    ∃ N₀ : ℕ, ∀ L M : ℕ, ∀ m : ℤ,
      N₀ ≤ M - (L + 1) →
      L + 1 ≤ M →
      Even M →
      |(m : ℝ)| ≤ (L : ℝ) →
      ‖highBandEtaSpectralGridCoefficient M m -
          highBandEtaPeriodicFourierCoeff m‖ ≤
        2 ^ 16 *
          Real.exp (-Real.sqrt ((M - (L + 1) : ℕ) : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  obtain ⟨N₀, hCoeffBound⟩ :=
    highBandEtaFourierCoeff_abs_lower_bound_uniform
  refine ⟨N₀, ?_⟩
  intro L M m hN₀ hLM hMeven hm
  let R : ℕ := M - (L + 1)
  let A : ℝ := 2 ^ 15 * Real.exp (-Real.sqrt (R : ℝ))
  let f : ℤ → ℂ := fun a =>
    highBandEtaPeriodicFourierCoeff (m + (M : ℤ) * a)
  let plus : ℕ → ℂ := fun j =>
    highBandEtaPeriodicFourierCoeff
      (m + (M : ℤ) * ((j + 1 : ℕ) : ℤ))
  let minus : ℕ → ℂ := fun j =>
    highBandEtaPeriodicFourierCoeff
      (m + (M : ℤ) * (-((j + 1 : ℕ) : ℤ)))
  have hRdecomp : R + (L + 1) = M := by
    dsimp [R]
    exact Nat.sub_add_cancel hLM
  have hMpos : 0 < M := by omega
  have hMne : (M : ℤ) ≠ 0 := by
    exact_mod_cast (Nat.ne_of_gt hMpos)
  have hmrange := abs_le.mp hm
  have hmlo : -(L : ℝ) ≤ (m : ℝ) := hmrange.1
  have hmhi : (m : ℝ) ≤ (L : ℝ) := hmrange.2
  have hMcast : (M : ℝ) = (R : ℝ) + (L : ℝ) + 1 := by
    have h : (R : ℝ) + ((L : ℝ) + 1) = (M : ℝ) := by exact_mod_cast hRdecomp
    linarith
  have hplusInj :
      Function.Injective (fun j : ℕ =>
        m + (M : ℤ) * ((j + 1 : ℕ) : ℤ)) := by
    intro a b hab
    have hmul :
        (M : ℤ) * ((a + 1 : ℕ) : ℤ) =
          (M : ℤ) * ((b + 1 : ℕ) : ℤ) :=
      add_left_cancel hab
    have hcancel := mul_left_cancel₀ hMne hmul
    have hcast : a + 1 = b + 1 := by exact_mod_cast hcancel
    omega
  have hminusInj :
      Function.Injective (fun j : ℕ =>
        m + (M : ℤ) * (-((j + 1 : ℕ) : ℤ))) := by
    intro a b hab
    have hmul :
        (M : ℤ) * (-((a + 1 : ℕ) : ℤ)) =
          (M : ℤ) * (-((b + 1 : ℕ) : ℤ)) :=
      add_left_cancel hab
    have hcancel := mul_left_cancel₀ hMne hmul
    have hneg := neg_inj.mp hcancel
    have hcast : a + 1 = b + 1 := by exact_mod_cast hneg
    omega
  have hplusSummable : Summable plus := by
    dsimp [plus]
    exact highBandEtaPeriodicFourierCoeff_summable.comp_injective hplusInj
  have hminusSummable : Summable minus := by
    dsimp [minus]
    exact highBandEtaPeriodicFourierCoeff_summable.comp_injective hminusInj
  have hposPoint : ∀ j : ℕ,
      ‖plus j‖ ≤ A * (((j + 1 : ℝ) ^ 2)⁻¹) := by
    intro j
    have hplusCast :
        ((m + (M : ℤ) * ((j + 1 : ℕ) : ℤ) : ℤ) : ℝ) =
          (m : ℝ) + (M : ℝ) * (j + 1 : ℝ) := by
      push_cast
      ring
    have hplusLower :
        (R + j + 1 : ℝ) ≤
          ((m + (M : ℤ) * ((j + 1 : ℕ) : ℤ) : ℤ) : ℝ) := by
      rw [hplusCast]
      have hj : 0 ≤ (j : ℝ) := by positivity
      have hprod :
          0 ≤ ((R : ℝ) + L) * (j : ℝ) := by positivity
      nlinarith
    have hplusNonneg :
        0 ≤
          ((m + (M : ℤ) * ((j + 1 : ℕ) : ℤ) : ℤ) : ℝ) :=
      le_trans (by positivity) hplusLower
    have hplusAbs :
        (R + j + 1 : ℝ) ≤
          |((m + (M : ℤ) * ((j + 1 : ℕ) : ℤ) : ℤ) : ℝ)| := by
      rw [abs_of_nonneg hplusNonneg]
      exact hplusLower
    have hbound := hCoeffBound R hN₀ j
      (m + (M : ℤ) * ((j + 1 : ℕ) : ℤ))
      (by push_cast at hplusAbs ⊢; exact hplusAbs)
    simpa [A, plus] using hbound
  have hminusPoint : ∀ j : ℕ,
      ‖minus j‖ ≤ A * (((j + 1 : ℝ) ^ 2)⁻¹) := by
    intro j
    have hminusCast :
        ((m + (M : ℤ) * (-((j + 1 : ℕ) : ℤ)) : ℤ) : ℝ) =
          (m : ℝ) - (M : ℝ) * (j + 1 : ℝ) := by
      push_cast
      ring
    have hminusUpper :
        ((m + (M : ℤ) * (-((j + 1 : ℕ) : ℤ)) : ℤ) : ℝ) ≤
          -(R + j + 1 : ℝ) := by
      rw [hminusCast]
      have hj : 0 ≤ (j : ℝ) := by positivity
      have hprod :
          0 ≤ ((R : ℝ) + L) * (j : ℝ) := by positivity
      nlinarith
    have hminusAbs :
        (R + j + 1 : ℝ) ≤
          |((m + (M : ℤ) * (-((j + 1 : ℕ) : ℤ)) : ℤ) : ℝ)| := by
      have hnn : (0 : ℝ) ≤ (R : ℝ) + (j : ℝ) + 1 := by positivity
      rw [abs_of_nonpos (le_trans hminusUpper (by linarith))]
      linarith
    have hbound := hCoeffBound R hN₀ j
      (m + (M : ℤ) * (-((j + 1 : ℕ) : ℤ)))
      (by push_cast at hminusAbs ⊢; exact hminusAbs)
    simpa [A, minus] using hbound
  have hbase0 :
      Summable (fun j : ℕ => ((j : ℝ) ^ 2)⁻¹) :=
    Real.summable_nat_pow_inv.mpr (by norm_num : 1 < 2)
  have hbase : Summable (fun j : ℕ => (((j + 1 : ℝ) ^ 2)⁻¹)) := by
    simpa [Nat.cast_add, Nat.cast_one] using
      (_root_.summable_nat_add_iff 1).2 hbase0
  have hmajor : Summable (fun j : ℕ => A * (((j + 1 : ℝ) ^ 2)⁻¹)) :=
    hbase.mul_left A
  have hplusNorm : Summable (fun j : ℕ => ‖plus j‖) :=
    hplusSummable.norm
  have hminusNorm : Summable (fun j : ℕ => ‖minus j‖) :=
    hminusSummable.norm
  have hplusTsum :
      (∑' j : ℕ, ‖plus j‖) ≤
        A * (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
    calc
      (∑' j : ℕ, ‖plus j‖)
          ≤ ∑' j : ℕ, A * (((j + 1 : ℝ) ^ 2)⁻¹) :=
            Summable.tsum_le_tsum hposPoint hplusNorm hmajor
      _ = A * (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
            rw [tsum_mul_left]
  have hminusTsum :
      (∑' j : ℕ, ‖minus j‖) ≤
        A * (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
    calc
      (∑' j : ℕ, ‖minus j‖)
          ≤ ∑' j : ℕ, A * (((j + 1 : ℝ) ^ 2)⁻¹) :=
            Summable.tsum_le_tsum hminusPoint hminusNorm hmajor
      _ = A * (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
            rw [tsum_mul_left]
  have hplusNormBound :
      ‖∑' j : ℕ, plus j‖ ≤
        A * (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) :=
    (norm_tsum_le_tsum_norm hplusNorm).trans hplusTsum
  have hminusNormBound :
      ‖∑' j : ℕ, minus j‖ ≤
        A * (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) :=
    (norm_tsum_le_tsum_norm hminusNorm).trans hminusTsum
  have hsplit :
      (∑' a : ℤ, f a) =
        (∑' j : ℕ, plus j) + f 0 + (∑' j : ℕ, minus j) := by
    have hpos : Summable (fun j : ℕ => f ((j : ℤ) + 1)) := by
      simpa [f, plus, Int.cast_add, Int.cast_one] using hplusSummable
    have hneg : Summable (fun j : ℕ => f (-((j : ℤ) + 1))) := by
      simpa [f, minus, Int.cast_add, Int.cast_one] using hminusSummable
    have hsplit' := tsum_of_add_one_of_neg_add_one hpos hneg
    simpa [f, plus, minus, Int.cast_add, Int.cast_one] using hsplit'
  have hzero : f 0 = highBandEtaPeriodicFourierCoeff m := by
    simp [f]
  have halias :
      highBandEtaSpectralGridCoefficient M m =
        highBandEtaPeriodicFourierCoeff m +
          (∑' j : ℕ, plus j) + (∑' j : ℕ, minus j) := by
    calc
      highBandEtaSpectralGridCoefficient M m =
          ∑' a : ℤ, f a := by
            rw [highBandEtaSpectralGridCoefficient_eq_alias_tsum
              M (by positivity) hMeven m]
            try simp [f]
      _ = (∑' j : ℕ, plus j) + f 0 + (∑' j : ℕ, minus j) := hsplit
      _ = _ := by rw [hzero]; ring
  have hdiff :
      highBandEtaSpectralGridCoefficient M m -
          highBandEtaPeriodicFourierCoeff m =
        (∑' j : ℕ, plus j) + (∑' j : ℕ, minus j) := by
    rw [halias]
    ring
  have hseriesNonneg :
      0 ≤ (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) :=
    tsum_nonneg (fun j => by positivity)
  calc
    ‖highBandEtaSpectralGridCoefficient M m -
        highBandEtaPeriodicFourierCoeff m‖
      = ‖(∑' j : ℕ, plus j) + (∑' j : ℕ, minus j)‖ := by rw [hdiff]
    _ ≤ ‖∑' j : ℕ, plus j‖ + ‖∑' j : ℕ, minus j‖ :=
      norm_add_le _ _
    _ ≤ 2 * A *
        (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
      nlinarith [hplusNormBound, hminusNormBound]
    _ = 2 ^ 16 * Real.exp (-Real.sqrt (R : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
      dsimp [A]
      ring


/-- A named witness for the minimum Fourier-tail cutoff needed by the
uniform noncentral-alias estimate. This is defined from the existence
theorem above, not introduced as an independent numerical assumption. -/
noncomputable def highBandEtaSpectralAliasCutoff : ℕ :=
  Classical.choose highBandEtaSpectralGridCoefficient_noncentral_alias_bound

/-- The noncentral-alias bound at the canonical chosen cutoff. -/
theorem highBandEtaSpectralGridCoefficient_noncentral_alias_bound_of_cutoff
    (L M : ℕ) (m : ℤ)
    (hcut : highBandEtaSpectralAliasCutoff ≤ M - (L + 1))
    (hLM : L + 1 ≤ M) (hMeven : Even M)
    (hm : |(m : ℝ)| ≤ (L : ℝ)) :
    ‖highBandEtaSpectralGridCoefficient M m -
        highBandEtaPeriodicFourierCoeff m‖ ≤
      2 ^ 16 * Real.exp (-Real.sqrt ((M - (L + 1) : ℕ) : ℝ)) *
        (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  have hspec :=
    Classical.choose_spec highBandEtaSpectralGridCoefficient_noncentral_alias_bound
  exact hspec L M m hcut hLM hMeven hm

/-- End-to-end fixed-point approximation to the continuous Fourier
coefficient c_m. The error is the explicit fixed-point DFT arithmetic
ledger plus the exponentially small noncentral-alias tail. -/
theorem highBandEtaSpectralFixedPointFourierCoeff_error_of_fourier_samples
    (r pArg p0 k L : ℕ) (m : ℤ)
    (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ p0 + k + 2) (hqp : 2 * pArg ≤ p0 + k + 2)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) *
          (2 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ (p0 + k + 2) / (2 : ℝ) ^ pArg)
    (hA : 8 ≤
      Real.sqrt (2 * ((2 ^ (r + 1) : ℕ) : ℝ)))
    (hsmall :
      bumpMassFourierGridError r pArg (p0 + k + 2) ≤ 1 / 8)
    (hsize : 2 ^ (r + 1) ≤ 2 ^ (p0 + k + 2))
    (hRange : 16 * |(m : ℝ)| ≤ 2 ^ (k + 1))
    (hAngleSmall :
      20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
        1 / (2 * 2 ^ p0) ≤ 1)
    (hp0 : 5 ≤ p0 + k)
    (hcut : highBandEtaSpectralAliasCutoff ≤
      2 ^ (r + 1) - (L + 1))
    (hgrid : L + 1 ≤ 2 ^ (r + 1))
    (hm : |(m : ℝ)| ≤ (L : ℝ)) :
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient
          r pArg p0 k m) -
      highBandEtaPeriodicFourierCoeff m‖ ≤
      1 / 2 ^ (p0 + k + 2) +
        2 * (1 / 2 ^ (p0 + k + 2) +
          highBandEtaDyadicFourierError pArg pArg
            (p0 + k + 2) r *
            (1 +
              realExpSquareError (p0 + k + 2)
                ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                  2 ^ (p0 + k + 2)) k +
              2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0))) +
          4 * (realExpSquareError (p0 + k + 2)
                ((18 * (((p0 + k + 2 : ℕ) : ℝ) + 4) + 4) /
                  2 ^ (p0 + k + 2)) k +
              2 * (20 * |(m : ℝ)| * ((p0 : ℝ) + 1) / 2 ^ p0 +
                1 / (2 * 2 ^ p0)))) +
        4 * (2 ^ (r + 1) : ℝ) /
          (2 * (2 : ℝ) ^ (p0 + k + 2)) +
        2 ^ 16 *
          Real.exp (-Real.sqrt ((2 ^ (r + 1) - (L + 1) : ℕ) : ℝ)) *
          (∑' j : ℕ, (((j + 1 : ℝ) ^ 2)⁻¹)) := by
  have hfixed :=
    highBandEtaSpectralFixedPointDFTCoefficient_error_of_fourier_samples
      r pArg p0 k m hr hrArg hrq hqp hbudget hA hsmall hsize
      hRange hAngleSmall hp0
  have halias :=
    highBandEtaSpectralGridCoefficient_noncentral_alias_bound_of_cutoff
      L (2 ^ (r + 1)) m hcut hgrid
      (highBandEtaSpectralGridSize_even r) hm
  calc
    ‖val (p0 + k + 2)
        (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m) -
        highBandEtaPeriodicFourierCoeff m‖
      ≤ ‖val (p0 + k + 2)
            (highBandEtaSpectralFixedPointDFTCoefficient r pArg p0 k m) -
            highBandEtaSpectralGridCoefficient (2 ^ (r + 1)) m‖ +
          ‖highBandEtaSpectralGridCoefficient (2 ^ (r + 1)) m -
            highBandEtaPeriodicFourierCoeff m‖ :=
        norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ _ := add_le_add hfixed halias

end ThreeTen
end DirichletDivisor
