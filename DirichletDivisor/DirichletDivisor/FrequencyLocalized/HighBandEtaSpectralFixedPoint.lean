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
      (by simpa using
        (AddCircle.fourier_norm
          (n := -m)
          (x := (bumpMassGridPoint r pArg j :
            AddCircle highBandEtaPeriod))))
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

end ThreeTen
end DirichletDivisor
