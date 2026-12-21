module

public import DirichletDivisor.FrequencyLocalized.FixedPointBump
public import DirichletDivisor.FrequencyLocalized.BandWeight
public import DirichletDivisor.FrequencyLocalized.FsDecayNeg

@[expose] public section

set_option linter.style.whitespace false

/-!
# Certified fixed-point approximation to the bump normalization mass

The bump mass is a fixed scalar, so its computation is a one-time dyadic
Riemann sum. Every non-endpoint summand is supplied by the certified dyadic
bump evaluator. This module separates the finite fixed-point arithmetic
error, the analytic Riemann error, and the final reciprocal error.
-/

namespace DirichletDivisor
namespace ThreeTen
namespace GFx

/-- Integer numerator of the j-th left endpoint in the uniform partition
of [-1,1] into 2^(r+1) intervals. The argument is rescaled to denominator
2^pArg so the grid resolution and bump-evaluation precision are independent. -/
def bumpMassGridNumerator (r pArg j : ℕ) : ℤ :=
  (-((2 : ℤ) ^ r) + (j : ℤ)) * (2 : ℤ) ^ (pArg - r)

/-- The j-th left endpoint, represented exactly with denominator 2^pArg. -/
noncomputable def bumpMassGridPoint (r pArg j : ℕ) : ℝ :=
  (bumpMassGridNumerator r pArg j : ℝ) / 2 ^ pArg

/-- Fixed-point value of the unnormalized bump at the j-th grid point.
The left endpoint -1 is exactly zero and is inserted without an exponential
evaluation. -/
def bumpMassGridSample (r pArg q j : ℕ) : GFx :=
  if j = 0 then gzero else
    bumpDyadicFixed pArg q (bumpMassGridNumerator r pArg j)

/-- Exact sum of the Gaussian fixed-point grid samples. -/
def bumpMassGridSum (r pArg q : ℕ) : GFx :=
  ⟨(Finset.range (2 ^ (r + 1))).sum fun j => (bumpMassGridSample r pArg q j).re,
   (Finset.range (2 ^ (r + 1))).sum fun j => (bumpMassGridSample r pArg q j).im⟩

/-- Fixed-point encoding of the grid width 2^-r. -/
def bumpMassGridWidth (r q : ℕ) : GFx :=
  ⟨(2 : ℤ) ^ (q - r), 0⟩

/-- Fixed-point left Riemann sum for the bump mass. -/
def bumpMassFixed (r pArg q : ℕ) : GFx :=
  mulR q (bumpMassGridWidth r q) (bumpMassGridSum r pArg q)

/-- The width encoding is exact at precision q. -/
theorem val_bumpMassGridWidth (r q : ℕ) (hrq : r ≤ q) :
    val q (bumpMassGridWidth r q) = ((1 / (2 : ℝ) ^ r : ℝ) : ℂ) := by
  apply Complex.ext
  · have hq : r + (q - r) = q := Nat.add_sub_of_le hrq
    have h2 : (2 : ℝ) ^ q = 2 ^ r * 2 ^ (q - r) := by rw [← pow_add, hq]
    simp only [val, bumpMassGridWidth, Complex.ofReal_re]
    push_cast
    rw [h2]
    field_simp
  · simp only [val, bumpMassGridWidth, Complex.ofReal_im, Int.cast_zero, zero_div]

/-- The value of the fixed-point grid sum is the sum of the represented
complex sample values. -/
theorem val_bumpMassGridSum (r pArg q : ℕ) :
    val q (bumpMassGridSum r pArg q) =
      ∑ j ∈ Finset.range (2 ^ (r + 1)),
        val q (bumpMassGridSample r pArg q j) := by
  apply Complex.ext
  · simp [val, bumpMassGridSum, Finset.sum_div]
  · simp [val, bumpMassGridSum, Finset.sum_div]

/-- Error of one grid sample. The endpoint j=0 is exact; all other samples
are covered by the dyadic bump evaluator at the independent argument
precision pArg. -/
theorem bumpMassGridSample_error
    (r pArg q j : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (hj : j < 2 ^ (r + 1)) :
    ‖val q (bumpMassGridSample r pArg q j) -
        (bump (bumpMassGridPoint r pArg j) : ℂ)‖ ≤
      1 / 2 ^ pArg +
        (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q) := by
  by_cases hj0 : j = 0
  · subst j
    have hscale : (2 : ℝ) ^ r * (2 : ℝ) ^ (pArg - r) =
        (2 : ℝ) ^ pArg := by
      rw [← pow_add, Nat.add_sub_of_le hrArg]
    have hpoint : bumpMassGridPoint r pArg 0 = -1 := by
      simp [bumpMassGridPoint, bumpMassGridNumerator]
      rw [show (2 : ℝ) ^ r * (2 : ℝ) ^ (pArg - r) =
        (2 : ℝ) ^ pArg by exact hscale]
      field_simp
      try ring
    have hbump : bump (-1 : ℝ) = 0 := by
      unfold bump
      rw [show 1 - (-1 : ℝ) ^ 2 = 0 by norm_num]
      exact expNegInvGlue.zero
    rw [bumpMassGridSample, if_pos rfl, val_gzero, hpoint, hbump]
    simp
    positivity
  · have hjpos : 0 < j := Nat.pos_of_ne_zero hj0
    let U : ℤ := bumpMassGridNumerator r pArg j
    let B : ℝ := (2 : ℝ) ^ (pArg - r)
    have hB : 0 < B := by positivity
    have hscale : (2 : ℝ) ^ r * B = (2 : ℝ) ^ pArg := by
      dsimp [B]
      rw [← pow_add, Nat.add_sub_of_le hrArg]
    have hUeq : (U : ℝ) =
        (-(2 : ℝ) ^ r + (j : ℝ)) * B := by
      dsimp [U, B, bumpMassGridNumerator]
      push_cast
      ring
    have hjR : (j : ℝ) < (2 : ℝ) ^ (r + 1) := by exact_mod_cast hj
    have hjRpos : 0 < (j : ℝ) := by exact_mod_cast hjpos
    have hcoeflo : -(2 : ℝ) ^ r < -(2 : ℝ) ^ r + (j : ℝ) := by
      linarith
    have hcoefhi : -(2 : ℝ) ^ r + (j : ℝ) < (2 : ℝ) ^ r := by
      rw [pow_succ] at hjR
      nlinarith
    have hUlo : -(2 : ℝ) ^ pArg < (U : ℝ) := by
      rw [hUeq]
      nlinarith [mul_lt_mul_of_pos_right hcoeflo hB, hscale]
    have hUhi : (U : ℝ) < (2 : ℝ) ^ pArg := by
      rw [hUeq]
      nlinarith [mul_lt_mul_of_pos_right hcoefhi hB, hscale]
    have hUabs : |(U : ℝ)| < (2 : ℝ) ^ pArg :=
      abs_lt.mpr ⟨hUlo, hUhi⟩
    have hUreal : (U : ℝ) ^ 2 < (2 : ℝ) ^ (2 * pArg) := by
      have hpowR : (0 : ℝ) < (2 : ℝ) ^ pArg := by positivity
      have hsq : (U : ℝ) ^ 2 < ((2 : ℝ) ^ pArg) ^ 2 := by
        have h := (sq_lt_sq₀ (abs_nonneg _) hpowR.le).2 hUabs
        rwa [sq_abs] at h
      have e : ((2 : ℝ) ^ pArg) ^ 2 = (2 : ℝ) ^ (2 * pArg) := by
        rw [← pow_mul, mul_comm]
      rw [e] at hsq
      exact hsq
    have hUint : U * U < (2 : ℤ) ^ (2 * pArg) := by
      have h : (U : ℝ) * (U : ℝ) < (2 : ℝ) ^ (2 * pArg) := by
        rw [← sq]; exact hUreal
      exact_mod_cast h
    have hpoint :
        bumpMassGridPoint r pArg j = (U : ℝ) / 2 ^ pArg := by
      simp [bumpMassGridPoint, U, bumpMassGridNumerator]
    have hsample := bumpDyadicFixed_error_to_bump
      pArg q U hqp hUint hbudget
    rw [bumpMassGridSample, if_neg hj0, hpoint]
    simpa [U] using hsample

/-- Fixed-point summation error before multiplying by the grid width. -/
theorem bumpMassGridSum_error
    (r pArg q : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg) :
    ‖val q (bumpMassGridSum r pArg q) -
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (bump (bumpMassGridPoint r pArg j) : ℂ)‖ ≤
      (2 : ℝ) ^ (r + 1) *
        (1 / 2 ^ pArg +
          (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
  rw [val_bumpMassGridSum]
  have hsum :
      (∑ j ∈ Finset.range (2 ^ (r + 1)),
          val q (bumpMassGridSample r pArg q j)) -
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (bump (bumpMassGridPoint r pArg j) : ℂ) =
        ∑ j ∈ Finset.range (2 ^ (r + 1)),
          (val q (bumpMassGridSample r pArg q j) -
            (bump (bumpMassGridPoint r pArg j) : ℂ)) := by
    rw [Finset.sum_sub_distrib]
  rw [hsum]
  calc
    ‖∑ j ∈ Finset.range (2 ^ (r + 1)),
        (val q (bumpMassGridSample r pArg q j) -
          (bump (bumpMassGridPoint r pArg j) : ℂ))‖
      ≤ ∑ j ∈ Finset.range (2 ^ (r + 1)),
          ‖val q (bumpMassGridSample r pArg q j) -
            (bump (bumpMassGridPoint r pArg j) : ℂ)‖ := norm_sum_le _ _
    _ ≤ ∑ _j ∈ Finset.range (2 ^ (r + 1)),
          (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
          apply Finset.sum_le_sum
          intro j hj
          exact bumpMassGridSample_error r pArg q j hr hrArg hqp hbudget
            (Finset.mem_range.mp hj)
    _ = (2 : ℝ) ^ (r + 1) *
          (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
          simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
          push_cast
          try ring

/-- Arithmetic error of the fixed-point mass sum relative to the exact
left Riemann sum. The analytic Riemann error is supplied separately. -/
theorem bumpMassFixed_error_of_riemann
    (r pArg q : ℕ) (hr : 1 ≤ r) (hrArg : r ≤ pArg)
    (hrq : r ≤ q) (hqp : 2 * pArg ≤ q)
    (hbudget :
      (4 : ℝ) ^ (2 * pArg) * (2 * ((q : ℝ) + 4) + 1) ≤
        (2 : ℝ) ^ q / (2 : ℝ) ^ pArg)
    (εR : ℝ) (hεR : 0 ≤ εR)
    (hRiemann :
      |(1 / (2 : ℝ) ^ r) *
          ∑ j ∈ Finset.range (2 ^ (r + 1)),
            bump (bumpMassGridPoint r pArg j) -
        bumpMass| ≤ εR) :
    ‖val q (bumpMassFixed r pArg q) - (bumpMass : ℂ)‖ ≤
      εR + 1 / 2 ^ q +
        2 * (1 / 2 ^ pArg +
          (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
  let w : ℝ := 1 / 2 ^ r
  let M : ℝ := (2 : ℝ) ^ (r + 1)
  let S : ℂ := ∑ j ∈ Finset.range (2 ^ (r + 1)),
    (bump (bumpMassGridPoint r pArg j) : ℂ)
  have hw0 : 0 ≤ w := by dsimp [w]; positivity
  have hM : M * w = 2 := by
    dsimp [M, w]
    rw [pow_succ]
    field_simp
    try ring
  have hwidth : val q (bumpMassGridWidth r q) = (w : ℂ) := by
    simpa [w] using val_bumpMassGridWidth r q hrq
  have hsum := bumpMassGridSum_error r pArg q hr hrArg hqp hbudget
  have hprod :
      ‖val q (bumpMassFixed r pArg q) - (w : ℂ) * S‖ ≤
        1 / 2 ^ q +
          2 * (1 / 2 ^ pArg +
            (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
    have hmul := mulR_error q (bumpMassGridWidth r q) (bumpMassGridSum r pArg q)
    calc
      ‖val q (bumpMassFixed r pArg q) - (w : ℂ) * S‖
        ≤ ‖val q (mulR q (bumpMassGridWidth r q) (bumpMassGridSum r pArg q)) -
              val q (bumpMassGridWidth r q) *
                val q (bumpMassGridSum r pArg q)‖ +
            ‖val q (bumpMassGridWidth r q) *
                val q (bumpMassGridSum r pArg q) - (w : ℂ) * S‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ q +
            ‖(w : ℂ) *
              (val q (bumpMassGridSum r pArg q) - S)‖ := by
          apply add_le_add hmul
          rw [hwidth, ← mul_sub]
      _ = 1 / 2 ^ q + w *
            ‖val q (bumpMassGridSum r pArg q) - S‖ := by
          rw [norm_mul, Complex.norm_real, Real.norm_eq_abs,
            abs_of_nonneg hw0]
      _ ≤ 1 / 2 ^ q + w *
            (M * (1 / 2 ^ pArg +
              (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q))) := by
          exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hsum hw0)
      _ = 1 / 2 ^ q +
            2 * (1 / 2 ^ pArg +
              (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
          rw [← hM]
          ring
  have hRiemannComplex :
      ‖(w : ℂ) * S - (bumpMass : ℂ)‖ ≤ εR := by
    have hc : (w : ℂ) * S - (bumpMass : ℂ) =
        (((1 / (2 : ℝ) ^ r) * ∑ j ∈ Finset.range (2 ^ (r + 1)),
          bump (bumpMassGridPoint r pArg j) - bumpMass : ℝ) : ℂ) := by
      dsimp only [w, S]
      push_cast
      ring
    rw [hc, Complex.norm_real, Real.norm_eq_abs]
    exact hRiemann
  calc
    ‖val q (bumpMassFixed r pArg q) - (bumpMass : ℂ)‖
      ≤ ‖val q (bumpMassFixed r pArg q) - (w : ℂ) * S‖ +
          ‖(w : ℂ) * S - (bumpMass : ℂ)‖ := norm_sub_le_norm_sub_add_norm_sub _ _ _
    _ ≤ εR + 1 / 2 ^ q +
        2 * (1 / 2 ^ pArg +
          (2 : ℝ) ^ (2 * pArg) / (2 * (2 : ℝ) ^ q)) := by
      have := add_le_add hprod hRiemannComplex
      linarith

/-- The width encoding is exact at precision q. -/
def bumpMassInvFixed (q : ℕ) (massFixed : GFx) : GFx :=
  ⟨rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re, 0⟩

/-- The fixed-point reciprocal approximates the true reciprocal of the
bump mass. The only inputs are a certified mass error at most 1/8 and the
elementary lower bound bumpMass≥1/4. -/
theorem bumpMassInvFixed_error
    (q : ℕ) (massFixed : GFx) (εM : ℝ)
    (hεM : 0 ≤ εM) (hsmall : εM ≤ 1 / 8)
    (hmass :
      ‖val q massFixed - (bumpMass : ℂ)‖ ≤ εM) :
    ‖val q (bumpMassInvFixed q massFixed) -
        (bumpMass⁻¹ : ℂ)‖ ≤
      1 / (2 * (2 : ℝ) ^ q) + 32 * εM := by
  let m : ℝ := (massFixed.re : ℝ) / (2 : ℝ) ^ q
  have hmerror : |m - bumpMass| ≤ εM := by
    have h := Complex.abs_re_le_norm
      (val q massFixed - (bumpMass : ℂ))
    have h' : |(val q massFixed).re - bumpMass| ≤ εM := by
      simpa [Complex.sub_re, m, val] using h.trans (by simpa using hmass)
    exact h'
  have hmlo : 1 / 8 ≤ m := by
    have hmasslo := bumpMass_ge
    have h := abs_le.mp hmerror
    linarith
  have hmnop : 0 < m := lt_of_lt_of_le (by norm_num) hmlo
  have hden : 0 < massFixed.re := by
    have hmreal : (massFixed.re : ℝ) = m * 2 ^ q := by
      dsimp [m]
      field_simp
    have hmrealpos : 0 < (massFixed.re : ℝ) := by
      rw [hmreal]
      positivity
    exact_mod_cast hmrealpos
  have hround := rdivG_error ((2 : ℤ) ^ (2 * q)) massFixed.re hden
  have hqpos : (0 : ℝ) < 2 ^ q := by positivity
  have hquot :
      |((rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re : ℤ) : ℝ) /
          (2 : ℝ) ^ q - m⁻¹| ≤
        1 / (2 * (2 : ℝ) ^ q) := by
    have hpow :
        (((2 : ℤ) ^ (2 * q) : ℤ) : ℝ) /
            (massFixed.re : ℝ) / (2 : ℝ) ^ q = m⁻¹ := by
      dsimp [m]
      have hmne : (massFixed.re : ℝ) ≠ 0 := by exact_mod_cast hden.ne'
      have h2 : (((2 : ℤ) ^ (2 * q) : ℤ) : ℝ) = ((2 : ℝ) ^ q) ^ 2 := by
        push_cast
        rw [← pow_mul, mul_comm]
      rw [h2]
      field_simp
      try ring
    have hscaled' :
        |((rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re : ℤ) : ℝ) /
            (2 : ℝ) ^ q -
          (((2 : ℤ) ^ (2 * q) : ℤ) : ℝ) /
            (massFixed.re : ℝ) / (2 : ℝ) ^ q| ≤
          1 / (2 * (2 : ℝ) ^ q) := by
      rw [← sub_div, abs_div, abs_of_pos hqpos]
      calc
        |((rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re : ℤ) : ℝ) -
            (((2 : ℤ) ^ (2 * q) : ℤ) : ℝ) / (massFixed.re : ℝ)| /
              (2 : ℝ) ^ q
          ≤ (1 / 2) / (2 : ℝ) ^ q :=
            div_le_div_of_nonneg_right hround (le_of_lt hqpos)
        _ = 1 / (2 * (2 : ℝ) ^ q) := by ring
    rw [hpow] at hscaled'
    exact hscaled'
  have hinv :
      |m⁻¹ - bumpMass⁻¹| ≤ 32 * εM := by
    have hmasspos : 0 < bumpMass := bumpMass_pos
    have hprodlo : (1 / 32 : ℝ) ≤ m * bumpMass := by
      calc
        (1 / 32 : ℝ) = (1 / 8) * (1 / 4) := by norm_num
        _ ≤ m * bumpMass :=
          mul_le_mul hmlo bumpMass_ge (by norm_num) hmnop.le
    have hidentity :
        m⁻¹ - bumpMass⁻¹ = (bumpMass - m) / (m * bumpMass) := by
      field_simp
      try ring
    rw [hidentity, abs_div, abs_of_pos (mul_pos hmnop hmasspos)]
    calc
      |bumpMass - m| / (m * bumpMass)
        ≤ εM / (m * bumpMass) :=
          div_le_div_of_nonneg_right (by simpa [abs_sub_comm] using hmerror)
            (le_of_lt (mul_pos hmnop hmasspos))
      _ ≤ εM / (1 / 32) := by
          exact div_le_div_of_nonneg_left hεM (by norm_num) hprodlo
      _ = 32 * εM := by ring
  have hvalInv :
      val q (bumpMassInvFixed q massFixed) =
        ((((rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re : ℤ) : ℝ) /
          (2 : ℝ) ^ q : ℝ) : ℂ) := by
    apply Complex.ext
    · simp only [val, bumpMassInvFixed, Complex.ofReal_re]
    · simp only [val, bumpMassInvFixed, Complex.ofReal_im, Int.cast_zero, zero_div]
  have hreal :
      |((rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re : ℤ) : ℝ) /
          (2 : ℝ) ^ q - bumpMass⁻¹| ≤
        1 / (2 * (2 : ℝ) ^ q) + 32 * εM := by
    calc
      _ ≤ |((rdivG ((2 : ℤ) ^ (2 * q)) massFixed.re : ℤ) : ℝ) /
              (2 : ℝ) ^ q - m⁻¹| + |m⁻¹ - bumpMass⁻¹| :=
        abs_sub_le _ _ _
      _ ≤ 1 / (2 * (2 : ℝ) ^ q) + 32 * εM :=
        add_le_add hquot hinv
  rw [hvalInv, ← Complex.ofReal_inv, ← Complex.ofReal_sub, Complex.norm_real,
    Real.norm_eq_abs]
  exact hreal

end GFx
end ThreeTen
end DirichletDivisor
