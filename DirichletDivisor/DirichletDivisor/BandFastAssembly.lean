import DirichletDivisor.BandFastTotal
import DirichletDivisor.WeightDecomp

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- The frequency-`h` oscillation summed over the columns `a ≤ Y`. -/
noncomputable def hiF (c : ℕ → ℝ) (N : ℝ) (Y h : ℕ) : ℝ :=
  ∑ a ∈ Icc 1 Y, c a * Real.cos (2 * Real.pi * (h : ℝ) * (N / (a : ℝ)))

theorem icc_one_eq_ioc (n : ℕ) : Icc 1 n = Ioc 0 n := by
  ext x
  simp only [Finset.mem_Icc, Finset.mem_Ioc]
  omega

theorem colSum_swap (T N : ℝ) (m M Y : ℕ) (c : ℕ → ℝ) :
    ∑ a ∈ Icc 1 Y, c a * colSum T N m M a
      = ∑ h ∈ Ioc m M, partWeight T (h : ℝ) * hiF c N Y h := by
  unfold colSum hiF
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro h _
  apply Finset.sum_congr rfl
  intro a _
  ring

/-- Truncating a band sum at `Hmax`: the band weight vanishes for `h ≤ T`. -/
theorem band_sum_trunc (T : ℝ) (hT : 0 < T) (m Hmax M : ℕ) (hmT : (m : ℝ) ≤ T)
    (hmH : m ≤ Hmax) (hHM : Hmax ≤ M) (g : ℕ → ℝ) :
    ∑ h ∈ Icc 1 Hmax, partWeight T (h : ℝ) * g h
      = ∑ h ∈ Ioc m M, partWeight T (h : ℝ) * g h
        - ∑ h ∈ Ioc Hmax M, partWeight T (h : ℝ) * g h := by
  have z : ∑ h ∈ Ioc 0 m, partWeight T (h : ℝ) * g h = 0 := by
    apply Finset.sum_eq_zero
    intro h hh
    have h1 : (h : ℝ) ≤ m := by exact_mod_cast (Finset.mem_Ioc.1 hh).2
    rw [partWeight_zero_of_le T hT (h : ℝ) (h1.trans hmT), zero_mul]
  have e1 := Finset.sum_Ioc_consecutive (fun h : ℕ => partWeight T (h : ℝ) * g h)
    (Nat.zero_le m) hmH
  have e2 := Finset.sum_Ioc_consecutive (fun h : ℕ => partWeight T (h : ℝ) * g h) hmH hHM
  rw [icc_one_eq_ioc]
  linarith

/-- **Decomposition of the weighted oscillatory sum.**  With `Hmax ≤ H·2^J`, `m ≤ H`, `m ≤ Hmax ≤ M`:
`Σ_{h≤Hmax} h⁻² F(h)` is the smooth middle part plus the `J` band sums (as `colSum`s over the
columns) minus the overhang of the bands beyond `Hmax`. -/
theorem weighted_band_decomp (H : ℝ) (hH : 0 < H) (J : ℕ) (m Hmax M : ℕ)
    (hmH : (m : ℝ) ≤ H) (hmHm : m ≤ Hmax) (hHM : Hmax ≤ M)
    (hJ : (Hmax : ℝ) ≤ H * 2 ^ J) (N : ℝ) (Y : ℕ) (c : ℕ → ℝ) :
    ∑ h ∈ Icc 1 Hmax, (1 / (h : ℝ) ^ 2) * hiF c N Y h
      = ∑ h ∈ Icc 1 Hmax, middleWeight H h * hiF c N Y h
        + ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y, c a * colSum (H * 2 ^ j) N m M a
        - ∑ j ∈ Finset.range J, ∑ h ∈ Ioc Hmax M,
            partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h := by
  rw [weighted_sum_decomp H hH J Hmax hJ (hiF c N Y)]
  have hj : ∀ j ∈ Finset.range J,
      ∑ h ∈ Icc 1 Hmax, partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h
        = ∑ a ∈ Icc 1 Y, c a * colSum (H * 2 ^ j) N m M a
          - ∑ h ∈ Ioc Hmax M, partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h := by
    intro j _
    have h2j : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
    have hTj : H ≤ H * 2 ^ j := by nlinarith
    rw [colSum_swap]
    exact band_sum_trunc (H * 2 ^ j) (by linarith) m Hmax M (hmH.trans hTj) hmHm hHM _
  rw [Finset.sum_congr rfl hj, Finset.sum_sub_distrib]
  ring

/-- **Fast evaluation of the weighted sum.**  Up to the overhang `Ov` (the bands' mass beyond
`Hmax`) the weighted sum equals the middle part plus the polynomial (`colFast`) band evaluations,
with error at most `J · N^{11/30} · C · fastConst · N^{-A}`. -/
theorem weighted_fast_error (H : ℝ) (J : ℕ) (m Hmax M : ℕ) (hm1 : 1 ≤ m) (hmH : (m : ℝ) ≤ H)
    (hmHm : m ≤ Hmax) (hHM : Hmax ≤ M) (hJ : (Hmax : ℝ) ≤ H * 2 ^ J)
    (hM : 4 * (H * 2 ^ J) ≤ (M : ℝ)) (N A : ℝ) (hN1 : 1 ≤ N) (hA : 0 ≤ A)
    (hN : (120 * A) ^ (60 : ℝ) ≤ N) (hH : N ^ (1 / 15 : ℝ) ≤ H)
    (Y : ℕ) (hY : (Y : ℝ) ≤ N ^ (11 / 30 : ℝ)) (c : ℕ → ℝ) (C : ℝ) (hc : ∀ a, |c a| ≤ C) :
    |∑ h ∈ Icc 1 Hmax, (1 / (h : ℝ) ^ 2) * hiF c N Y h
      - (∑ h ∈ Icc 1 Hmax, middleWeight H h * hiF c N Y h
        + ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
            c a * colFast (H * 2 ^ j) N A (fastOrder N A) a)
      + ∑ j ∈ Finset.range J, ∑ h ∈ Ioc Hmax M,
            partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h|
      ≤ (J : ℝ) * (N ^ (11 / 30 : ℝ) * (C * (fastConst * N ^ (-A)))) := by
  have hH1 : 1 ≤ H := by
    have : 1 ≤ N ^ (1 / 15 : ℝ) := Real.one_le_rpow hN1 (by norm_num)
    linarith
  have hid := weighted_band_decomp H (by linarith) J m Hmax M hmH hmHm hHM hJ N Y c
  have hsub : ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (colSum (H * 2 ^ j) N m M a - colFast (H * 2 ^ j) N A (fastOrder N A) a)
      = ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y, c a * colSum (H * 2 ^ j) N m M a
        - ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
            c a * colFast (H * 2 ^ j) N A (fastOrder N A) a := by
    simp only [mul_sub, Finset.sum_sub_distrib]
  have key : ∑ h ∈ Icc 1 Hmax, (1 / (h : ℝ) ^ 2) * hiF c N Y h
      - (∑ h ∈ Icc 1 Hmax, middleWeight H h * hiF c N Y h
        + ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
            c a * colFast (H * 2 ^ j) N A (fastOrder N A) a)
      + ∑ j ∈ Finset.range J, ∑ h ∈ Ioc Hmax M,
            partWeight (H * 2 ^ j) (h : ℝ) * hiF c N Y h
      = ∑ j ∈ Finset.range J, ∑ a ∈ Icc 1 Y,
        c a * (colSum (H * 2 ^ j) N m M a - colFast (H * 2 ^ j) N A (fastOrder N A) a) := by
    rw [hsub]; linarith
  rw [key]
  exact band_fast_total H J m M hm1 hmH hM N A hN1 hA hN hH Y hY c C hc

end ThreeTen
end DirichletDivisor
