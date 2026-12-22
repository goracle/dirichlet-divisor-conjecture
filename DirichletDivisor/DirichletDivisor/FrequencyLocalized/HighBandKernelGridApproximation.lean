module

public import DirichletDivisor.FrequencyLocalized.HighBandWindowCost
public import DirichletDivisor.FrequencyLocalized.HighBandKernelRegularity

@[expose] public section

/-!
# Finite-grid approximation of the high-band product-fiber sum

The high-band Poisson/fiber theorem reduces the arithmetic interior to
finite sums of highBandPairKernelContribution.  This module propagates
the explicit Lipschitz error for highBandKernel through those sums.

The result is an analytic discretization bound.  The construction and
bit-cost of certified grid values remain a separate numerical task.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Replace the exact Fourier-kernel value in one divisor-pair contribution
by a value sampled at a nearby frequency-grid point. -/
noncomputable def highBandPairKernelGridContribution
    (N : ℝ) (T : ℝ) (p : ℕ × ℕ) (grid : ℝ → ℝ) : ℝ :=
  ((p.1 : ℝ) / T) *
    highBandKernel
      (grid ((T / (p.1 : ℝ)) *
        (N - (p.1 : ℝ) * (p.2 : ℝ))))

/-- Pointwise error for one pair: the Poisson prefactor multiplies the
kernel's 12*pi*delta grid error. -/
theorem highBandPairKernelContribution_grid_error
    (N T δ W : ℝ) (p : ℕ × ℕ) (grid : ℝ → ℝ)
    (hT : 0 < T) (hδ : 0 ≤ δ)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ)
    (hweight_le : (p.1 : ℝ) / T ≤ W) :
    |highBandPairKernelContribution N T p -
        highBandPairKernelGridContribution N T p grid| ≤
      W * (12 * Real.pi * δ) := by
  let ξ : ℝ := (T / (p.1 : ℝ)) *
    (N - (p.1 : ℝ) * (p.2 : ℝ))
  have hkernel :
      |highBandKernel ξ - highBandKernel (grid ξ)| ≤
        12 * Real.pi * δ :=
    highBandKernel_grid_error ξ (grid ξ) δ (hgrid ξ)
  have hweight : 0 ≤ (p.1 : ℝ) / T :=
    div_nonneg (Nat.cast_nonneg _) hT.le
  have herror_nonneg : 0 ≤ 12 * Real.pi * δ := by positivity
  calc
    |highBandPairKernelContribution N T p -
        highBandPairKernelGridContribution N T p grid|
      = |((p.1 : ℝ) / T) *
          (highBandKernel ξ - highBandKernel (grid ξ))| := by
            simp [highBandPairKernelContribution,
              highBandPairKernelGridContribution, ξ, mul_sub]
    _ = ((p.1 : ℝ) / T) *
          |highBandKernel ξ - highBandKernel (grid ξ)| := by
            rw [abs_mul, abs_of_nonneg hweight]
    _ ≤ ((p.1 : ℝ) / T) * (12 * Real.pi * δ) :=
      mul_le_mul_of_nonneg_left hkernel hweight
    _ ≤ W * (12 * Real.pi * δ) :=
      mul_le_mul_of_nonneg_right hweight_le herror_nonneg

/-- Finite-sum propagation of the grid error.  If every pair in a finite
set has Poisson prefactor at most W, replacing every exact kernel value by
a grid value within delta changes the entire sum by at most
|S| * W * 12*pi*delta. -/
theorem highBandPairKernelGrid_sum_error
    (N T δ W : ℝ) (S : Finset (ℕ × ℕ)) (grid : ℝ → ℝ)
    (hT : 0 < T) (hδ : 0 ≤ δ)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ)
    (hweight_le : ∀ p ∈ S, (p.1 : ℝ) / T ≤ W) :
    |(∑ p ∈ S, highBandPairKernelContribution N T p) -
        (∑ p ∈ S, highBandPairKernelGridContribution N T p grid)| ≤
      (S.card : ℝ) * W * (12 * Real.pi * δ) := by
  have hsum :
      (∑ p ∈ S, highBandPairKernelContribution N T p) -
          (∑ p ∈ S, highBandPairKernelGridContribution N T p grid) =
        ∑ p ∈ S,
          (highBandPairKernelContribution N T p -
            highBandPairKernelGridContribution N T p grid) := by
    rw [Finset.sum_sub_distrib]
  calc
    |(∑ p ∈ S, highBandPairKernelContribution N T p) -
        (∑ p ∈ S, highBandPairKernelGridContribution N T p grid)|
      = |∑ p ∈ S,
          (highBandPairKernelContribution N T p -
            highBandPairKernelGridContribution N T p grid)| := by
              rw [hsum]
    _ ≤ ∑ p ∈ S,
          |highBandPairKernelContribution N T p -
            highBandPairKernelGridContribution N T p grid| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _p ∈ S, W * (12 * Real.pi * δ) := by
      apply Finset.sum_le_sum
      intro p hp
      exact highBandPairKernelContribution_grid_error
        N T δ W p grid hT hδ hgrid (hweight_le p hp)
    _ = (S.card : ℝ) * (W * (12 * Real.pi * δ)) := by
      rw [Finset.sum_const, nsmul_eq_mul]
    _ = (S.card : ℝ) * W * (12 * Real.pi * δ) := by ring



/-- Aggregate grid error over a finite dyadic family.  The frequency scale,
interior pair set, and grid may vary by band.  If every band has at most C
pairs and every Poisson prefactor is at most W, the complete sum has error
at most J*C*W*12*pi*delta. -/
theorem highBandPairKernelGrid_bands_sum_error
    (N δ W C : ℝ) (J : ℕ)
    (T : ℕ → ℝ) (S : ℕ → Finset (ℕ × ℕ))
    (grid : ℕ → ℝ → ℝ)
    (hδ : 0 ≤ δ) (hW : 0 ≤ W)
    (hT : ∀ j ∈ Finset.range J, 0 < T j)
    (hgrid : ∀ j ∈ Finset.range J, ∀ ξ : ℝ,
      |ξ - grid j ξ| ≤ δ)
    (hweight : ∀ j ∈ Finset.range J, ∀ p ∈ S j,
      (p.1 : ℝ) / T j ≤ W)
    (hcard : ∀ j ∈ Finset.range J, (S j).card ≤ C) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
          (grid j))| ≤
      (J : ℝ) * C * W * (12 * Real.pi * δ) := by
  let bandError : ℕ → ℝ := fun j =>
    (∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
      (∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
        (grid j))
  have hbandError :
      ∀ j ∈ Finset.range J,
        |bandError j| ≤ C * (W * (12 * Real.pi * δ)) := by
    intro j hj
    have hsingle := highBandPairKernelGrid_sum_error
      N (T j) δ W (S j) (grid j)
      (hT j hj) hδ (hgrid j hj) (hweight j hj)
    have hcardR : ((S j).card : ℝ) ≤ C := by
      exact_mod_cast hcard j hj
    calc
      |bandError j|
          ≤ ((S j).card : ℝ) * (W * (12 * Real.pi * δ)) := by
            simpa [bandError, mul_assoc] using hsingle
      _ ≤ C * (W * (12 * Real.pi * δ)) :=
        mul_le_mul_of_nonneg_right hcardR (by positivity)
  have hsum :
      (∑ j ∈ Finset.range J,
          ∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
        (∑ j ∈ Finset.range J,
          ∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
            (grid j)) =
        ∑ j ∈ Finset.range J, bandError j := by
    simp only [bandError]
    rw [Finset.sum_sub_distrib]
  calc
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelContribution N (T j) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelGridContribution N (T j) p
          (grid j))|
      = |∑ j ∈ Finset.range J, bandError j| := by rw [hsum]
    _ ≤ ∑ j ∈ Finset.range J, |bandError j| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range J, C * (W * (12 * Real.pi * δ)) := by
      apply Finset.sum_le_sum
      intro j hj
      exact hbandError j hj
    _ = (J : ℝ) * (C * (W * (12 * Real.pi * δ))) := by
      rw [Finset.sum_const, nsmul_eq_mul, Finset.card_range]
    _ = (J : ℝ) * C * W * (12 * Real.pi * δ) := by ring



/-- Every pair in a band interior has first coordinate at most Y, because
the band interior is filtered from the common finite pair set. -/
theorem highBandBandInteriorPairSet_first_le
    (N Y : ℕ) (U H T : ℝ) {p : ℕ × ℕ}
    (hp : p ∈ highBandBandInteriorPairSet N Y U H T) :
    p.1 ≤ Y := by
  have hcommon : p ∈ highBandFactorizationPairSet N Y U H :=
    (Finset.mem_filter.mp hp).1
  unfold highBandFactorizationPairSet at hcommon
  unfold windowPairSet at hcommon
  have hbase := (Finset.mem_filter.mp hcommon).1
  have hprod := Finset.mem_product.mp hbase
  exact (Finset.mem_Icc.mp hprod.1).2

/-- The Poisson prefactor on the actual band interior is uniformly at most
Y/H whenever the band scale T is at least H. -/
theorem highBandBandInteriorPairSet_prefactor_le
    (N Y : ℕ) (U H T : ℝ) {p : ℕ × ℕ}
    (hH : 0 < H) (hHT : H ≤ T)
    (hp : p ∈ highBandBandInteriorPairSet N Y U H T) :
    (p.1 : ℝ) / T ≤ (Y : ℝ) / H := by
  have ha : (p.1 : ℝ) ≤ (Y : ℝ) := by
    exact_mod_cast highBandBandInteriorPairSet_first_le N Y U H T hp
  have hY : 0 ≤ (Y : ℝ) := by positivity
  have hscale : 1 ≤ T / H :=
    (le_div_iff₀ hH).2 (by nlinarith)
  have hYscale : (Y : ℝ) ≤ (Y : ℝ) * (T / H) := by
    calc
      (Y : ℝ) = (Y : ℝ) * 1 := by ring
      _ ≤ (Y : ℝ) * (T / H) :=
        mul_le_mul_of_nonneg_left hscale hY
  have hbound : (p.1 : ℝ) ≤ (Y : ℝ) * (T / H) :=
    le_trans ha hYscale
  apply (div_le_iff₀ (lt_of_lt_of_le hH hHT)).2
  calc
    (p.1 : ℝ) ≤ (Y : ℝ) * (T / H) := hbound
    _ = ((Y : ℝ) / H) * T := by
      rw [div_eq_mul_inv, div_eq_mul_inv]
      ring

/-- Direct grid-error bound for the actual band-specific interior.  The
abstract prefactor W specializes to the natural scale Y/H. -/
theorem highBandBandInteriorPairSet_grid_error
    (N Y : ℕ) (U H T δ : ℝ) (grid : ℝ → ℝ)
    (hH : 0 < H) (hHT : H ≤ T) (hδ : 0 ≤ δ)
    (hgrid : ∀ ξ : ℝ, |ξ - grid ξ| ≤ δ) :
    |(∑ p ∈ highBandBandInteriorPairSet N Y U H T,
        highBandPairKernelContribution (N : ℝ) T p) -
      (∑ p ∈ highBandBandInteriorPairSet N Y U H T,
        highBandPairKernelGridContribution (N : ℝ) T p grid)| ≤
      ((highBandBandInteriorPairSet N Y U H T).card : ℝ) *
        ((Y : ℝ) / H) * (12 * Real.pi * δ) := by
  have hT : 0 < T := lt_of_lt_of_le hH hHT
  have hweight : ∀ p ∈ highBandBandInteriorPairSet N Y U H T,
      (p.1 : ℝ) / T ≤ (Y : ℝ) / H := by
    intro p hp
    exact highBandBandInteriorPairSet_prefactor_le
      N Y U H T hH hHT hp
  exact highBandPairKernelGrid_sum_error
    (N : ℝ) T δ ((Y : ℝ) / H)
    (highBandBandInteriorPairSet N Y U H T) grid
    hT hδ hgrid hweight



/-- Aggregate grid error for the actual active dyadic interiors.  Every
band uses its own Poisson scale and grid, but all the band-specific pair
sets are subsets of the same common factorization pair set. -/
theorem highBandDyadicInteriorPairSet_grid_error
    (N Y : ℕ) (U H δ : ℝ) (J : ℕ) (grid : ℕ → ℝ → ℝ)
    (hH : 0 < H) (hδ : 0 ≤ δ)
    (hgrid : ∀ j ∈ Finset.range J, ∀ ξ : ℝ,
      |ξ - grid j ξ| ≤ δ) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelGridContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p (grid j))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * (12 * Real.pi * δ) := by
  let T : ℕ → ℝ := fun j => H * (2 : ℝ) ^ (j + 1)
  let S : ℕ → Finset (ℕ × ℕ) :=
    fun j => highBandBandInteriorPairSet N Y U H (T j)
  have hT : ∀ j ∈ Finset.range J, 0 < T j := by
    intro j hj
    dsimp [T]
    positivity
  have hgrid' : ∀ j ∈ Finset.range J, ∀ ξ : ℝ,
      |ξ - grid j ξ| ≤ δ := hgrid
  have hweight : ∀ j ∈ Finset.range J, ∀ p ∈ S j,
      (p.1 : ℝ) / T j ≤ (Y : ℝ) / H := by
    intro j hj p hp
    have hHT : H ≤ T j := by
      dsimp [T]
      have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
        one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
      calc
        H = H * 1 := by ring
        _ ≤ H * (2 : ℝ) ^ (j + 1) :=
          mul_le_mul_of_nonneg_left hpow hH.le
    exact highBandBandInteriorPairSet_prefactor_le
      N Y U H (T j) hH hHT hp
  have hsubset : ∀ j ∈ Finset.range J,
      S j ⊆ highBandFactorizationPairSet N Y U H := by
    intro j hj p hp
    exact (Finset.mem_filter.mp hp).1
  have hcard : ∀ j ∈ Finset.range J,
      (S j).card ≤ (highBandFactorizationPairSet N Y U H).card := by
    intro j hj
    exact Finset.card_le_card (hsubset j hj)
  have hcardR : ∀ j ∈ Finset.range J,
      ((S j).card : ℝ) ≤
        ((highBandFactorizationPairSet N Y U H).card : ℝ) := by
    intro j hj
    exact_mod_cast hcard j hj
  have hW : 0 ≤ (Y : ℝ) / H := by positivity
  have hbound :=
    highBandPairKernelGrid_bands_sum_error
      (N : ℝ) δ ((Y : ℝ) / H)
      ((highBandFactorizationPairSet N Y U H).card : ℝ)
      J T S grid hδ hW hT hgrid' hweight hcardR
  simpa [T, S] using hbound


/-! ## A canonical rational frequency grid -/

/-- Integer index of the lower rational grid point. -/
noncomputable def highBandKernelFloorGridIndex (q : ℕ) (ξ : ℝ) : ℤ :=
  Int.floor ((q : ℝ) * ξ)

/-- Rational grid point immediately below ξ, with mesh 1/q. -/
noncomputable def highBandKernelFloorGrid (q : ℕ) (ξ : ℝ) : ℝ :=
  (highBandKernelFloorGridIndex q ξ : ℝ) / (q : ℝ)

/-- Every real number lies between its lower grid point and that point plus
one mesh width. -/
theorem highBandKernelFloorGrid_bracket
    (q : ℕ) (hq : 0 < q) (ξ : ℝ) :
    highBandKernelFloorGrid q ξ ≤ ξ ∧
      ξ ≤ highBandKernelFloorGrid q ξ + 1 / (q : ℝ) := by
  have hqR : 0 < (q : ℝ) := Nat.cast_pos.mpr hq
  have hfloor := Int.floor_le ((q : ℝ) * ξ)
  have hceil := (Int.lt_floor_add_one ((q : ℝ) * ξ)).le
  constructor
  · apply (div_le_iff₀ hqR).2
    have h' : (highBandKernelFloorGridIndex q ξ : ℝ) ≤ (q : ℝ) * ξ := by
      simpa [highBandKernelFloorGridIndex] using hfloor
    linarith [mul_comm ξ (q : ℝ)]
  · have hupper :
        (q : ℝ) * ξ ≤
          (highBandKernelFloorGridIndex q ξ : ℝ) + 1 := by
      simpa [highBandKernelFloorGridIndex] using hceil
    have hdiv :
        ξ ≤ ((highBandKernelFloorGridIndex q ξ : ℝ) + 1) / (q : ℝ) :=
      (le_div_iff₀ hqR).2 (by linarith [mul_comm ξ (q : ℝ)])
    calc
      ξ ≤ ((highBandKernelFloorGridIndex q ξ : ℝ) + 1) / (q : ℝ) := hdiv
      _ = highBandKernelFloorGrid q ξ + 1 / (q : ℝ) := by
        simp [highBandKernelFloorGrid]
        ring

/-- Uniform mesh error for the canonical floor grid. -/
theorem highBandKernelFloorGrid_error
    (q : ℕ) (hq : 0 < q) (ξ : ℝ) :
    |ξ - highBandKernelFloorGrid q ξ| ≤ 1 / (q : ℝ) := by
  obtain ⟨hlo, hhi⟩ := highBandKernelFloorGrid_bracket q hq ξ
  rw [abs_le]
  constructor <;> linarith



/-- The integer indices needed for frequencies in the interval [-U,U].
The endpoints are intentionally padded by one cell on the left. -/
noncomputable def highBandKernelFloorGridIndexRange (q : ℕ) (U : ℝ) : Finset ℤ :=
  Finset.Icc (Int.floor (-(q : ℝ) * U) - 1)
    (Int.floor ((q : ℝ) * U))

/-- A frequency bounded by U uses an index in the explicit finite grid range. -/
theorem highBandKernelFloorGridIndex_mem_range
    (q : ℕ) (U ξ : ℝ) (hξ : |ξ| ≤ U) :
    highBandKernelFloorGridIndex q ξ ∈
      highBandKernelFloorGridIndexRange q U := by
  have hq0 : 0 ≤ (q : ℝ) := Nat.cast_nonneg q
  have hξ' := abs_le.mp hξ
  have hargLo : -(q : ℝ) * U ≤ (q : ℝ) * ξ := by
    have := mul_le_mul_of_nonneg_left hξ'.1 hq0
    linarith
  have hargHi : (q : ℝ) * ξ ≤ (q : ℝ) * U :=
    mul_le_mul_of_nonneg_left hξ'.2 hq0
  have hfloorHi :
      Int.floor ((q : ℝ) * ξ) ≤ Int.floor ((q : ℝ) * U) :=
    Int.floor_mono hargHi
  have hfloorLoReal :
      ((Int.floor (-(q : ℝ) * U) : ℤ) : ℝ) - 1 ≤
        ((Int.floor ((q : ℝ) * ξ) : ℤ) : ℝ) := by
    have hbase : ((Int.floor (-(q : ℝ) * U) : ℤ) : ℝ) ≤
        -(q : ℝ) * U := Int.floor_le _
    have hstep : (q : ℝ) * ξ - 1 <
        ((Int.floor ((q : ℝ) * ξ) : ℤ) : ℝ) :=
      Int.sub_one_lt_floor _
    linarith
  have hfloorLo :
      Int.floor (-(q : ℝ) * U) - 1 ≤
        Int.floor ((q : ℝ) * ξ) := by
    exact_mod_cast hfloorLoReal
  change Int.floor ((q : ℝ) * ξ) ∈
    Finset.Icc (Int.floor (-(q : ℝ) * U) - 1)
      (Int.floor ((q : ℝ) * U))
  exact Finset.mem_Icc.mpr ⟨hfloorLo, hfloorHi⟩

/-- Every actual band-interior frequency lies in [-U,U]. -/
theorem highBandBandInteriorPairSet_frequency_abs_le
    (N Y : ℕ) (U H T : ℝ) {p : ℕ × ℕ}
    (hT : 0 < T) (hU : 0 ≤ U)
    (hp : p ∈ highBandBandInteriorPairSet N Y U H T) :
    |(T / (p.1 : ℝ)) *
        ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))| ≤ U := by
  have hpCommon : p ∈ highBandFactorizationPairSet N Y U H :=
    (Finset.mem_filter.mp hp).1
  unfold highBandFactorizationPairSet at hpCommon
  unfold windowPairSet at hpCommon
  have hpBase := (Finset.mem_filter.mp hpCommon).1
  have hpProd := Finset.mem_product.mp hpBase
  have hapos : 0 < (p.1 : ℝ) := by
    have hnat : 1 ≤ p.1 := (Finset.mem_Icc.mp hpProd.1).1
    exact_mod_cast (lt_of_lt_of_le (by omega : 0 < 1) hnat)
  have hInterior :
      |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| <
        (p.1 : ℝ) * U / T :=
    (Finset.mem_filter.mp hp).2
  have hscale : 0 < T / (p.1 : ℝ) :=
    div_pos hT hapos
  have hmul :
      (T / (p.1 : ℝ)) *
        |(N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)| ≤ U := by
    have := mul_lt_mul_of_pos_left hInterior hscale
    have hcancel :
        (T / (p.1 : ℝ)) * ((p.1 : ℝ) * U / T) = U := by
      field_simp [ne_of_gt hT, ne_of_gt hapos]
    rw [hcancel] at this
    exact this.le
  rw [abs_mul, abs_of_pos hscale]
  exact hmul

/-- The actual product-fiber frequency on a band interior has an integer
floor-grid index in the finite range determined by q and U. -/
theorem highBandBandInteriorPairSet_gridIndex_mem_range
    (N Y : ℕ) (U H T : ℝ) (q : ℕ) {p : ℕ × ℕ}
    (hT : 0 < T) (hU : 0 ≤ U) (hq : 0 < q)
    (hp : p ∈ highBandBandInteriorPairSet N Y U H T) :
    highBandKernelFloorGridIndex q
        ((T / (p.1 : ℝ)) *
          ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))) ∈
      highBandKernelFloorGridIndexRange q U := by
  exact highBandKernelFloorGridIndex_mem_range q U _
    (highBandBandInteriorPairSet_frequency_abs_le
      N Y U H T hT hU hp)

/-- Kernel evaluated at the canonical rational floor-grid point. -/
noncomputable def highBandKernelFloorGridValue
    (q : ℕ) (ξ : ℝ) : ℝ :=
  highBandKernel (highBandKernelFloorGrid q ξ)

/-- The deterministic floor-grid approximation has kernel error 12*pi/q. -/
theorem highBandKernelFloorGridValue_error
    (q : ℕ) (hq : 0 < q) (ξ : ℝ) :
    |highBandKernel ξ - highBandKernelFloorGridValue q ξ| ≤
      12 * Real.pi / (q : ℝ) := by
  have hgrid := highBandKernelFloorGrid_error q hq ξ
  have h := highBandKernel_grid_error ξ (highBandKernelFloorGrid q ξ)
    (1 / (q : ℝ)) hgrid
  have e : 12 * Real.pi * (1 / (q : ℝ)) = 12 * Real.pi / (q : ℝ) := by ring
  rw [e] at h
  exact h

/-- Finite dyadic interior error for the canonical rational floor grid. -/
theorem highBandDyadicInteriorPairSet_floorGrid_error
    (N Y : ℕ) (U H : ℝ) (J q : ℕ)
    (hq : 0 < q) (hH : 0 < H) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelGridContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p
            (highBandKernelFloorGrid q))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * (12 * Real.pi / (q : ℝ)) := by
  have hgrid : ∀ j ∈ Finset.range J, ∀ ξ : ℝ,
      |ξ - highBandKernelFloorGrid q ξ| ≤ 1 / (q : ℝ) := by
    intro j hj ξ
    exact highBandKernelFloorGrid_error q hq ξ
  have h := highBandDyadicInteriorPairSet_grid_error
    N Y U H (1 / (q : ℝ)) J (fun _ => highBandKernelFloorGrid q)
    hH (by positivity) hgrid
  simpa only [show 12 * Real.pi * (1 / (q : ℝ)) =
      12 * Real.pi / (q : ℝ) by ring] using h



/-- A finite table is read at the floor-grid index.  Values outside the
explicit range are irrelevant to every band-interior contribution. -/
noncomputable def highBandKernelFloorGridTable
    (q : ℕ) (table : ℤ → ℝ) (ξ : ℝ) : ℝ :=
  table (highBandKernelFloorGridIndex q ξ)

/-- If each stored table value approximates the exact kernel at its rational
grid point to error epsilon, then every frequency in [-U,U] is approximated
to error 12*pi/q + epsilon. -/
theorem highBandKernelFloorGridTable_error
    (q : ℕ) (hq : 0 < q) (U ε : ℝ) (table : ℤ → ℝ)
    (hU : 0 ≤ U) (hε : 0 ≤ ε)
    (hTable : ∀ i ∈ highBandKernelFloorGridIndexRange q U,
      |table i - highBandKernel ((i : ℝ) / (q : ℝ))| ≤ ε)
    (ξ : ℝ) (hξ : |ξ| ≤ U) :
    |highBandKernel ξ - highBandKernelFloorGridTable q table ξ| ≤
      12 * Real.pi / (q : ℝ) + ε := by
  let i : ℤ := highBandKernelFloorGridIndex q ξ
  have hi : i ∈ highBandKernelFloorGridIndexRange q U := by
    exact highBandKernelFloorGridIndex_mem_range q U ξ hξ
  have hgrid : highBandKernelFloorGridValue q ξ =
      highBandKernel ((i : ℝ) / (q : ℝ)) := by
    simp [highBandKernelFloorGridValue, highBandKernelFloorGrid,
      highBandKernelFloorGridIndex, i]
  have hkernel := highBandKernelFloorGridValue_error q hq ξ
  have htab := hTable i hi
  have htableLookup :
      highBandKernelFloorGridTable q table ξ = table i := by
    simp [highBandKernelFloorGridTable, i]
  have htableError :
      |highBandKernelFloorGridValue q ξ -
        highBandKernelFloorGridTable q table ξ| ≤ ε := by
    rw [hgrid, htableLookup]
    simpa only [abs_sub_comm] using htab
  calc
    |highBandKernel ξ - highBandKernelFloorGridTable q table ξ|
      = |(highBandKernel ξ - highBandKernelFloorGridValue q ξ) +
          (highBandKernelFloorGridValue q ξ -
            highBandKernelFloorGridTable q table ξ)| := by
              congr 1
              ring
    _ ≤ |highBandKernel ξ - highBandKernelFloorGridValue q ξ| +
          |highBandKernelFloorGridValue q ξ -
            highBandKernelFloorGridTable q table ξ| :=
      abs_add_le _ _
    _ ≤ 12 * Real.pi / (q : ℝ) + ε :=
      add_le_add hkernel htableError

/-- The finite table provides a uniform grid function on all real
frequencies; its values are selected by the canonical floor-grid index. -/
theorem highBandKernelFloorGridTable_uniform_error
    (q : ℕ) (hq : 0 < q) (U ε : ℝ) (table : ℤ → ℝ)
    (hU : 0 ≤ U) (hε : 0 ≤ ε)
    (hTable : ∀ i ∈ highBandKernelFloorGridIndexRange q U,
      |table i - highBandKernel ((i : ℝ) / (q : ℝ))| ≤ ε) :
    ∀ ξ : ℝ, |ξ| ≤ U →
      |highBandKernel ξ - highBandKernelFloorGridTable q table ξ| ≤
        12 * Real.pi / (q : ℝ) + ε := by
  intro ξ hξ
  exact highBandKernelFloorGridTable_error
    q hq U ε table hU hε hTable ξ hξ



/-- A general approximate kernel contribution.  The approximation may be
an exact rational-grid lookup or any certified fixed-point evaluator. -/
noncomputable def highBandPairKernelApproxContribution
    (N T : ℝ) (p : ℕ × ℕ) (approx : ℝ → ℝ) : ℝ :=
  ((p.1 : ℝ) / T) *
    approx ((T / (p.1 : ℝ)) *
      (N - (p.1 : ℝ) * (p.2 : ℝ)))

/-- One-pair error transfer from a uniform kernel approximation. -/
theorem highBandPairKernelContribution_approx_error
    (N T W ε : ℝ) (p : ℕ × ℕ) (approx : ℝ → ℝ)
    (hT : 0 < T) (hW : 0 ≤ W) (hε : 0 ≤ ε)
    (hweight : (p.1 : ℝ) / T ≤ W)
    (happrox : |highBandKernel
        ((T / (p.1 : ℝ)) *
          (N - (p.1 : ℝ) * (p.2 : ℝ))) -
        approx ((T / (p.1 : ℝ)) *
          (N - (p.1 : ℝ) * (p.2 : ℝ)))| ≤ ε) :
    |highBandPairKernelContribution N T p -
        highBandPairKernelApproxContribution N T p approx| ≤
      W * ε := by
  have hweight0 : 0 ≤ (p.1 : ℝ) / T :=
    div_nonneg (Nat.cast_nonneg _) hT.le
  calc
    |highBandPairKernelContribution N T p -
        highBandPairKernelApproxContribution N T p approx|
      = ((p.1 : ℝ) / T) *
          |highBandKernel
              ((T / (p.1 : ℝ)) *
                (N - (p.1 : ℝ) * (p.2 : ℝ))) -
            approx ((T / (p.1 : ℝ)) *
              (N - (p.1 : ℝ) * (p.2 : ℝ)))| := by
                unfold highBandPairKernelContribution
                  highBandPairKernelApproxContribution
                rw [← mul_sub, abs_mul, abs_of_nonneg hweight0]
    _ ≤ ((p.1 : ℝ) / T) * ε :=
      mul_le_mul_of_nonneg_left happrox hweight0
    _ ≤ W * ε :=
      mul_le_mul_of_nonneg_right hweight hε

/-- An entrywise kernel approximation with error epsilon gives a complete
dyadic-interior sum error bounded using the common once-per-product pair
set.  Each band interior is a subset of that one pair set. -/
theorem highBandDyadicInteriorPairSet_approx_error
    (N Y : ℕ) (U H ε : ℝ) (J : ℕ) (approx : ℝ → ℝ)
    (hH : 0 < H) (hε : 0 ≤ ε)
    (hApprox : ∀ j ∈ Finset.range J,
      ∀ p ∈ highBandBandInteriorPairSet N Y U H
          (H * (2 : ℝ) ^ (j + 1)),
        |highBandKernel
            ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
              ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))) -
          approx
            ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
              ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)))| ≤ ε) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p approx)| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * ε := by
  let T : ℕ → ℝ := fun j => H * (2 : ℝ) ^ (j + 1)
  let S : ℕ → Finset (ℕ × ℕ) :=
    fun j => highBandBandInteriorPairSet N Y U H (T j)
  let bandError : ℕ → ℝ := fun j =>
    (∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
      (∑ p ∈ S j,
        highBandPairKernelApproxContribution (N : ℝ) (T j) p approx)
  have hT : ∀ j ∈ Finset.range J, 0 < T j := by
    intro j hj
    dsimp [T]
    positivity
  have hweight : ∀ j ∈ Finset.range J, ∀ p ∈ S j,
      (p.1 : ℝ) / T j ≤ (Y : ℝ) / H := by
    intro j hj p hp
    have hHT : H ≤ T j := by
      dsimp [T]
      have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
        one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
      calc
        H = H * 1 := by ring
        _ ≤ H * (2 : ℝ) ^ (j + 1) :=
          mul_le_mul_of_nonneg_left hpow hH.le
    exact highBandBandInteriorPairSet_prefactor_le
      N Y U H (T j) hH hHT hp
  have hsubset : ∀ j ∈ Finset.range J,
      S j ⊆ highBandFactorizationPairSet N Y U H := by
    intro j hj p hp
    exact (Finset.mem_filter.mp hp).1
  have hcard : ∀ j ∈ Finset.range J,
      ((S j).card : ℝ) ≤
        ((highBandFactorizationPairSet N Y U H).card : ℝ) := by
    intro j hj
    have hn := Finset.card_le_card (hsubset j hj)
    exact_mod_cast hn
  have hW : 0 ≤ (Y : ℝ) / H := by positivity
  have hbandError :
      ∀ j ∈ Finset.range J,
        |bandError j| ≤
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
    intro j hj
    have hsum :
        (∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
          (∑ p ∈ S j,
            highBandPairKernelApproxContribution (N : ℝ) (T j) p approx) =
          ∑ p ∈ S j,
            (highBandPairKernelContribution (N : ℝ) (T j) p -
              highBandPairKernelApproxContribution (N : ℝ) (T j) p approx) := by
      rw [Finset.sum_sub_distrib]
    calc
      |bandError j|
          = |∑ p ∈ S j,
              (highBandPairKernelContribution (N : ℝ) (T j) p -
                highBandPairKernelApproxContribution (N : ℝ) (T j) p approx)| := by
                  simp only [bandError]
                  rw [hsum]
      _ ≤ ∑ p ∈ S j,
            |highBandPairKernelContribution (N : ℝ) (T j) p -
              highBandPairKernelApproxContribution (N : ℝ) (T j) p approx| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _p ∈ S j, ((Y : ℝ) / H) * ε := by
        apply Finset.sum_le_sum
        intro p hp
        exact highBandPairKernelContribution_approx_error
          (N : ℝ) (T j) ((Y : ℝ) / H) ε p approx
          (hT j hj) hW hε (hweight j hj p hp)
          (by
            simpa [T] using hApprox j hj p hp)
      _ ≤ ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
        calc
          _ = ((S j).card : ℝ) * (((Y : ℝ) / H) * ε) := by
            rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ((highBandFactorizationPairSet N Y U H).card : ℝ) *
                (((Y : ℝ) / H) * ε) :=
            mul_le_mul_of_nonneg_right (hcard j hj) (mul_nonneg hW hε)
          _ = ((highBandFactorizationPairSet N Y U H).card : ℝ) *
                ((Y : ℝ) / H) * ε := by ring
  have hsum :
      (∑ j ∈ Finset.range J,
          ∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
        (∑ j ∈ Finset.range J,
          ∑ p ∈ S j,
            highBandPairKernelApproxContribution (N : ℝ) (T j) p approx) =
        ∑ j ∈ Finset.range J, bandError j := by
    simp only [bandError]
    rw [Finset.sum_sub_distrib]
  calc
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ S j,
          highBandPairKernelApproxContribution (N : ℝ) (T j) p approx)|
      = |∑ j ∈ Finset.range J, bandError j| := by rw [hsum]
    _ ≤ ∑ j ∈ Finset.range J, |bandError j| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range J,
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
      apply Finset.sum_le_sum
      intro j hj
      exact hbandError j hj
    _ = (J : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
      rw [Finset.sum_const, nsmul_eq_mul, Finset.card_range]
      ring


/-- The pointwise dyadic kernel approximation remains valid after restricting
columns to `A ≤ a`; the full factorization set is retained as a uniform
cardinality envelope. -/
theorem highBandDyadicInteriorPairSet_approx_error_of_column_lower_bound
    (N Y A : ℕ) (U H ε : ℝ) (J : ℕ) (approx : ℝ → ℝ)
    (hH : 0 < H) (hε : 0 ≤ ε)
    (hApprox : ∀ j ∈ Finset.range J,
      ∀ p ∈ highBandBandInteriorPairSet N Y U H
          (H * (2 : ℝ) ^ (j + 1)),
        |highBandKernel
            ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
              ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))) -
          approx
            ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
              ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ)))| ≤ ε) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ ((highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ ((highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p approx)| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * ε := by
  let T : ℕ → ℝ := fun j => H * (2 : ℝ) ^ (j + 1)
  let S : ℕ → Finset (ℕ × ℕ) :=
    fun j => (highBandBandInteriorPairSet N Y U H (T j)).filter (fun p => A ≤ p.1)
  let bandError : ℕ → ℝ := fun j =>
    (∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
      (∑ p ∈ S j,
        highBandPairKernelApproxContribution (N : ℝ) (T j) p approx)
  have hT : ∀ j ∈ Finset.range J, 0 < T j := by
    intro j hj
    dsimp [T]
    positivity
  have hweight : ∀ j ∈ Finset.range J, ∀ p ∈ S j,
      (p.1 : ℝ) / T j ≤ (Y : ℝ) / H := by
    intro j hj p hp
    have hHT : H ≤ T j := by
      dsimp [T]
      have hpow : (1 : ℝ) ≤ (2 : ℝ) ^ (j + 1) :=
        one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2)
      calc
        H = H * 1 := by ring
        _ ≤ H * (2 : ℝ) ^ (j + 1) :=
          mul_le_mul_of_nonneg_left hpow hH.le
    exact highBandBandInteriorPairSet_prefactor_le
      N Y U H (T j) hH hHT (Finset.mem_filter.mp hp).1
  have hsubset : ∀ j ∈ Finset.range J,
      S j ⊆ highBandFactorizationPairSet N Y U H := by
    intro j hj p hp
    exact (Finset.mem_filter.mp (Finset.mem_filter.mp hp).1).1
  have hcard : ∀ j ∈ Finset.range J,
      ((S j).card : ℝ) ≤
        ((highBandFactorizationPairSet N Y U H).card : ℝ) := by
    intro j hj
    have hn := Finset.card_le_card (hsubset j hj)
    exact_mod_cast hn
  have hW : 0 ≤ (Y : ℝ) / H := by positivity
  have hbandError :
      ∀ j ∈ Finset.range J,
        |bandError j| ≤
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
    intro j hj
    have hsum :
        (∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
          (∑ p ∈ S j,
            highBandPairKernelApproxContribution (N : ℝ) (T j) p approx) =
          ∑ p ∈ S j,
            (highBandPairKernelContribution (N : ℝ) (T j) p -
              highBandPairKernelApproxContribution (N : ℝ) (T j) p approx) := by
      rw [Finset.sum_sub_distrib]
    calc
      |bandError j|
          = |∑ p ∈ S j,
              (highBandPairKernelContribution (N : ℝ) (T j) p -
                highBandPairKernelApproxContribution (N : ℝ) (T j) p approx)| := by
                  simp only [bandError]
                  rw [hsum]
      _ ≤ ∑ p ∈ S j,
            |highBandPairKernelContribution (N : ℝ) (T j) p -
              highBandPairKernelApproxContribution (N : ℝ) (T j) p approx| :=
        Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _p ∈ S j, ((Y : ℝ) / H) * ε := by
        apply Finset.sum_le_sum
        intro p hp
        exact highBandPairKernelContribution_approx_error
          (N : ℝ) (T j) ((Y : ℝ) / H) ε p approx
          (hT j hj) hW hε (hweight j hj p hp)
          (by
            simpa [T] using hApprox j hj p (Finset.mem_filter.mp hp).1)
      _ ≤ ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
        calc
          _ = ((S j).card : ℝ) * (((Y : ℝ) / H) * ε) := by
            rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ((highBandFactorizationPairSet N Y U H).card : ℝ) *
                (((Y : ℝ) / H) * ε) :=
            mul_le_mul_of_nonneg_right (hcard j hj) (mul_nonneg hW hε)
          _ = ((highBandFactorizationPairSet N Y U H).card : ℝ) *
                ((Y : ℝ) / H) * ε := by ring
  have hsum :
      (∑ j ∈ Finset.range J,
          ∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
        (∑ j ∈ Finset.range J,
          ∑ p ∈ S j,
            highBandPairKernelApproxContribution (N : ℝ) (T j) p approx) =
        ∑ j ∈ Finset.range J, bandError j := by
    simp only [bandError]
    rw [Finset.sum_sub_distrib]
  calc
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ S j, highBandPairKernelContribution (N : ℝ) (T j) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ S j,
          highBandPairKernelApproxContribution (N : ℝ) (T j) p approx)|
      = |∑ j ∈ Finset.range J, bandError j| := by rw [hsum]
    _ ≤ ∑ j ∈ Finset.range J, |bandError j| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ Finset.range J,
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
      apply Finset.sum_le_sum
      intro j hj
      exact hbandError j hj
    _ = (J : ℝ) *
          ((highBandFactorizationPairSet N Y U H).card : ℝ) *
            ((Y : ℝ) / H) * ε := by
      rw [Finset.sum_const, nsmul_eq_mul, Finset.card_range]
      ring

/-- The floor-grid table approximation has a complete dyadic-interior
error bound.  The first term is the mesh error and epsilon is the certified
error of each stored table value. -/
theorem highBandDyadicInteriorPairSet_floorGridTable_error
    (N Y : ℕ) (U H ε : ℝ) (J q : ℕ) (table : ℤ → ℝ)
    (hH : 0 < H) (hq : 0 < q) (hU : 0 ≤ U) (hε : 0 ≤ ε)
    (hTable : ∀ i ∈ highBandKernelFloorGridIndexRange q U,
      |table i - highBandKernel ((i : ℝ) / (q : ℝ))| ≤ ε) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1))
            p (highBandKernelFloorGridTable q table))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * (12 * Real.pi / (q : ℝ) + ε) := by
  apply highBandDyadicInteriorPairSet_approx_error
    N Y U H (12 * Real.pi / (q : ℝ) + ε) J
    (highBandKernelFloorGridTable q table) hH (by positivity)
  intro j hj p hp
  have hfreq := highBandBandInteriorPairSet_frequency_abs_le
    N Y U H (H * (2 : ℝ) ^ (j + 1))
    (by positivity) hU hp
  exact highBandKernelFloorGridTable_error
    q hq U ε table hU hε hTable
    ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
      ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))) hfreq


/-- The floor-grid table error estimate also holds on a restricted
column range. -/
theorem highBandDyadicInteriorPairSet_floorGridTable_error_of_column_lower_bound
    (N Y A : ℕ) (U H ε : ℝ) (J q : ℕ) (table : ℤ → ℝ)
    (hH : 0 < H) (hq : 0 < q) (hU : 0 ≤ U) (hε : 0 ≤ ε)
    (hTable : ∀ i ∈ highBandKernelFloorGridIndexRange q U,
      |table i - highBandKernel ((i : ℝ) / (q : ℝ))| ≤ ε) :
    |(∑ j ∈ Finset.range J,
        ∑ p ∈ ((highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1)),
          highBandPairKernelContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1)) p) -
      (∑ j ∈ Finset.range J,
        ∑ p ∈ ((highBandBandInteriorPairSet N Y U H
            (H * (2 : ℝ) ^ (j + 1))).filter (fun p => A ≤ p.1)),
          highBandPairKernelApproxContribution (N : ℝ)
            (H * (2 : ℝ) ^ (j + 1))
            p (highBandKernelFloorGridTable q table))| ≤
      (J : ℝ) *
        ((highBandFactorizationPairSet N Y U H).card : ℝ) *
          ((Y : ℝ) / H) * (12 * Real.pi / (q : ℝ) + ε) := by
  apply highBandDyadicInteriorPairSet_approx_error_of_column_lower_bound
    N Y A U H (12 * Real.pi / (q : ℝ) + ε) J
    (highBandKernelFloorGridTable q table) hH (by positivity)
  intro j hj p hp
  have hfreq := highBandBandInteriorPairSet_frequency_abs_le
    N Y U H (H * (2 : ℝ) ^ (j + 1))
    (by positivity) hU (Finset.mem_filter.mp hp).1
  exact highBandKernelFloorGridTable_error
    q hq U ε table hU hε hTable
    ((H * (2 : ℝ) ^ (j + 1) / (p.1 : ℝ)) *
      ((N : ℝ) - (p.1 : ℝ) * (p.2 : ℝ))) hfreq

end ThreeTen
end DirichletDivisor
