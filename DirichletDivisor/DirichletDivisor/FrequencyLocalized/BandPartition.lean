module

public import DirichletDivisor.FsDecay

@[expose] public section

set_option linter.style.whitespace false

open MeasureTheory

namespace DirichletDivisor
namespace ThreeTen

/-! # Smooth dyadic partition of unity (algebraic layer)

`thetaCut v = ∫_{2v-3}^{1} η` is a smooth-step cutoff: `1` for `v ≤ 1`, `0` for `v ≥ 2`,
non-increasing in between.  With `ψ(v) = Θ(v/2) − Θ(v)`, supported in `[1,4]`, the dyadic family
`ψ(t/(H 2^j))` telescopes: `∑_{j<J} ψ(t/(H 2^j)) = 1 − Θ(t/H)` once `t ≤ H 2^J`.
So `1 = Θ(t/H) + ∑_j ψ(t/(H 2^j))`: the middle regime carries the weight `Θ(h/H)` and the
high regime is the sum of dyadic bands. -/

noncomputable def thetaCut (v : ℝ) : ℝ := ∫ t in (2 * v - 3)..1, eta t

theorem eta_intervalIntegrable (a b : ℝ) : IntervalIntegrable eta MeasureTheory.volume a b :=
  eta_continuous.intervalIntegrable a b

theorem thetaCut_antitone : Antitone thetaCut := by
  intro v w hvw
  unfold thetaCut
  have hab : 2 * v - 3 ≤ 2 * w - 3 := by linarith
  have h := intervalIntegral.integral_add_adjacent_intervals
    (eta_intervalIntegrable (2 * v - 3) (2 * w - 3)) (eta_intervalIntegrable (2 * w - 3) 1)
  have hnn : 0 ≤ ∫ t in (2 * v - 3)..(2 * w - 3), eta t :=
    intervalIntegral.integral_nonneg hab (fun t _ => eta_nonneg t)
  linarith

theorem thetaCut_eq_one (v : ℝ) (hv : v ≤ 1) : thetaCut v = 1 := by
  unfold thetaCut
  have h := intervalIntegral.integral_add_adjacent_intervals
    (eta_intervalIntegrable (2 * v - 3) (-1)) (eta_intervalIntegrable (-1) 1)
  have hz : ∫ t in (2 * v - 3)..(-1), eta t = 0 := by
    have : ∫ t in (2 * v - 3)..(-1), eta t = ∫ t in (2 * v - 3)..(-1), (0 : ℝ) := by
      apply intervalIntegral.integral_congr
      intro t ht
      have hle : 2 * v - 3 ≤ -1 := by linarith
      rw [Set.uIcc_of_le hle] at ht
      exact eta_eq_zero t (by rw [abs_of_nonpos (by linarith [ht.2])]; linarith [ht.2])
    rw [this]
    simp
  rw [← h, hz, eta_integral]
  ring

theorem thetaCut_eq_zero (v : ℝ) (hv : 2 ≤ v) : thetaCut v = 0 := by
  unfold thetaCut
  rw [intervalIntegral.integral_symm]
  have hz : ∫ t in (1 : ℝ)..(2 * v - 3), eta t = 0 := by
    have : ∫ t in (1 : ℝ)..(2 * v - 3), eta t = ∫ t in (1 : ℝ)..(2 * v - 3), (0 : ℝ) := by
      apply intervalIntegral.integral_congr
      intro t ht
      have hle : (1 : ℝ) ≤ 2 * v - 3 := by linarith
      rw [Set.uIcc_of_le hle] at ht
      exact eta_eq_zero t (by rw [abs_of_nonneg (by linarith [ht.1])]; linarith [ht.1])
    rw [this]
    simp
  rw [hz]
  simp

theorem thetaCut_nonneg (v : ℝ) : 0 ≤ thetaCut v := by
  rcases le_total v 2 with h | h
  · have := thetaCut_antitone h
    rw [thetaCut_eq_zero 2 le_rfl] at this
    exact this
  · rw [thetaCut_eq_zero v h]

theorem thetaCut_le_one (v : ℝ) : thetaCut v ≤ 1 := by
  rcases le_total v 1 with h | h
  · rw [thetaCut_eq_one v h]
  · have := thetaCut_antitone h
    rw [thetaCut_eq_one 1 le_rfl] at this
    exact this

/-- The dyadic bump `ψ(v) = Θ(v/2) − Θ(v)`. -/
noncomputable def thetaBand (v : ℝ) : ℝ := thetaCut (v / 2) - thetaCut v

theorem thetaBand_nonneg (v : ℝ) (hv : 0 ≤ v) : 0 ≤ thetaBand v := by
  unfold thetaBand
  have := thetaCut_antitone (show v / 2 ≤ v by linarith)
  linarith

theorem thetaBand_le_one (v : ℝ) (hv : 0 ≤ v) : thetaBand v ≤ 1 := by
  unfold thetaBand
  have h1 := thetaCut_le_one (v / 2)
  have h2 := thetaCut_nonneg v
  linarith

theorem thetaBand_zero_of_le (v : ℝ) (hv : v ≤ 1) : thetaBand v = 0 := by
  unfold thetaBand
  rw [thetaCut_eq_one v hv, thetaCut_eq_one (v / 2) (by linarith)]
  ring

theorem thetaBand_zero_of_ge (v : ℝ) (hv : 4 ≤ v) : thetaBand v = 0 := by
  unfold thetaBand
  rw [thetaCut_eq_zero v (by linarith), thetaCut_eq_zero (v / 2) (by linarith)]
  ring

/-- Telescoping partition of unity: `∑_{j<J} ψ(t/(H 2^j)) = 1 − Θ(t/H)` once `t ≤ H 2^J`. -/
theorem thetaBand_partition (t H : ℝ) (hH : 0 < H) (J : ℕ) (hJ : t ≤ H * 2 ^ J) :
    ∑ j ∈ Finset.range J, thetaBand (t / (H * 2 ^ j)) = 1 - thetaCut (t / H) := by
  have hstep : ∀ j : ℕ, thetaBand (t / (H * 2 ^ j)) =
      thetaCut (t / (H * 2 ^ (j + 1))) - thetaCut (t / (H * 2 ^ j)) := by
    intro j
    unfold thetaBand
    have : t / (H * 2 ^ j) / 2 = t / (H * 2 ^ (j + 1)) := by
      rw [pow_succ]
      field_simp
    rw [this]
  have hsum := Finset.sum_range_sub (fun j : ℕ => thetaCut (t / (H * 2 ^ j))) J
  have hJone : thetaCut (t / (H * 2 ^ J)) = 1 := by
    apply thetaCut_eq_one
    rw [div_le_one (by positivity)]
    exact hJ
  calc ∑ j ∈ Finset.range J, thetaBand (t / (H * 2 ^ j))
      = ∑ j ∈ Finset.range J,
          (thetaCut (t / (H * 2 ^ (j + 1))) - thetaCut (t / (H * 2 ^ j))) :=
        Finset.sum_congr rfl (fun j _ => hstep j)
    _ = thetaCut (t / (H * 2 ^ J)) - thetaCut (t / (H * 2 ^ 0)) := hsum
    _ = 1 - thetaCut (t / H) := by
        rw [hJone]
        simp


/-! ## Active high-frequency partition on the Gevrey support [2/3, 2]

The raw compact bump used by the first kernel prototype is not itself a dyadic
partition of unity. The active band cutoff is instead a difference of two
rescaled smooth steps. Its support is exactly [2/3, 2], and its dyadic dilates
telescope without a log-periodic normalization.
-/

/-- Smooth step with transition interval [2/3, 1]. -/
noncomputable def highThetaCut (v : ℝ) : ℝ := thetaCut (3 * v - 1)

theorem highThetaCut_eq_one (v : ℝ) (hv : v ≤ 2 / 3) : highThetaCut v = 1 := by
  unfold highThetaCut
  apply thetaCut_eq_one
  linarith

theorem highThetaCut_eq_zero (v : ℝ) (hv : 1 ≤ v) : highThetaCut v = 0 := by
  unfold highThetaCut
  apply thetaCut_eq_zero
  linarith

/-- Active dyadic Gevrey band: Θ(v/2) - Θ(v), supported on [2/3, 2].
The composition form makes the chain-rule structure explicit. -/
noncomputable def highThetaBand : ℝ → ℝ :=
  (highThetaCut ∘ (fun x : ℝ => x / 2)) - highThetaCut

theorem highThetaBand_nonneg (v : ℝ) (hv : 0 ≤ v) : 0 ≤ highThetaBand v := by
  unfold highThetaBand highThetaCut
  have harg : 3 * (v / 2) - 1 ≤ 3 * v - 1 := by linarith
  exact sub_nonneg.mpr (thetaCut_antitone harg)

theorem highThetaBand_zero_of_le (v : ℝ) (hv : v ≤ 2 / 3) :
    highThetaBand v = 0 := by
  change highThetaCut (v / 2) - highThetaCut v = 0
  rw [highThetaCut_eq_one v hv,
    highThetaCut_eq_one (v / 2) (by linarith)]
  ring

theorem highThetaBand_zero_of_ge (v : ℝ) (hv : 2 ≤ v) :
    highThetaBand v = 0 := by
  change highThetaCut (v / 2) - highThetaCut v = 0
  rw [highThetaCut_eq_zero (v / 2) (by linarith),
    highThetaCut_eq_zero v (by linarith)]
  ring

/-- Exact telescoping of the active high bands. For t ≤ H 2^J,
the first omitted band is already in the unit plateau, so the first J
bands sum to 1 - Θ(t/(2H)). -/
theorem highThetaBand_partition (t H : ℝ) (hH : 0 < H) (J : ℕ)
    (hJ : t ≤ H * 2 ^ J) :
    ∑ j ∈ Finset.range J, highThetaBand (t / (H * 2 ^ (j + 1))) =
      1 - highThetaCut (t / (2 * H)) := by
  have hstep : ∀ j : ℕ, highThetaBand (t / (H * 2 ^ (j + 1))) =
      highThetaCut (t / (H * 2 ^ (j + 2))) -
        highThetaCut (t / (H * 2 ^ (j + 1))) := by
    intro j
    have hdenom : (t / (H * 2 ^ (j + 1))) / 2 =
        t / (H * 2 ^ (j + 2)) := by
      rw [div_div]
      congr 1
      rw [pow_succ]
      ring
    change highThetaCut ((t / (H * 2 ^ (j + 1))) / 2) -
        highThetaCut (t / (H * 2 ^ (j + 1))) =
      highThetaCut (t / (H * 2 ^ (j + 2))) -
        highThetaCut (t / (H * 2 ^ (j + 1)))
    rw [hdenom]
  have hsum := Finset.sum_range_sub
    (fun j : ℕ => highThetaCut (t / (H * 2 ^ (j + 1)))) J
  have hJone : highThetaCut (t / (H * 2 ^ (J + 1))) = 1 := by
    apply highThetaCut_eq_one
    rw [div_le_iff₀ (by positivity : 0 < H * 2 ^ (J + 1))]
    have hpow : (2 : ℝ) ^ (J + 1) = 2 ^ J * 2 := by
      rw [pow_succ]
    rw [hpow]
    calc
      t ≤ H * 2 ^ J := hJ
      _ ≤ (2 / 3 : ℝ) * (H * (2 ^ J * 2)) := by
        have hp : 0 < (2 : ℝ) ^ J := by positivity
        have hh : 0 ≤ H * 2 ^ J := (mul_pos hH hp).le
        nlinarith
  calc
    ∑ j ∈ Finset.range J, highThetaBand (t / (H * 2 ^ (j + 1)))
        = ∑ j ∈ Finset.range J,
            (highThetaCut (t / (H * 2 ^ (j + 2))) -
              highThetaCut (t / (H * 2 ^ (j + 1)))) :=
          Finset.sum_congr rfl (fun j _ => hstep j)
    _ = highThetaCut (t / (H * 2 ^ (J + 1))) -
          highThetaCut (t / (H * 2 ^ (0 + 1))) := hsum
    _ = 1 - highThetaCut (t / (2 * H)) := by
      rw [hJone]
      have hbase : H * (2 : ℝ) ^ (0 + 1) = 2 * H := by
        simp only [Nat.zero_add, pow_one]
        ring
      rw [hbase]


/-- Exact finite partition of unity for the high-frequency transition:
the residual middle cutoff plus the active bands at Tⱼ=H·2^(j+1)
equals one. -/
theorem highBand_transition_plus_bands_eq_one
    (t H : ℝ) (hH : 0 < H) (J : ℕ)
    (hJ : t ≤ H * 2 ^ J) :
    highThetaCut (t / (2 * H)) +
      ∑ j ∈ Finset.range J,
        highThetaBand (t / (H * 2 ^ (j + 1))) = 1 := by
  rw [highThetaBand_partition t H hH J hJ]
  ring

/-- Above 2H the middle cutoff vanishes, so the finite active high bands
alone form an exact partition of unity. -/
theorem highBand_bands_eq_one_of_ge_twoH
    (t H : ℝ) (hH : 0 < H) (J : ℕ)
    (h2H : 2 * H ≤ t) (hJ : t ≤ H * 2 ^ J) :
    ∑ j ∈ Finset.range J,
      highThetaBand (t / (H * 2 ^ (j + 1))) = 1 := by
  have hcut : highThetaCut (t / (2 * H)) = 0 := by
    apply highThetaCut_eq_zero
    exact (le_div_iff₀ (by positivity : 0 < 2 * H)).2 (by simpa using h2H)
  have hpart := highBand_transition_plus_bands_eq_one t H hH J hJ
  rw [hcut] at hpart
  simpa using hpart


end ThreeTen
end DirichletDivisor
