module

public import DirichletDivisor.ThreeTen.ColumnPoisson

@[expose] public section

set_option linter.style.whitespace false

/-!
# WP-B1 and WP-B2: regroup `oscTrunc` by frequency, then Poisson in each column

`oscTrunc` (`SmoothSBox.lean`) is `-(2π²)⁻¹ Σ_{a ≤ Y} a Σ_{n ≤ M} oscInner(a, n)`.

* **WP-B1** (`oscTrunc_regroup`): swapping the finite sums,
  `oscTrunc = -(2π²)⁻¹ Σ_{n ≤ M} n⁻² Σ_{a ≤ Y} g_n(a)`,
  with the column function `g_n = gcolR` of `ColumnPoisson.lean`. The `n = 0` term is `0`
  because of the outer `1/0² = 0` (not because `g_0` vanishes; `g_0(a) = a` when `r = 0`).
* **WP-B2** (`column_poisson`): for `n ≥ 1`, `Y ≥ 1`, the whole column sum `a ∈ (0, Y]` has the
  Poisson expansion with **half weights at both endpoints**:
  `Σ_{a ≤ Y} g_n(a) − ∫_1^Y g_n − (g_n(1) + g_n(Y))/2 = Σ_k 2∫_1^Y cos(2π(k+1)t) g_n(t) dt`.
* `abs_gcolR_one_le`: the first column is negligible: `|g_n(1)| ≤ (2πnh)^{-r}`.

See `notes/old_notes/3-10_wp_b1_b2_audit.md`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

/-- Pointwise bridge for every frequency (including `n = 0`):
`a · oscInner(a, n) = n⁻² g_n(a)`. -/
theorem osc_term_eq {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (n : ℕ) {a : ℝ} (ha : 0 < a) :
    a * oscInner h r N a n = 1 / (n : ℝ) ^ 2 * gcolR h r N n a := by
  rcases Nat.eq_zero_or_pos n with h0 | hpos
  · subst h0
    simp [oscInner]
  · have hn : 1 ≤ n := hpos
    have hn0 : (0 : ℝ) < n := Nat.cast_pos.mpr hpos
    have hn2 : (n : ℝ) ^ 2 ≠ 0 := pow_ne_zero 2 hn0.ne'
    rw [← oscInner_eq_gcol hh r N hn ha]
    obtain ⟨X, hX⟩ : ∃ X : ℝ, X = oscInner h r N a n := ⟨_, rfl⟩
    rw [← hX]
    rw [show 1 / (n : ℝ) ^ 2 * (a * ((n : ℝ) ^ 2 * X))
        = a * X * ((n : ℝ) ^ 2 * (1 / (n : ℝ) ^ 2)) by ring,
      mul_one_div_cancel hn2, mul_one]

/-- **WP-B1.** `oscTrunc` regrouped by frequency. -/
theorem oscTrunc_regroup {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) (Y M : ℕ) :
    oscTrunc h r N Y M =
      -(1 / (2 * Real.pi ^ 2)) *
        ∑ n ∈ range (M + 1), 1 / (n : ℝ) ^ 2 * ∑ a ∈ Ioc 0 Y, gcolR h r N n a := by
  unfold oscTrunc
  congr 1
  calc ∑ a ∈ Ioc 0 Y, (a : ℝ) * ∑ n ∈ range (M + 1), oscInner h r N a n
      = ∑ a ∈ Ioc 0 Y, ∑ n ∈ range (M + 1), (a : ℝ) * oscInner h r N a n :=
        sum_congr rfl (fun a _ => by rw [mul_sum])
    _ = ∑ n ∈ range (M + 1), ∑ a ∈ Ioc 0 Y, (a : ℝ) * oscInner h r N a n := sum_comm
    _ = ∑ n ∈ range (M + 1), ∑ a ∈ Ioc 0 Y, 1 / (n : ℝ) ^ 2 * gcolR h r N n a := by
        refine sum_congr rfl (fun n _ => sum_congr rfl (fun a ha => ?_))
        have ha' : 0 < a := (mem_Ioc.mp ha).1
        exact osc_term_eq hh r N n (Nat.cast_pos.mpr ha')
    _ = ∑ n ∈ range (M + 1), 1 / (n : ℝ) ^ 2 * ∑ a ∈ Ioc 0 Y, gcolR h r N n a :=
        sum_congr rfl (fun n _ => by rw [mul_sum])

/-- `(0, Y] = {1} ∪ (1, Y]` for the column sum. -/
theorem sum_gcol_split (h : ℝ) (r : ℕ) (N : ℝ) (n Y : ℕ) (hY : 1 ≤ Y) :
    ∑ a ∈ Ioc 0 Y, gcol h r N n a = gcol h r N n 1 + ∑ a ∈ Ioc 1 Y, gcol h r N n a := by
  have hset : Ioc 0 Y = insert 1 (Ioc 1 Y) := by
    ext x
    simp only [mem_Ioc, mem_insert]
    constructor
    · intro hx
      omega
    · intro hx
      omega
  have hnot : (1 : ℕ) ∉ Ioc 1 Y := by simp
  rw [hset, sum_insert hnot, Nat.cast_one]

/-- **WP-B2.** Poisson for the full column `a ∈ (0, Y]`, half weights at `a = 1` and `a = Y`. -/
theorem column_poisson {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n) (Y : ℕ)
    (hY : 1 ≤ Y) :
    HasSum (fun k : ℕ => 2 * ∫ t in (1 : ℝ)..Y, cosW (k + 1) t * gcol h r N n t)
      (∑ a ∈ Ioc 0 Y, gcol h r N n a - (∫ t in (1 : ℝ)..Y, gcol h r N n t)
        - (gcol h r N n 1 + gcol h r N n Y) / 2) := by
  have hp := gcol_poisson hh r N hn 1 Y le_rfl hY
  simp only [Nat.cast_one] at hp
  convert hp using 1
  rw [sum_gcol_split h r N n Y hY]
  ring

/-- The first column is negligible: `|g_n(1)| ≤ (2πnh)^{-r}`. -/
theorem abs_gcolR_one_le {h : ℝ} (hh : 0 < h) (r : ℕ) (N : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    |gcolR h r N n 1| ≤ (1 / (2 * Real.pi * n * h)) ^ r := by
  have hn0 : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hx : 0 < 2 * Real.pi * n * h := by
    have := Real.pi_pos
    positivity
  have hsx : |Real.sin (2 * Real.pi * n * h) / (2 * Real.pi * n * h)|
      ≤ 1 / (2 * Real.pi * n * h) := by
    rw [abs_div, abs_of_pos hx]
    exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) hx.le
  unfold gcolR
  simp only [div_one, one_mul]
  rw [abs_mul, abs_pow]
  calc |Real.cos (2 * Real.pi * n * N)| *
        |Real.sin (2 * Real.pi * n * h) / (2 * Real.pi * n * h)| ^ r
      ≤ 1 * (1 / (2 * Real.pi * n * h)) ^ r :=
        mul_le_mul (Real.abs_cos_le_one _) (pow_le_pow_left₀ (abs_nonneg _) hsx r)
          (by positivity) zero_le_one
    _ = (1 / (2 * Real.pi * n * h)) ^ r := one_mul _

end ThreeTen
end DirichletDivisor
