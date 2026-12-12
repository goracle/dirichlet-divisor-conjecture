module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

/-!
# Dyadic frequency bands above the table cutoff

Bookkeeping for the harmonics `H < n ≤ M` that the column table does not
handle.  Everything here is finite combinatorics and a geometric sum; the
analytic per-band Poisson/Gevrey identity is *not* proved here.

* `frequency_band_decomposition`: exact splitting of any sum over
  `n ∈ (H, M]` into the dyadic bands `(H 2^j, H 2^{j+1}] ∩ (H, M]`,
  `j ≤ log₂ M`.
* `frequency_band_bounds`: every `n` in band `j` satisfies
  `H 2^j < n ≤ H 2^{j+1}`.
* `geometric_band_width_le`: the position widths `Y / (H 2^j)` of the bands
  sum to at most `2Y/H`, so the widest band (`j = 0`) dominates and no
  logarithmic factor is paid for the number of bands.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Telescoping of consecutive half-open integer intervals. -/
theorem sum_Ioc_band_telescope {M : Type*} [AddCommMonoid M]
    (a : ℕ → ℕ) (ha : Monotone a) (f : ℕ → M) (J : ℕ) :
    ∑ j ∈ Finset.range J, ∑ n ∈ Finset.Ioc (a j) (a (j + 1)), f n =
      ∑ n ∈ Finset.Ioc (a 0) (a J), f n := by
  induction J with
  | zero => simp
  | succ J ih =>
    rw [Finset.sum_range_succ, ih]
    exact Finset.sum_Ioc_consecutive f (ha (Nat.zero_le J))
      (ha (Nat.le_succ J))

/-- Band edges `min M (H 2^j)`. -/
def frequencyBandEdge (H M j : ℕ) : ℕ := min M (H * 2 ^ j)

theorem frequencyBandEdge_mono (H M : ℕ) :
    Monotone (frequencyBandEdge H M) := by
  intro i j hij
  unfold frequencyBandEdge
  exact min_le_min le_rfl
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by norm_num) hij))

/-- Exact dyadic decomposition of a sum over `H < n ≤ M`. -/
theorem frequency_band_decomposition {A : Type*} [AddCommMonoid A]
    (H M : ℕ) (hH : 1 ≤ H) (hHM : H ≤ M) (f : ℕ → A) :
    ∑ n ∈ Finset.Ioc H M, f n =
      ∑ j ∈ Finset.range (Nat.log 2 M + 1),
        ∑ n ∈ Finset.Ioc (frequencyBandEdge H M j)
          (frequencyBandEdge H M (j + 1)), f n := by
  have h0 : frequencyBandEdge H M 0 = H := by
    simp [frequencyBandEdge, min_eq_right hHM]
  have hJ : frequencyBandEdge H M (Nat.log 2 M + 1) = M := by
    unfold frequencyBandEdge
    apply min_eq_left
    have h1 : M < 2 ^ (Nat.log 2 M + 1) :=
      Nat.lt_pow_succ_log_self (by norm_num) M
    calc
      M ≤ 2 ^ (Nat.log 2 M + 1) := h1.le
      _ = 1 * 2 ^ (Nat.log 2 M + 1) := (one_mul _).symm
      _ ≤ H * 2 ^ (Nat.log 2 M + 1) := Nat.mul_le_mul_right _ hH
  rw [sum_Ioc_band_telescope _ (frequencyBandEdge_mono H M) f, h0, hJ]

/-- Every frequency in band `j` lies in `(H 2^j, H 2^{j+1}]`. -/
theorem frequency_band_bounds {H M j n : ℕ}
    (hn : n ∈ Finset.Ioc (frequencyBandEdge H M j)
      (frequencyBandEdge H M (j + 1))) :
    H * 2 ^ j < n ∧ n ≤ H * 2 ^ (j + 1) := by
  obtain ⟨h1, h2⟩ := Finset.mem_Ioc.1 hn
  unfold frequencyBandEdge at h1 h2
  have hnM : n ≤ M := h2.trans (min_le_left _ _)
  refine ⟨?_, h2.trans (min_le_right _ _)⟩
  by_contra hc
  push Not at hc
  exact absurd h1 (not_lt.2 (le_min hnM hc))

/-- The geometric sum `∑_{j<J} (1/2)^j = 2 - 2 (1/2)^J`. -/
theorem sum_half_pow_eq (J : ℕ) :
    ∑ j ∈ Finset.range J, ((1 : ℝ) / 2) ^ j = 2 - 2 * ((1 : ℝ) / 2) ^ J := by
  induction J with
  | zero => norm_num
  | succ J ih =>
    rw [Finset.sum_range_succ, ih, pow_succ]
    ring

/-- The position widths `Y / (H 2^j)` of the dyadic bands sum to at most
`2Y/H`. -/
theorem geometric_band_width_le (Y H : ℝ) (hH : 0 < H) (hY : 0 ≤ Y)
    (J : ℕ) :
    ∑ j ∈ Finset.range J, Y / (H * 2 ^ j) ≤ 2 * Y / H := by
  have hH0 : H ≠ 0 := hH.ne'
  have hterm : ∀ j : ℕ, Y / (H * 2 ^ j) = (Y / H) * ((1 : ℝ) / 2) ^ j := by
    intro j
    rw [div_pow, one_pow]
    field_simp
  calc
    ∑ j ∈ Finset.range J, Y / (H * 2 ^ j)
        = ∑ j ∈ Finset.range J, (Y / H) * ((1 : ℝ) / 2) ^ j :=
      Finset.sum_congr rfl (fun j _ => hterm j)
    _ = (Y / H) * ∑ j ∈ Finset.range J, ((1 : ℝ) / 2) ^ j := by
      rw [Finset.mul_sum]
    _ = (Y / H) * (2 - 2 * ((1 : ℝ) / 2) ^ J) := by rw [sum_half_pow_eq]
    _ ≤ (Y / H) * 2 := by
      apply mul_le_mul_of_nonneg_left _ (div_nonneg hY hH.le)
      have : 0 ≤ 2 * ((1 : ℝ) / 2) ^ J := by positivity
      linarith
    _ = 2 * Y / H := by ring

end ThreeTen
end DirichletDivisor
