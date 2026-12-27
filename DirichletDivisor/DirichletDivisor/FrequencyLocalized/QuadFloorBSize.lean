module

public import DirichletDivisor.FrequencyLocalized.QuadPrefixBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size of the η-floor coefficient

If every window has band weight at most `W` the η-floor coefficient of a level telescopes too.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem rSub_mem (u β xa xb : ℝ) (n0 : ℤ) (m : ℕ) (hβ : 0 < β) (hx : xa ≤ xb) :
    xa ≤ rSub u β xa xb n0 m ∧ rSub u β xa xb n0 m ≤ xb := by
  refine ⟨(pClamp_mem u β xa xb n0 _ hx).1.trans (rSub_ge u β xa xb n0 m hβ), ?_⟩
  cases m with
  | zero =>
    have : rSub u β xa xb n0 0 = pClamp u β xa xb n0 0 := by unfold rSub; simp
    rw [this]; exact (pClamp_mem u β xa xb n0 0 hx).2
  | succ m => exact (rSub_le u β xa xb n0 m hβ).trans (pClamp_mem u β xa xb n0 _ hx).2

/-- **η-floor of one level**: telescoping over windows, given a uniform band weight `W`. -/
theorem lvFloorB_le (cj : Bool) (τ : ℝ) (γ : ℂ) (u β K xa xb δ : ℝ) (j : ℕ) (n0 : ℤ) (N : ℕ)
    (hβ : 0 < β) (hK : 0 ≤ K) (hx : xa ≤ xb) (W : ℝ) (hW0 : 0 ≤ W)
    (hW : ∀ i < 20 * N, (∑ k ∈ range ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs), ‖γ * bdLam τ (n0 + ((i / 20 : ℕ) : ℤ)).natAbs k‖) +
        ‖γ‖ * |lvB τ u β xa xb δ n0 i| ≤ W) :
    lvFloorB cj τ γ u β K xa xb δ j n0 N ≤
      K ^ j * K * ((xb - xa) * (2 * Real.pi * (2 * max |xa| |xb|) ^ 2)) * W := by
  unfold lvFloorB
  set X := max |xa| |xb| with hXd
  set C := K ^ j * K * (2 * Real.pi * (2 * X) ^ 2) * W with hC
  have hX0 : 0 ≤ X := le_max_of_le_left (abs_nonneg _)
  have hrb : ∀ m : ℕ, |rSub u β xa xb n0 m| ≤ X := by
    intro m
    obtain ⟨h1, h2⟩ := rSub_mem u β xa xb n0 m hβ hx
    rw [abs_le]
    constructor
    · have := neg_abs_le xa; have := le_max_left |xa| |xb|; linarith
    · have := le_abs_self xb; have := le_max_right |xa| |xb|; linarith
  have hterm : ∀ i ∈ range (20 * N),
      kwinFloorB τ γ K (rSub u β xa xb n0 i) (rSub u β xa xb n0 (i + 1))
        (lvB τ u β xa xb δ n0 i) j (n0 + ((i / 20 : ℕ) : ℤ)).natAbs ≤
      (K ^ j * K * (2 * Real.pi * (2 * X) ^ 2) * W) *
        (rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i) := by
    intro i hi
    have hW' := hW i (Finset.mem_range.1 hi)
    have hm := rSub_mono u β xa xb n0 i hβ
    unfold kwinFloorB
    have hlen : 0 ≤ rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i := by linarith
    have hsq : (|rSub u β xa xb n0 i| + |rSub u β xa xb n0 (i + 1)|) ^ 2 ≤ (2 * X) ^ 2 := by
      have := hrb i; have := hrb (i + 1)
      apply pow_le_pow_left₀ (by positivity); linarith
    have hS : 0 ≤ (∑ k ∈ range ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs), ‖γ * bdLam τ (n0 + ((i / 20 : ℕ) : ℤ)).natAbs k‖) +
        ‖γ‖ * |lvB τ u β xa xb δ n0 i| := by positivity
    have hc : 0 ≤ K ^ j * K := by positivity
    calc K ^ j * K * ((rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i) *
          (2 * Real.pi * (|rSub u β xa xb n0 i| + |rSub u β xa xb n0 (i + 1)|) ^ 2)) *
          ((∑ k ∈ range ((n0 + ((i / 20 : ℕ) : ℤ)).natAbs), ‖γ * bdLam τ (n0 + ((i / 20 : ℕ) : ℤ)).natAbs k‖) +
            ‖γ‖ * |lvB τ u β xa xb δ n0 i|)
        ≤ K ^ j * K * ((rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i) * (2 * Real.pi * (2 * X) ^ 2)) * W := by
          apply mul_le_mul _ hW' hS (by positivity)
          apply mul_le_mul_of_nonneg_left _ hc
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsq (by positivity)) hlen
      _ = _ := by ring
  calc _ ≤ ∑ i ∈ range (20 * N), (K ^ j * K * (2 * Real.pi * (2 * X) ^ 2) * W) *
        (rSub u β xa xb n0 (i + 1) - rSub u β xa xb n0 i) := Finset.sum_le_sum hterm
    _ = (K ^ j * K * (2 * Real.pi * (2 * X) ^ 2) * W) *
        (rSub u β xa xb n0 (20 * N) - rSub u β xa xb n0 0) := by
        rw [← Finset.mul_sum, Finset.sum_range_sub (fun i => rSub u β xa xb n0 i)]
    _ ≤ (K ^ j * K * (2 * Real.pi * (2 * X) ^ 2) * W) * (xb - xa) := by
        have h0 : rSub u β xa xb n0 0 = pClamp u β xa xb n0 0 := by unfold rSub; simp
        have hN : rSub u β xa xb n0 (20 * N) = pClamp u β xa xb n0 N := by
          unfold rSub
          have : 20 * N / 20 = N := by omega
          have h2 : 20 * N % 20 = 0 := by omega
          rw [this, h2]; simp
        rw [h0, hN]
        have a := pClamp_mem u β xa xb n0 0 hx
        have b := pClamp_mem u β xa xb n0 N hx
        have hg : 0 ≤ K ^ j * K * (2 * Real.pi * (2 * X) ^ 2) * W := by positivity
        exact mul_le_mul_of_nonneg_left (by linarith [a.1, b.2]) hg
    _ = _ := by ring

end ThreeTen
end DirichletDivisor
