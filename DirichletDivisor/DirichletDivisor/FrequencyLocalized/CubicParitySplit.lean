module

public import DirichletDivisor.FrequencyLocalized.CubicHalfRecombine

@[expose] public section

set_option linter.style.whitespace false

/-!
# Even/odd splitting of weighted cubic exponential sums (Hiary Phase I skeleton, WP C2)

`cubicSumW n j a b c = ∑_{k<n} k^j e(a k + b k² + c k³)` (real coefficients).  Splitting the index
into even and odd `k` gives the exact identity

  `cubicSumW K j a b c = 2^j · cubicSumW ⌈K/2⌉ j (2a) (4b) (8c)
      + e(a+b+c) · ∑_{i≤j} C(j,i) 2^i · cubicSumW ⌊K/2⌋ i (2a+4b+6c) (4b+12c) (8c)`.

The cubic coefficient is multiplied by 8 and the length is halved, which is the iteration
`c_m = 8^m c₀`, `N_m = K/2^m` of Hiary's Phase I.  Everything here is exact algebra.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `∑_{k<n} k^j e(a k + b k² + c k³)`. -/
noncomputable def cubicSumW (n j : ℕ) (a b c : ℝ) : ℂ :=
  ∑ k ∈ Finset.range n, ((k : ℕ) : ℂ) ^ j *
    unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)

theorem sum_range_two_mul_even_odd (f : ℕ → ℂ) (m : ℕ) :
    ∑ k ∈ Finset.range (2 * m), f k =
      ∑ k ∈ Finset.range m, f (2 * k) + ∑ k ∈ Finset.range m, f (2 * k + 1) := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [show 2 * (m + 1) = 2 * m + 1 + 1 by ring]
    simp only [Finset.sum_range_succ]
    rw [ih]
    ring

/-- Split a sum over `range K` into even and odd indices. -/
theorem sum_range_even_odd (f : ℕ → ℂ) (K : ℕ) :
    ∑ k ∈ Finset.range K, f k =
      ∑ k ∈ Finset.range ((K + 1) / 2), f (2 * k) +
        ∑ k ∈ Finset.range (K / 2), f (2 * k + 1) := by
  obtain ⟨m, rfl | rfl⟩ := Nat.even_or_odd' K
  · have h1 : (2 * m + 1) / 2 = m := by omega
    have h2 : (2 * m) / 2 = m := by omega
    rw [h1, h2]
    exact sum_range_two_mul_even_odd f m
  · have h1 : (2 * m + 1 + 1) / 2 = m + 1 := by omega
    have h2 : (2 * m + 1) / 2 = m := by omega
    rw [h1, h2]
    simp only [Finset.sum_range_succ]
    rw [sum_range_two_mul_even_odd f m]
    ring

theorem cubicSumW_even_part (n j : ℕ) (a b c : ℝ) :
    ∑ k ∈ Finset.range n, ((2 * k : ℕ) : ℂ) ^ j *
        unitPhase (a * ((2 * k : ℕ) : ℝ) + b * ((2 * k : ℕ) : ℝ) ^ 2 +
          c * ((2 * k : ℕ) : ℝ) ^ 3) =
      2 ^ j * cubicSumW n j (2 * a) (4 * b) (8 * c) := by
  unfold cubicSumW
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  have e : unitPhase (a * ((2 * k : ℕ) : ℝ) + b * ((2 * k : ℕ) : ℝ) ^ 2 +
      c * ((2 * k : ℕ) : ℝ) ^ 3) =
      unitPhase (2 * a * (k : ℝ) + 4 * b * (k : ℝ) ^ 2 + 8 * c * (k : ℝ) ^ 3) := by
    congr 1
    push_cast
    ring
  rw [e]
  push_cast
  ring

theorem cubicSumW_odd_phase (k : ℕ) (a b c : ℝ) :
    unitPhase (a * ((2 * k + 1 : ℕ) : ℝ) + b * ((2 * k + 1 : ℕ) : ℝ) ^ 2 +
        c * ((2 * k + 1 : ℕ) : ℝ) ^ 3) =
      unitPhase (a + b + c) *
        unitPhase ((2 * a + 4 * b + 6 * c) * (k : ℝ) + (4 * b + 12 * c) * (k : ℝ) ^ 2 +
          (8 * c) * (k : ℝ) ^ 3) := by
  rw [← unitPhase_add]
  congr 1
  push_cast
  ring

theorem cubicSumW_odd_part (n j : ℕ) (a b c : ℝ) :
    ∑ k ∈ Finset.range n, ((2 * k + 1 : ℕ) : ℂ) ^ j *
        unitPhase (a * ((2 * k + 1 : ℕ) : ℝ) + b * ((2 * k + 1 : ℕ) : ℝ) ^ 2 +
          c * ((2 * k + 1 : ℕ) : ℝ) ^ 3) =
      unitPhase (a + b + c) * ∑ i ∈ Finset.range (j + 1), ((j.choose i : ℕ) : ℂ) * 2 ^ i *
        cubicSumW n i (2 * a + 4 * b + 6 * c) (4 * b + 12 * c) (8 * c) := by
  unfold cubicSumW
  have term : ∀ k : ℕ, ((2 * k + 1 : ℕ) : ℂ) ^ j *
        unitPhase (a * ((2 * k + 1 : ℕ) : ℝ) + b * ((2 * k + 1 : ℕ) : ℝ) ^ 2 +
          c * ((2 * k + 1 : ℕ) : ℝ) ^ 3) =
      ∑ i ∈ Finset.range (j + 1), unitPhase (a + b + c) *
        (((j.choose i : ℕ) : ℂ) * 2 ^ i * (((k : ℕ) : ℂ) ^ i *
          unitPhase ((2 * a + 4 * b + 6 * c) * (k : ℝ) + (4 * b + 12 * c) * (k : ℝ) ^ 2 +
            (8 * c) * (k : ℝ) ^ 3))) := by
    intro k
    rw [cubicSumW_odd_phase]
    have hc : ((2 * k + 1 : ℕ) : ℂ) = 2 * ((k : ℕ) : ℂ) + 1 := by push_cast; ring
    rw [hc, add_pow, Finset.sum_mul]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [one_pow, mul_pow]
    ring
  rw [Finset.sum_congr rfl (fun k _ => term k), Finset.sum_comm]
  simp only [Finset.mul_sum]

/-- **Exact even/odd split of a weighted cubic sum.** -/
theorem cubicSumW_even_odd (K j : ℕ) (a b c : ℝ) :
    cubicSumW K j a b c =
      2 ^ j * cubicSumW ((K + 1) / 2) j (2 * a) (4 * b) (8 * c) +
        unitPhase (a + b + c) * ∑ i ∈ Finset.range (j + 1),
          ((j.choose i : ℕ) : ℂ) * 2 ^ i *
            cubicSumW (K / 2) i (2 * a + 4 * b + 6 * c) (4 * b + 12 * c) (8 * c) := by
  have h := sum_range_even_odd
    (fun k : ℕ => ((k : ℕ) : ℂ) ^ j * unitPhase (a * (k : ℝ) + b * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) K
  have e := cubicSumW_even_part ((K + 1) / 2) j a b c
  have o := cubicSumW_odd_part (K / 2) j a b c
  rw [← e, ← o]
  exact h

/-- **Head/tail splitting of a cubic sum** (the arbitrary-length reduction for Phase I): the tail
of length `m` after a head of length `n` is again a family of cubic sums, with shifted
coefficients `(a + 2bn + 3cn², b + 3cn, c)` and binomial weights. -/
theorem cubicSumW_add (n m j : ℕ) (a b c : ℝ) :
    cubicSumW (n + m) j a b c = cubicSumW n j a b c +
      unitPhase (a * (n : ℝ) + b * (n : ℝ) ^ 2 + c * (n : ℝ) ^ 3) *
        ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((n : ℂ) ^ (j - i)) *
          cubicSumW m i (a + 2 * b * n + 3 * c * n ^ 2) (b + 3 * c * n) c := by
  unfold cubicSumW
  rw [Finset.sum_range_add]
  congr 1
  have hk : ∀ k : ℕ, ((n + k : ℕ) : ℂ) ^ j *
      unitPhase (a * ((n + k : ℕ) : ℝ) + b * ((n + k : ℕ) : ℝ) ^ 2 + c * ((n + k : ℕ) : ℝ) ^ 3) =
      unitPhase (a * (n : ℝ) + b * (n : ℝ) ^ 2 + c * (n : ℝ) ^ 3) *
        ∑ i ∈ Finset.range (j + 1), (j.choose i : ℂ) * ((n : ℂ) ^ (j - i)) *
          (((k : ℕ) : ℂ) ^ i * unitPhase ((a + 2 * b * n + 3 * c * n ^ 2) * (k : ℝ) +
            (b + 3 * c * n) * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3)) := by
    intro k
    have hph : unitPhase (a * ((n + k : ℕ) : ℝ) + b * ((n + k : ℕ) : ℝ) ^ 2 + c * ((n + k : ℕ) : ℝ) ^ 3) =
        unitPhase (a * (n : ℝ) + b * (n : ℝ) ^ 2 + c * (n : ℝ) ^ 3) *
          unitPhase ((a + 2 * b * n + 3 * c * n ^ 2) * (k : ℝ) +
            (b + 3 * c * n) * (k : ℝ) ^ 2 + c * (k : ℝ) ^ 3) := by
      rw [← unitPhase_add]; congr 1; push_cast; ring
    have hpow : ((n + k : ℕ) : ℂ) ^ j = ∑ i ∈ Finset.range (j + 1),
        (j.choose i : ℂ) * ((n : ℂ) ^ (j - i)) * ((k : ℂ) ^ i) := by
      push_cast
      rw [add_comm, add_pow]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      ring
    rw [hph, hpow, Finset.sum_mul, Finset.mul_sum]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    ring
  rw [Finset.sum_congr rfl (fun k _ => hk k), ← Finset.mul_sum, Finset.sum_comm]
  congr 1
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← Finset.mul_sum]

end ThreeTen
end DirichletDivisor
