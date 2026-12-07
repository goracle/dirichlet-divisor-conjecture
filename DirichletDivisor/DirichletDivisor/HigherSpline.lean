module

public import Mathlib

set_option linter.style.whitespace false

@[expose] public section

open Finset

namespace DirichletDivisor

/-! ## Part I. The exact rational higher-order spline

`higherSplineCoeff s j = (-1)^(s-j+1) * C(s,j) * ((s+1)/2 - j/s)`.
The sign is written `(-1)^(s+j+1)` (same parity for `j ≤ s`) so there is no natural
subtraction in the definition. -/

def higherSplineCoeff (s j : ℕ) : ℚ :=
  (-1 : ℚ) ^ (s + j + 1) * (s.choose j : ℚ) * (((s : ℚ) + 1) / 2 - (j : ℚ) / (s : ℚ))

/-- Normalization `s! * h^(s-1)` (only used with `s ≥ 1`). -/
def higherSplineNorm (s h : ℕ) : ℚ := (Nat.factorial s : ℚ) * (h : ℚ) ^ (s - 1)

def higherSpline (s h : ℕ) (u : ℚ) : ℚ :=
  (∑ j ∈ range (s + 1), higherSplineCoeff s j * (max (u + (j : ℚ) * (h : ℚ)) 0) ^ s)
    / higherSplineNorm s h

def higherSplineCorrection (s h : ℕ) (u : ℚ) : ℚ :=
  higherSpline s h u - max u 0

/-- Alternating binomial sum `∑ (-1)^(s-j) C(s,j) j^r`. -/
def altSum (s r : ℕ) : ℚ :=
  ∑ j ∈ range (s + 1), (-1 : ℚ) ^ (s - j) * (s.choose j : ℚ) * (j : ℚ) ^ r

/-! ## Part II. Finite-difference identities -/

theorem altSum_lt (s r : ℕ) (hr : r < s) : altSum s r = 0 := by
  have h1 := fwdDiff_iter_eq_sum_shift (1 : ℚ) (fun x : ℚ => x ^ r) s 0
  have h2 : ((fwdDiff (1 : ℚ))^[s] (fun x : ℚ => x ^ r)) = 0 := fwdDiff_iter_pow_eq_zero_of_lt hr
  rw [h2, Pi.zero_apply] at h1
  unfold altSum
  refine Eq.trans ?_ h1.symm
  refine Finset.sum_congr rfl (fun k _ => ?_)
  simp [zsmul_eq_mul] <;> ring

theorem altSum_self (s : ℕ) : altSum s s = (Nat.factorial s : ℚ) := by
  have h1 := fwdDiff_iter_eq_sum_shift (1 : ℚ) (fun x : ℚ => x ^ s) s 0
  have h2 : ((fwdDiff (1 : ℚ))^[s] (fun x : ℚ => x ^ s)) 0 = (Nat.factorial s : ℚ) := by
    rw [fwdDiff_iter_eq_factorial]
    first | rfl | simp
  rw [h2] at h1
  unfold altSum
  refine Eq.trans ?_ h1.symm
  refine Finset.sum_congr rfl (fun k _ => ?_)
  simp [zsmul_eq_mul] <;> ring

/-- Auxiliary summand for the reflection argument. -/
def altTermShift (s k : ℕ) : ℚ :=
  (-1 : ℚ) ^ (s - k) * (s.choose k : ℚ) * ((k : ℚ) - (s : ℚ) / 2) ^ (s + 1)

theorem altTermShift_reflect (s j : ℕ) (hj : j ≤ s) :
    altTermShift s (s + 1 - 1 - j) = - altTermShift s j := by
  unfold altTermShift
  have e1 : s + 1 - 1 - j = s - j := by omega
  have e2 : s - (s - j) = j := by omega
  rw [e1, e2, Nat.choose_symm hj, Nat.cast_sub hj]
  have e3 : (s : ℚ) - (j : ℚ) - (s : ℚ) / 2 = -((j : ℚ) - (s : ℚ) / 2) := by ring
  rw [e3, neg_pow ((j : ℚ) - (s : ℚ) / 2) (s + 1)]
  have e4 : (-1 : ℚ) ^ s = (-1 : ℚ) ^ j * (-1 : ℚ) ^ (s - j) := by
    rw [← pow_add]
    congr 1
    omega
  have e5 : ((-1 : ℚ) ^ j) * ((-1 : ℚ) ^ j) = 1 := by
    rw [← pow_add, ← two_mul, pow_mul]
    simp
  rw [pow_succ (-1 : ℚ) s, e4]
  linear_combination
    (-(((-1 : ℚ) ^ (s - j)) * (s.choose j : ℚ) * ((j : ℚ) - (s : ℚ) / 2) ^ (s + 1))) * e5

theorem altTermShift_sum_zero (s : ℕ) : ∑ k ∈ range (s + 1), altTermShift s k = 0 := by
  have hrefl := Finset.sum_range_reflect (altTermShift s) (s + 1)
  have hneg : ∑ j ∈ range (s + 1), altTermShift s (s + 1 - 1 - j)
      = - ∑ j ∈ range (s + 1), altTermShift s j := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun j hj => ?_)
    exact altTermShift_reflect s j (Nat.lt_succ_iff.mp (Finset.mem_range.mp hj))
  linarith

theorem altTermShift_expand (s : ℕ) (t : ℚ) :
    ∑ k ∈ range (s + 1), (-1 : ℚ) ^ (s - k) * (s.choose k : ℚ) * ((k : ℚ) - t) ^ (s + 1)
      = ∑ m ∈ range (s + 1 + 1), (-t) ^ (s + 1 - m) * ((s + 1).choose m : ℚ) * altSum s m := by
  have h1 : ∀ k : ℕ, ((k : ℚ) - t) ^ (s + 1)
      = ∑ m ∈ range (s + 1 + 1), (k : ℚ) ^ m * (-t) ^ (s + 1 - m) * ((s + 1).choose m : ℚ) := by
    intro k
    rw [sub_eq_add_neg, add_pow]
  simp_rw [h1, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun m _ => ?_)
  unfold altSum
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  ring

theorem altSum_succ (s : ℕ) :
    altSum s (s + 1) = (Nat.factorial s : ℚ) * ((s : ℚ) * ((s : ℚ) + 1) / 2) := by
  have hE := altTermShift_expand s ((s : ℚ) / 2)
  have hz : ∑ k ∈ range (s + 1),
      (-1 : ℚ) ^ (s - k) * (s.choose k : ℚ) * ((k : ℚ) - (s : ℚ) / 2) ^ (s + 1) = 0 := by
    have := altTermShift_sum_zero s
    unfold altTermShift at this
    exact this
  rw [hz] at hE
  rw [Finset.sum_range_succ, Finset.sum_range_succ] at hE
  have hrest : ∑ m ∈ range s,
      (-((s : ℚ) / 2)) ^ (s + 1 - m) * ((s + 1).choose m : ℚ) * altSum s m = 0 := by
    refine Finset.sum_eq_zero (fun m hm => ?_)
    rw [altSum_lt s m (Finset.mem_range.mp hm), mul_zero]
  have e1 : s + 1 - s = 1 := by omega
  have e2 : s + 1 - (s + 1) = 0 := by omega
  rw [hrest, altSum_self, e1, e2, Nat.choose_succ_self_right, Nat.choose_self] at hE
  push_cast at hE
  linear_combination (-1 : ℚ) * hE

/-- Moments of the coefficients in terms of alternating sums. -/
theorem higherSplineCoeff_moment_eq (s r : ℕ) :
    ∑ j ∈ range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ r
      = -(((s : ℚ) + 1) / 2) * altSum s r + (s : ℚ)⁻¹ * altSum s (r + 1) := by
  unfold altSum
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl (fun j hj => ?_)
  have hjs : j ≤ s := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
  have hsign : (-1 : ℚ) ^ (s + j + 1) = -((-1 : ℚ) ^ (s - j)) := by
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hjs
    have e : j + d - j = d := by omega
    rw [e, show j + d + j + 1 = 2 * j + d + 1 by ring, pow_succ, pow_add, pow_mul]
    simp
  unfold higherSplineCoeff
  rw [hsign, div_eq_mul_inv]
  ring

theorem higherSplineCoeff_moment_lt (s r : ℕ) (hs : 2 ≤ s) (hr : r + 2 ≤ s) :
    ∑ j ∈ range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ r = 0 := by
  rw [higherSplineCoeff_moment_eq, altSum_lt s r (by omega), altSum_lt s (r + 1) (by omega)]
  simp

theorem factorial_cast_pred (s : ℕ) (hs : 1 ≤ s) :
    (Nat.factorial s : ℚ) = (s : ℚ) * (Nat.factorial (s - 1) : ℚ) := by
  have hsub : s - 1 + 1 = s := by omega
  have h0 := Nat.factorial_succ (s - 1)
  rw [hsub] at h0
  exact_mod_cast h0

theorem higherSplineCoeff_moment_pred (s : ℕ) (hs : 1 ≤ s) :
    ∑ j ∈ range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ (s - 1)
      = (Nat.factorial (s - 1) : ℚ) := by
  have hs0 : (s : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hsub : s - 1 + 1 = s := by omega
  have hq := factorial_cast_pred s hs
  have hinv : (s : ℚ)⁻¹ * (s : ℚ) = 1 := inv_mul_cancel₀ hs0
  rw [higherSplineCoeff_moment_eq, altSum_lt s (s - 1) (by omega), hsub, altSum_self]
  linear_combination ((Nat.factorial (s - 1) : ℚ)) * hinv + (s : ℚ)⁻¹ * hq

theorem higherSplineCoeff_moment_self (s : ℕ) (hs : 1 ≤ s) :
    ∑ j ∈ range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ s = 0 := by
  have hs0 : (s : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hinv : (s : ℚ)⁻¹ * (s : ℚ) = 1 := inv_mul_cancel₀ hs0
  rw [higherSplineCoeff_moment_eq, altSum_self, altSum_succ]
  linear_combination ((Nat.factorial s : ℚ) * (((s : ℚ) + 1) / 2)) * hinv

theorem higherSplineCoeff_sum_pow (s h : ℕ) (hs : 1 ≤ s) (u : ℚ) :
    ∑ j ∈ range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ s
      = (Nat.factorial s : ℚ) * (h : ℚ) ^ (s - 1) * u := by
  have hexp : ∀ j : ℕ, (u + (j : ℚ) * (h : ℚ)) ^ s
      = ∑ r ∈ range (s + 1),
          (j : ℚ) ^ r * ((h : ℚ) ^ r * u ^ (s - r) * (s.choose r : ℚ)) := by
    intro j
    rw [show u + (j : ℚ) * (h : ℚ) = (j : ℚ) * (h : ℚ) + u from add_comm _ _, add_pow]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    ring
  have hfac : ∀ (r : ℕ) (K : ℚ),
      ∑ j ∈ range (s + 1), higherSplineCoeff s j * ((j : ℚ) ^ r * K)
        = K * ∑ j ∈ range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ r := by
    intro r K
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => by ring)
  have hrewrite : ∑ j ∈ range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ s
      = ∑ r ∈ range (s + 1), ∑ j ∈ range (s + 1), higherSplineCoeff s j *
          ((j : ℚ) ^ r * ((h : ℚ) ^ r * u ^ (s - r) * (s.choose r : ℚ))) := by
    calc ∑ j ∈ range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ s
        = ∑ j ∈ range (s + 1), ∑ r ∈ range (s + 1), higherSplineCoeff s j *
            ((j : ℚ) ^ r * ((h : ℚ) ^ r * u ^ (s - r) * (s.choose r : ℚ))) := by
          refine Finset.sum_congr rfl (fun j _ => ?_)
          rw [hexp j, Finset.mul_sum]
      _ = _ := Finset.sum_comm
  rw [hrewrite, Finset.sum_eq_single (s - 1)]
  · rw [hfac, higherSplineCoeff_moment_pred s hs]
    have e1 : s - (s - 1) = 1 := by omega
    rw [e1, Nat.choose_symm hs, Nat.choose_one_right, pow_one]
    linear_combination (-((h : ℚ) ^ (s - 1) * u)) * (factorial_cast_pred s hs)
  · intro r hr hne
    have hrs : r ≤ s := Nat.lt_succ_iff.mp (Finset.mem_range.mp hr)
    rw [hfac]
    have hM : ∑ j ∈ range (s + 1), higherSplineCoeff s j * (j : ℚ) ^ r = 0 := by
      rcases Nat.lt_or_ge r (s - 1) with hlt | hge
      · exact higherSplineCoeff_moment_lt s r (by omega) (by omega)
      · have hrs' : r = s := by omega
        rw [hrs']
        exact higherSplineCoeff_moment_self s hs
    rw [hM, mul_zero]
  · intro hn
    exact absurd (Finset.mem_range.mpr (by omega)) hn

/-! ### Reproduction and support -/

theorem higherSplineNorm_ne_zero (s h : ℕ) (hh : 0 < h) : higherSplineNorm s h ≠ 0 := by
  unfold higherSplineNorm
  have h1 : (Nat.factorial s : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero s)
  have h2 : (h : ℚ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  exact mul_ne_zero h1 (pow_ne_zero _ h2)

theorem higherSpline_of_nonneg (s h : ℕ) (hs : 1 ≤ s) (hh : 0 < h) (u : ℚ) (hu : 0 ≤ u) :
    higherSpline s h u = u := by
  unfold higherSpline
  have hsum : ∑ j ∈ range (s + 1), higherSplineCoeff s j * (max (u + (j : ℚ) * (h : ℚ)) 0) ^ s
      = ∑ j ∈ range (s + 1), higherSplineCoeff s j * (u + (j : ℚ) * (h : ℚ)) ^ s := by
    refine Finset.sum_congr rfl (fun j _ => ?_)
    have hnn : 0 ≤ u + (j : ℚ) * (h : ℚ) := by positivity
    rw [max_eq_left hnn]
  rw [hsum, higherSplineCoeff_sum_pow s h hs u, div_eq_iff (higherSplineNorm_ne_zero s h hh)]
  unfold higherSplineNorm
  ring

theorem higherSpline_of_le_neg (s h : ℕ) (hs : 1 ≤ s) (hh : 0 < h) (u : ℚ)
    (hu : u ≤ -((s : ℚ) * (h : ℚ))) : higherSpline s h u = 0 := by
  unfold higherSpline
  have hz : ∑ j ∈ range (s + 1), higherSplineCoeff s j * (max (u + (j : ℚ) * (h : ℚ)) 0) ^ s
      = 0 := by
    refine Finset.sum_eq_zero (fun j hj => ?_)
    have hjs : j ≤ s := Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    have hj' : (j : ℚ) ≤ (s : ℚ) := by exact_mod_cast hjs
    have hmul : (j : ℚ) * (h : ℚ) ≤ (s : ℚ) * (h : ℚ) :=
      mul_le_mul_of_nonneg_right hj' (Nat.cast_nonneg h)
    rw [max_eq_right (by linarith), zero_pow (by omega), mul_zero]
  rw [hz, zero_div]

theorem higherSplineCorrection_of_nonneg (s h : ℕ) (hs : 1 ≤ s) (hh : 0 < h) (u : ℚ)
    (hu : 0 ≤ u) : higherSplineCorrection s h u = 0 := by
  unfold higherSplineCorrection
  rw [higherSpline_of_nonneg s h hs hh u hu, max_eq_left hu, sub_self]

theorem higherSplineCorrection_of_le_neg (s h : ℕ) (hs : 1 ≤ s) (hh : 0 < h) (u : ℚ)
    (hu : u ≤ -((s : ℚ) * (h : ℚ))) : higherSplineCorrection s h u = 0 := by
  unfold higherSplineCorrection
  have hnn : (0 : ℚ) ≤ (s : ℚ) * (h : ℚ) := by positivity
  rw [higherSpline_of_le_neg s h hs hh u hu, max_eq_right (by linarith), sub_self]

/-! ## Part III. Polynomial transition bands -/

/-- Band polynomial `P_j(v) = (1/(s! h^(s-1))) ∑_{ℓ=j+1}^s c_ℓ (ℓh - v)^s`. -/
def higherSplineBand (s h j : ℕ) (v : ℚ) : ℚ :=
  (∑ l ∈ Finset.Ico (j + 1) (s + 1), higherSplineCoeff s l * ((l : ℚ) * (h : ℚ) - v) ^ s)
    / higherSplineNorm s h

theorem higherSpline_neg_eq_band (s h j : ℕ) (hs : 1 ≤ s) (v : ℚ)
    (hv1 : (j : ℚ) * (h : ℚ) < v) (hv2 : v ≤ ((j : ℚ) + 1) * (h : ℚ)) :
    higherSpline s h (-v) = higherSplineBand s h j v := by
  unfold higherSpline higherSplineBand
  congr 1
  have hsub : Finset.Ico (j + 1) (s + 1) ⊆ range (s + 1) := by
    intro l hl
    simp only [Finset.mem_Ico, Finset.mem_range] at hl ⊢
    omega
  have hz : ∀ l ∈ range (s + 1), l ∉ Finset.Ico (j + 1) (s + 1) →
      higherSplineCoeff s l * (max (-v + (l : ℚ) * (h : ℚ)) 0) ^ s = 0 := by
    intro l hl hnot
    have hl1 : l < s + 1 := Finset.mem_range.mp hl
    have hlj : l ≤ j := by
      simp only [Finset.mem_Ico, not_and, not_lt] at hnot
      by_contra hcon
      have hcon' : j + 1 ≤ l := by omega
      have := hnot hcon'
      omega
    have hlj' : (l : ℚ) ≤ (j : ℚ) := by exact_mod_cast hlj
    have hmul : (l : ℚ) * (h : ℚ) ≤ (j : ℚ) * (h : ℚ) :=
      mul_le_mul_of_nonneg_right hlj' (Nat.cast_nonneg h)
    rw [max_eq_right (by linarith), zero_pow (by omega), mul_zero]
  have hmain : ∀ l ∈ Finset.Ico (j + 1) (s + 1),
      higherSplineCoeff s l * (max (-v + (l : ℚ) * (h : ℚ)) 0) ^ s
        = higherSplineCoeff s l * ((l : ℚ) * (h : ℚ) - v) ^ s := by
    intro l hl
    have hl1 : j + 1 ≤ l := (Finset.mem_Ico.mp hl).1
    have hl' : (j : ℚ) + 1 ≤ (l : ℚ) := by exact_mod_cast hl1
    have hmul : ((j : ℚ) + 1) * (h : ℚ) ≤ (l : ℚ) * (h : ℚ) :=
      mul_le_mul_of_nonneg_right hl' (Nat.cast_nonneg h)
    rw [max_eq_left (by linarith), show -v + (l : ℚ) * (h : ℚ) = (l : ℚ) * (h : ℚ) - v by ring]
  calc ∑ j_1 ∈ range (s + 1), higherSplineCoeff s j_1 * (max (-v + (j_1 : ℚ) * (h : ℚ)) 0) ^ s
      = ∑ l ∈ Finset.Ico (j + 1) (s + 1),
          higherSplineCoeff s l * (max (-v + (l : ℚ) * (h : ℚ)) 0) ^ s :=
        (Finset.sum_subset hsub hz).symm
    _ = ∑ l ∈ Finset.Ico (j + 1) (s + 1), higherSplineCoeff s l * ((l : ℚ) * (h : ℚ) - v) ^ s :=
        Finset.sum_congr rfl hmain

/-! ### Band index: exactly one `j` with `j h < v ≤ (j+1) h` for integer `v ≥ 1` -/

theorem band_index_le (h j₁ j₂ v : ℕ) (ha : j₁ * h < v) (hb : v ≤ (j₂ + 1) * h) : j₁ ≤ j₂ := by
  by_contra hcon
  push Not at hcon
  have hmul : (j₂ + 1) * h ≤ j₁ * h := Nat.mul_le_mul_right h hcon
  linarith

theorem band_index_unique (h j₁ j₂ v : ℕ) (ha₁ : j₁ * h < v) (hb₁ : v ≤ (j₁ + 1) * h)
    (ha₂ : j₂ * h < v) (hb₂ : v ≤ (j₂ + 1) * h) : j₁ = j₂ :=
  le_antisymm (band_index_le h j₁ j₂ v ha₁ hb₂) (band_index_le h j₂ j₁ v ha₂ hb₁)

theorem band_index_exists (h v : ℕ) (hh : 0 < h) (hv : 1 ≤ v) :
    ∃ j : ℕ, j * h < v ∧ v ≤ (j + 1) * h := by
  refine ⟨(v - 1) / h, ?_, ?_⟩
  · have h1 := Nat.div_add_mod (v - 1) h
    have h2 := Nat.mod_lt (v - 1) hh
    have h4 : (v - 1) / h * h ≤ v - 1 := Nat.div_mul_le_self _ _
    omega
  · have h1 := Nat.div_add_mod (v - 1) h
    have h2 := Nat.mod_lt (v - 1) hh
    have h3 : v - 1 + 1 = v := by omega
    nlinarith

theorem band_index_existsUnique (h v : ℕ) (hh : 0 < h) (hv : 1 ≤ v) :
    ∃! j : ℕ, j * h < v ∧ v ≤ (j + 1) * h := by
  obtain ⟨j, hj⟩ := band_index_exists h v hh hv
  refine ⟨j, hj, fun y hy => ?_⟩
  exact band_index_unique h y j v hy.1 hy.2 hj.1 hj.2

end DirichletDivisor
