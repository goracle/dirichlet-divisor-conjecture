import Mathlib

/-!
# Rationals of bounded height
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `x = a/d` with `|a| ≤ 2^h` and `0 < d ≤ 2^h`. -/
def RatH (h : ℕ) (x : ℝ) : Prop :=
  ∃ (a : ℤ) (d : ℕ), 0 < d ∧ x = (a : ℝ) / d ∧ a.natAbs ≤ 2 ^ h ∧ d ≤ 2 ^ h

theorem RatH.mono {h h' : ℕ} {x : ℝ} (hx : RatH h x) (hh : h ≤ h') : RatH h' x := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  exact ⟨a, d, hd, e, ha.trans (Nat.pow_le_pow_right (by norm_num) hh),
    hdd.trans (Nat.pow_le_pow_right (by norm_num) hh)⟩

theorem RatH.neg {h : ℕ} {x : ℝ} (hx : RatH h x) : RatH h (-x) := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  exact ⟨-a, d, hd, by rw [e]; push_cast; ring, by simpa using ha, hdd⟩

theorem RatH.mul {h h' : ℕ} {x y : ℝ} (hx : RatH h x) (hy : RatH h' y) : RatH (h + h') (x * y) := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  obtain ⟨a', d', hd', e', ha', hdd'⟩ := hy
  refine ⟨a * a', d * d', Nat.mul_pos hd hd', ?_, ?_, ?_⟩
  · rw [e, e']; push_cast; field_simp
  · rw [Int.natAbs_mul, pow_add]; exact Nat.mul_le_mul ha ha'
  · rw [pow_add]; exact Nat.mul_le_mul hdd hdd'

theorem RatH.add {h h' : ℕ} {x y : ℝ} (hx : RatH h x) (hy : RatH h' y) : RatH (h + h' + 1) (x + y) := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  obtain ⟨a', d', hd', e', ha', hdd'⟩ := hy
  refine ⟨a * d' + a' * d, d * d', Nat.mul_pos hd hd', ?_, ?_, ?_⟩
  · rw [e, e']; push_cast
    have : (d : ℝ) ≠ 0 := by positivity
    have : (d' : ℝ) ≠ 0 := by positivity
    field_simp
  · calc (a * d' + a' * d).natAbs ≤ (a * d').natAbs + (a' * d).natAbs := Int.natAbs_add_le _ _
      _ = a.natAbs * d' + a'.natAbs * d := by simp [Int.natAbs_mul]
      _ ≤ 2 ^ h * 2 ^ h' + 2 ^ h' * 2 ^ h := Nat.add_le_add (Nat.mul_le_mul ha hdd') (Nat.mul_le_mul ha' hdd)
      _ = 2 ^ (h + h' + 1) := by rw [pow_succ, pow_add]; ring
  · calc d * d' ≤ 2 ^ h * 2 ^ h' := Nat.mul_le_mul hdd hdd'
      _ ≤ 2 ^ (h + h' + 1) := by rw [← pow_add]; exact Nat.pow_le_pow_right (by norm_num) (by omega)

theorem RatH.sub {h h' : ℕ} {x y : ℝ} (hx : RatH h x) (hy : RatH h' y) : RatH (h + h' + 1) (x - y) := by
  rw [sub_eq_add_neg]; exact hx.add hy.neg

theorem RatH.inv_nonzero {h : ℕ} {x : ℝ} (hx : RatH h x) (h0 : x ≠ 0) : RatH h x⁻¹ := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  have hdr : (d : ℝ) ≠ 0 := by positivity
  have ha0 : a ≠ 0 := by
    intro h'; apply h0; rw [e, h']; simp
  refine ⟨if 0 < a then d else -d, a.natAbs, Int.natAbs_pos.2 ha0, ?_, ?_, ?_⟩
  · rw [e, inv_div]
    split_ifs with hp
    · rw [Nat.cast_natAbs, abs_of_pos (by exact_mod_cast hp)]; push_cast; ring
    · have : a < 0 := by omega
      rw [Nat.cast_natAbs, abs_of_neg (by exact_mod_cast this)]; push_cast
      have : (a : ℝ) ≠ 0 := by exact_mod_cast ha0
      field_simp
  · split_ifs <;> simpa using hdd
  · exact ha

theorem RatH.div_nonzero {h h' : ℕ} {x y : ℝ} (hx : RatH h x) (hy : RatH h' y) (h0 : y ≠ 0) :
    RatH (h + h') (x / y) := by
  rw [div_eq_mul_inv]; exact hx.mul (hy.inv_nonzero h0)

theorem RatH.int (n : ℤ) (h : ℕ) (hn : n.natAbs ≤ 2 ^ h) : RatH h (n : ℝ) :=
  ⟨n, 1, one_pos, by simp, hn, Nat.one_le_two_pow⟩

theorem RatH.nat (n : ℕ) (h : ℕ) (hn : n ≤ 2 ^ h) : RatH h (n : ℝ) :=
  ⟨n, 1, one_pos, by simp, by simpa using hn, Nat.one_le_two_pow⟩

theorem RatH.zero (h : ℕ) : RatH h 0 := ⟨0, 1, one_pos, by simp, by simp, Nat.one_le_two_pow⟩

/-- A sum of `n` rationals of height `h` has height `n * (h + 1)`. -/
theorem RatH.sum (n : ℕ) (f : ℕ → ℝ) (h : ℕ) (hf : ∀ i < n, RatH h (f i)) :
    RatH (n * (h + 1)) (∑ i ∈ Finset.range n, f i) := by
  induction n with
  | zero => simpa using RatH.zero 0
  | succ n ih =>
    rw [Finset.sum_range_succ]
    have h1 := ih (fun i hi => hf i (by omega))
    have h2 := h1.add (hf n (by omega))
    refine h2.mono ?_
    nlinarith

/-- Size bounds for a nonzero rational. -/
theorem RatH.abs_le {h : ℕ} {x : ℝ} (hx : RatH h x) : |x| ≤ 2 ^ h := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  have hdr : (1 : ℝ) ≤ d := by exact_mod_cast hd
  rw [e, abs_div, Nat.abs_cast, div_le_iff₀ (by positivity)]
  have : |(a : ℝ)| ≤ 2 ^ h := by
    have : (a.natAbs : ℝ) ≤ 2 ^ h := by exact_mod_cast ha
    rw [← Int.cast_abs, Int.abs_eq_natAbs]; simpa using this
  nlinarith [abs_nonneg (a : ℝ), pow_pos (by norm_num : (0 : ℝ) < 2) h]

theorem RatH.inv_abs_le {h : ℕ} {x : ℝ} (hx : RatH h x) (h0 : x ≠ 0) : 1 / |x| ≤ 2 ^ h := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  have ha0 : a ≠ 0 := by intro h'; apply h0; rw [e, h']; simp
  have h1 : (1 : ℝ) ≤ |(a : ℝ)| := by rw [← Int.cast_abs]; exact_mod_cast Int.one_le_abs ha0
  have hdr : (d : ℝ) ≤ 2 ^ h := by exact_mod_cast hdd
  rw [e, abs_div, Nat.abs_cast, one_div_div, div_le_iff₀ (by positivity)]
  nlinarith [Nat.cast_nonneg (α := ℝ) d]

theorem RatH.abs {h : ℕ} {x : ℝ} (hx : RatH h x) : RatH h |x| := by
  obtain ⟨a, d, hd, e, ha, hdd⟩ := hx
  refine ⟨(a.natAbs : ℤ), d, hd, ?_, by rw [Int.natAbs_natCast]; exact ha, hdd⟩
  rw [e, abs_div, Nat.abs_cast]
  congr 1
  rw [Int.cast_natCast, Nat.cast_natAbs, Int.cast_abs]

end ThreeTen
end DirichletDivisor
