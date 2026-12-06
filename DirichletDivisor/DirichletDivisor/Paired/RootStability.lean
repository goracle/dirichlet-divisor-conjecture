module

public import Mathlib
public import DirichletDivisor.Paired.RootBalanced

@[expose] public section

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Paired

/-!
# Root-box edge stability (Theorem 2.3 of `4-15_root_pair_stability.md`)

Integer-hypothesis form of Lemma 2.2 and Theorem 2.3.  The note's numerical
specialization (`N ≥ 10^9`, `H ≈ N^{2/5}`, `r ≤ 6N^{1/5}`) is replaced by
three explicit integer hypotheses on `n₀`, `Δ = n₁ - n₀` and the root index:

* `r³ ≤ n₀`          (gives `r ≤ ⌊√⌊n/r⌋⌋` at both thresholds),
* `4 Δ² r ≤ 441 n₀`  (gives `rΔ/√(r n₀) ≤ 21/2`, hence `|ΔQ| ≤ 12`),
* `Δ² ≤ 4 r n₀`      (gives `|ΔX| ≤ 1`).

The caller discharges them from the actual parameter choice.
-/

abbrev rootXm (r n : ℕ) : ℕ := Nat.sqrt (n / r)
abbrev rootXp (r n : ℕ) : ℕ := Nat.sqrt (n / r) + 1
abbrev rootQm (r n : ℕ) : ℕ := r * Nat.sqrt (n / r) + n / Nat.sqrt (n / r)
abbrev rootQp (r n : ℕ) : ℕ :=
  r * (Nat.sqrt (n / r) + 1) + n / (Nat.sqrt (n / r) + 1)

theorem int_abs_le_twelve (z : ℤ) (h : |(z : ℝ)| ≤ 25 / 2) : |z| ≤ 12 := by
  have h1 : ((|z| : ℤ) : ℝ) < 13 := by
    rw [Int.cast_abs]
    linarith
  have h2 : |z| < 13 := by exact_mod_cast h1
  omega

theorem cube_le_sqrt (r n : ℕ) (hr : 1 ≤ r) (h : r ^ 3 ≤ n) :
    r ≤ Nat.sqrt (n / r) := by
  apply Nat.le_sqrt.mpr
  apply (Nat.le_div_iff_mul_le (by omega)).mpr
  calc r * r * r = r ^ 3 := by ring
    _ ≤ n := h

theorem rootDisp_term_le (r n0 Δ : ℕ) (hr : 1 ≤ r) (hn0 : 1 ≤ n0)
    (h : 4 * Δ ^ 2 * r ≤ 441 * n0) :
    (r : ℝ) * Δ / Real.sqrt ((r : ℝ) * n0) ≤ 21 / 2 := by
  have hrr : (0 : ℝ) < r := by exact_mod_cast hr
  have hn0r : (0 : ℝ) < n0 := by exact_mod_cast hn0
  have ha : 0 < Real.sqrt ((r : ℝ) * n0) := Real.sqrt_pos.mpr (mul_pos hrr hn0r)
  have hs2 := Real.sq_sqrt (mul_pos hrr hn0r).le
  have h' : 4 * (Δ : ℝ) ^ 2 * r ≤ 441 * n0 := by exact_mod_cast h
  have h2 := mul_le_mul_of_nonneg_left h' hrr.le
  rw [div_le_iff₀ ha]
  by_contra hcon
  push_neg at hcon
  have hpos : 0 ≤ (r : ℝ) * Δ := by positivity
  have hprod := mul_pos (sub_pos.mpr hcon)
    (by linarith : 0 < (r : ℝ) * Δ + 21 / 2 * Real.sqrt ((r : ℝ) * n0))
  nlinarith [hprod, hs2, h2]

/-- `|ΔQ⁻| ≤ 12`. -/
theorem rootQm_displacement (r n0 Δ : ℕ) (hr : 1 ≤ r) (hn0 : 1 ≤ n0)
    (hcube : r ^ 3 ≤ n0) (hΔ : 4 * Δ ^ 2 * r ≤ 441 * n0) :
    |(rootQm r (n0 + Δ) : ℤ) - (rootQm r n0 : ℤ)| ≤ 12 := by
  have hX0 := cube_le_sqrt r n0 hr hcube
  have hX1 := cube_le_sqrt r (n0 + Δ) hr (le_trans hcube (Nat.le_add_right _ _))
  have h : |((rootQm r (n0 + Δ) : ℕ) : ℝ) - ((rootQm r n0 : ℕ) : ℝ)| ≤
      2 + (r : ℝ) * (((n0 + Δ : ℕ) : ℝ) - n0) / Real.sqrt ((r : ℝ) * n0) :=
    rootQ_minus_displacement r n0 (n0 + Δ) hr hn0 (Nat.le_add_right _ _) hX0 hX1
  have hb := rootDisp_term_le r n0 Δ hr hn0 hΔ
  have hΔe : ((n0 + Δ : ℕ) : ℝ) - n0 = Δ := by push_cast; ring
  have hbound :
      |((rootQm r (n0 + Δ) : ℕ) : ℝ) -
        ((rootQm r n0 : ℕ) : ℝ)| ≤
        2 + (r : ℝ) * (Δ : ℝ) / Real.sqrt ((r : ℝ) * n0) := by
    calc
      |((rootQm r (n0 + Δ) : ℕ) : ℝ) -
          ((rootQm r n0 : ℕ) : ℝ)| ≤
        2 + (r : ℝ) *
          (((n0 + Δ : ℕ) : ℝ) - n0) /
            Real.sqrt ((r : ℝ) * n0) := h
      _ = 2 + (r : ℝ) * (Δ : ℝ) /
            Real.sqrt ((r : ℝ) * n0) := by rw [hΔe]
  apply int_abs_le_twelve
  have castSub (m n : ℕ) :
      (((m : ℤ) - (n : ℤ) : ℤ) : ℝ) =
        (m : ℝ) - (n : ℝ) := by
    norm_cast
  rw [castSub]
  linarith [hbound, hb]

/-- `|ΔQ⁺| ≤ 12`. -/
theorem rootQp_displacement (r n0 Δ : ℕ) (hr : 1 ≤ r) (hn0 : 1 ≤ n0)
    (hcube : r ^ 3 ≤ n0) (hΔ : 4 * Δ ^ 2 * r ≤ 441 * n0) :
    |(rootQp r (n0 + Δ) : ℤ) - (rootQp r n0 : ℤ)| ≤ 12 := by
  have hX0 : r ≤ Nat.sqrt (n0 / r) + 1 := by
    have := cube_le_sqrt r n0 hr hcube
    omega
  have hX1 : r ≤ Nat.sqrt ((n0 + Δ) / r) + 1 := by
    have := cube_le_sqrt r (n0 + Δ) hr (le_trans hcube (Nat.le_add_right _ _))
    omega
  have h : |((rootQp r (n0 + Δ) : ℕ) : ℝ) - ((rootQp r n0 : ℕ) : ℝ)| ≤
      2 + (r : ℝ) * (((n0 + Δ : ℕ) : ℝ) - n0) / Real.sqrt ((r : ℝ) * n0) :=
    rootQ_plus_displacement r n0 (n0 + Δ) hr hn0 (Nat.le_add_right _ _) hX0 hX1
  have hb := rootDisp_term_le r n0 Δ hr hn0 hΔ
  have hΔe : ((n0 + Δ : ℕ) : ℝ) - n0 = Δ := by push_cast; ring
  have hbound :
      |((rootQp r (n0 + Δ) : ℕ) : ℝ) -
        ((rootQp r n0 : ℕ) : ℝ)| ≤
        2 + (r : ℝ) * (Δ : ℝ) / Real.sqrt ((r : ℝ) * n0) := by
    calc
      |((rootQp r (n0 + Δ) : ℕ) : ℝ) -
          ((rootQp r n0 : ℕ) : ℝ)| ≤
        2 + (r : ℝ) *
          (((n0 + Δ : ℕ) : ℝ) - n0) /
            Real.sqrt ((r : ℝ) * n0) := h
      _ = 2 + (r : ℝ) * (Δ : ℝ) /
            Real.sqrt ((r : ℝ) * n0) := by rw [hΔe]
  apply int_abs_le_twelve
  have castSub (m n : ℕ) :
      (((m : ℤ) - (n : ℤ) : ℤ) : ℝ) =
        (m : ℝ) - (n : ℝ) := by
    norm_cast
  rw [castSub]
  linarith [hbound, hb]

/-- The floor-root `X⁻` moves up by at most one. -/
theorem rootXm_displacement (r n0 Δ : ℕ) (hr : 1 ≤ r) (hn0 : 1 ≤ n0)
    (hΔ : Δ ^ 2 ≤ 4 * r * n0) :
    rootXm r n0 ≤ rootXm r (n0 + Δ) ∧
      rootXm r (n0 + Δ) ≤ rootXm r n0 + 1 := by
  constructor
  · exact Nat.sqrt_le_sqrt (Nat.div_le_div_right (Nat.le_add_right _ _))
  · obtain ⟨h1, h2⟩ := sqrtDivFloor_bounds r (n0 + Δ) hr
    obtain ⟨h3, h4⟩ := sqrtDivFloor_bounds r n0 hr
    have hrr : (0 : ℝ) < r := by exact_mod_cast hr
    have ha2 : Real.sqrt ((n0 : ℝ) / r) ^ 2 = (n0 : ℝ) / r :=
      Real.sq_sqrt (by positivity)
    have hb2 : Real.sqrt (((n0 + Δ : ℕ) : ℝ) / r) ^ 2 =
        ((n0 + Δ : ℕ) : ℝ) / r := Real.sq_sqrt (by positivity)
    have ha0 := Real.sqrt_nonneg ((n0 : ℝ) / r)
    have hb0 := Real.sqrt_nonneg (((n0 + Δ : ℕ) : ℝ) / r)
    generalize Real.sqrt ((n0 : ℝ) / r) = a at ha2 ha0 h3 h4
    generalize Real.sqrt (((n0 + Δ : ℕ) : ℝ) / r) = b at hb2 hb0 h1 h2
    have hra : (r : ℝ) * a ^ 2 = n0 := by
      rw [ha2]
      field_simp
    have hΔ' : (Δ : ℝ) ^ 2 ≤ 4 * r * n0 := by exact_mod_cast hΔ
    have hΔa : (Δ : ℝ) ≤ 2 * (r : ℝ) * a := by
      have hsq :
          (Δ : ℝ) ^ 2 ≤ (2 * (r : ℝ) * a) ^ 2 := by
        calc
          (Δ : ℝ) ^ 2 ≤ 4 * (r : ℝ) * n0 := hΔ'
          _ = (2 * (r : ℝ) * a) ^ 2 := by rw [← hra]; ring
      have hΔnonneg : 0 ≤ (Δ : ℝ) := by positivity
      have hRanonneg : 0 ≤ 2 * (r : ℝ) * a := by positivity
      nlinarith
    have hDr : (Δ : ℝ) / r ≤ 2 * a := by
      rw [div_le_iff₀ hrr]
      linarith
    have hbsq : b ^ 2 = a ^ 2 + (Δ : ℝ) / r := by
      rw [hb2, ha2]
      push_cast
      rw [add_div]
    have hlt : b < a + 1 := by
      by_contra hcon
      push_neg at hcon
      nlinarith [mul_self_le_mul_self (by linarith : (0 : ℝ) ≤ a + 1) hcon]
    have hfin : ((Nat.sqrt ((n0 + Δ) / r) : ℕ) : ℝ) <
        ((Nat.sqrt (n0 / r) : ℕ) : ℝ) + 2 := by
      push_cast at h1
      linarith
    have hfin' : Nat.sqrt ((n0 + Δ) / r) < Nat.sqrt (n0 / r) + 2 := by
      exact_mod_cast hfin
    show Nat.sqrt ((n0 + Δ) / r) ≤ Nat.sqrt (n0 / r) + 1
    omega

def rootT0 (a n : ℕ) : ℤ := (rootQp (a + 1) n : ℤ) + 1
def rootT1 (a n : ℕ) : ℤ := (rootQm a n : ℤ) + (rootXm a n : ℤ)
def rootZ0 (a n : ℕ) : ℤ := (rootQm a n : ℤ) + 1
def rootZ1 (a n : ℕ) : ℤ := (rootQp (a + 1) n : ℤ) - (rootXp (a + 1) n : ℤ)

/-- Pure-`ℤ` arithmetic core of Theorem 2.3: the eight root quantities are
opaque integer atoms, so no `Nat.cast`/`abbrev` unfolding can desynchronise
the atoms seen by `linarith`. -/
theorem root_edges_aux (Qm0 Qm1 Qp0 Qp1 Xm0 Xm1 Xp0 Xp1 : ℤ)
    (q1 : -12 ≤ Qm1 - Qm0) (q2 : Qm1 - Qm0 ≤ 12)
    (p1 : -12 ≤ Qp1 - Qp0) (p2 : Qp1 - Qp0 ≤ 12)
    (x1 : Xm0 ≤ Xm1) (x2 : Xm1 ≤ Xm0 + 1)
    (y1 : Xp0 ≤ Xp1) (y2 : Xp1 ≤ Xp0 + 1) :
    |(Qp1 + 1) - (Qp0 + 1)| ≤ 13 ∧
    |(Qm1 + Xm1) - (Qm0 + Xm0)| ≤ 13 ∧
    |(Qm1 + 1) - (Qm0 + 1)| ≤ 13 ∧
    |(Qp1 - Xp1) - (Qp0 - Xp0)| ≤ 13 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> rw [abs_le] <;> constructor <;> linarith

/-- **Theorem 2.3.** All four root-box edges move by at most `13`. -/
theorem root_edges_displacement (a n0 Δ : ℕ) (ha : 1 ≤ a) (hn0 : 1 ≤ n0)
    (hc0 : a ^ 3 ≤ n0) (hc1 : (a + 1) ^ 3 ≤ n0)
    (hb0 : 4 * Δ ^ 2 * a ≤ 441 * n0)
    (hb1 : 4 * Δ ^ 2 * (a + 1) ≤ 441 * n0)
    (hΔ : Δ ^ 2 ≤ 4 * a * n0) :
    |rootT0 a (n0 + Δ) - rootT0 a n0| ≤ 13 ∧
    |rootT1 a (n0 + Δ) - rootT1 a n0| ≤ 13 ∧
    |rootZ0 a (n0 + Δ) - rootZ0 a n0| ≤ 13 ∧
    |rootZ1 a (n0 + Δ) - rootZ1 a n0| ≤ 13 := by
  have hQm := rootQm_displacement a n0 Δ ha hn0 hc0 hb0
  have hQp := rootQp_displacement (a + 1) n0 Δ (by omega) hn0 hc1 hb1
  have hXm := rootXm_displacement a n0 Δ ha hn0 hΔ
  have hXp := rootXm_displacement (a + 1) n0 Δ (by omega) hn0
    (by nlinarith [hΔ])
  obtain ⟨q1, q2⟩ := abs_le.mp hQm
  obtain ⟨p1, p2⟩ := abs_le.mp hQp
  obtain ⟨x1, x2⟩ := hXm
  obtain ⟨y1, y2⟩ := hXp
  have x1Z : (rootXm a n0 : ℤ) ≤ rootXm a (n0 + Δ) := by
    exact_mod_cast x1
  have x2Z : (rootXm a (n0 + Δ) : ℤ) ≤ rootXm a n0 + 1 := by
    exact_mod_cast x2
  -- `rootXp r n = rootXm r n + 1` definitionally; avoid unfolding the abbrevs
  -- (which desynchronises the atoms seen by `omega`/`linarith`).
  have y1Nat : rootXp (a + 1) n0 ≤ rootXp (a + 1) (n0 + Δ) :=
    Nat.add_le_add_right y1 1
  have y2Nat : rootXp (a + 1) (n0 + Δ) ≤ rootXp (a + 1) n0 + 1 :=
    Nat.add_le_add_right y2 1
  have y1Z : (rootXp (a + 1) n0 : ℤ) ≤
      rootXp (a + 1) (n0 + Δ) := by
    exact_mod_cast y1Nat
  have y2Z : (rootXp (a + 1) (n0 + Δ) : ℤ) ≤
      rootXp (a + 1) n0 + 1 := by
    exact_mod_cast y2Nat
  exact root_edges_aux
    (rootQm a n0 : ℤ) (rootQm a (n0 + Δ) : ℤ)
    (rootQp (a + 1) n0 : ℤ) (rootQp (a + 1) (n0 + Δ) : ℤ)
    (rootXm a n0 : ℤ) (rootXm a (n0 + Δ) : ℤ)
    (rootXp (a + 1) n0 : ℤ) (rootXp (a + 1) (n0 + Δ) : ℤ)
    q1 q2 p1 p2 x1Z x2Z y1Z y2Z

end Paired
end DirichletDivisor
