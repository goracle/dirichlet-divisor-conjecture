module

public import DirichletDivisor.FrequencyLocalized.ThetaEvalNoDirectCost
public import DirichletDivisor.FrequencyLocalized.QuadraticPrefixMoment

@[expose] public section

set_option linter.style.whitespace false

/-!
# The `τ = 0` leaf of the theta recursion: closed form and denominator control

At a level with `τ = 0` the sum is `∑_{k<n} e(z k)`, a geometric series:
`thetaSum n z 0 = (e(z)^n - 1)/(e(z) - 1)` for `0 < |z| ≤ 1/2` (`thetaSum_zero_tau`).
For the bit cost one needs `|z|` bounded below. We track the linear coefficient:

* `ThetaZRat S z`: `z = r/s`, `r : ℤ`, `0 < s ≤ S`.
* `thetaZRat_dual`: one dual step maps `ThetaZRat S` to `ThetaZRat (S * D)` when `τ` is
  `ThetaTauRat D` (`z' = z m / u` shifted by `a/2` and rounded: denominator `2 s u ≤ s D`).
* `ThetaZRat.lower_bound`: `z ≠ 0 → 1/S ≤ |z|`.

After `f ≤ log₂ n + 1` levels the denominator bound is `S₀ D^f`, so `log (1/|z|)` is at most
`log S₀ + (log₂ n + 1) log D`, polylogarithmic for `D = K²`, `S₀ = K`.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `z = r / s` with `r : ℤ` and `0 < s ≤ S`. -/
def ThetaZRat (S : ℕ) (z : ℝ) : Prop :=
  ∃ (r : ℤ) (s : ℕ), 0 < s ∧ s ≤ S ∧ z = (r : ℝ) / (s : ℝ)

theorem ThetaZRat.lower_bound {S : ℕ} {z : ℝ} (h : ThetaZRat S z) (hz : z ≠ 0) :
    1 / (S : ℝ) ≤ |z| := by
  obtain ⟨r, s, hs, hsS, rfl⟩ := h
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hSR : (s : ℝ) ≤ S := by exact_mod_cast hsS
  have hSpos : (0 : ℝ) < S := lt_of_lt_of_le hsR hSR
  have hr : r ≠ 0 := by
    intro h0
    apply hz
    simp [h0]
  have hr1 : (1 : ℝ) ≤ |(r : ℝ)| := by
    have h1 : (1 : ℤ) ≤ |r| := Int.one_le_abs hr
    exact_mod_cast h1
  rw [abs_div, abs_of_pos hsR, div_le_div_iff₀ hSpos hsR]
  nlinarith [mul_nonneg (sub_nonneg.2 hr1) hSpos.le]

/-- Normalising `w = ρ / ν` gives a `ThetaZRat S` linear coefficient when `2ν ≤ S`. -/
theorem thetaZRat_normalize (S ν : ℕ) (hν : 0 < ν) (hνS : 2 * ν ≤ S) (ρ : ℤ)
    (w t : ℝ) (hw : w = (ρ : ℝ) / (ν : ℝ)) :
    ThetaZRat S (thetaNormalize w t).1 := by
  have hνR : (ν : ℝ) ≠ 0 := by
    have : (0 : ℝ) < ν := by exact_mod_cast hν
    exact this.ne'
  obtain ⟨a, ha⟩ : ∃ a : ℤ, a = thetaA t := ⟨_, rfl⟩
  obtain ⟨R, hR⟩ : ∃ R : ℤ, R = round (w + (thetaA t : ℝ) / 2) := ⟨_, rfl⟩
  have hZ : thetaZ2 w t =
      ((2 * ρ + a * (ν : ℤ) - 2 * (ν : ℤ) * R : ℤ) : ℝ) / (2 * (ν : ℝ)) := by
    have h1 : thetaZ2 w t = (w + (a : ℝ) / 2) - (R : ℝ) := by
      unfold thetaZ2
      rw [hR, ha]
    rw [h1, hw]
    push_cast
    first
    | (field_simp; ring)
    | field_simp
  unfold thetaNormalize
  by_cases hneg : thetaT1 t < 0
  · rw [if_pos hneg]
    show ThetaZRat S (-(thetaZ2 w t))
    refine ⟨-(2 * ρ + a * (ν : ℤ) - 2 * (ν : ℤ) * R), 2 * ν, by omega, hνS, ?_⟩
    rw [hZ]
    push_cast
    ring
  · rw [if_neg hneg]
    show ThetaZRat S (thetaZ2 w t)
    exact ⟨2 * ρ + a * (ν : ℤ) - 2 * (ν : ℤ) * R, 2 * ν, by omega, hνS, by
      rw [hZ]; push_cast; ring⟩

/-- One dual step maps `ThetaZRat S` to `ThetaZRat (S * D)` (for `ThetaTauRat D` `τ`). -/
theorem thetaZRat_dual {S D : ℕ} {z τ : ℝ} (hz : ThetaZRat S z) (h : ThetaTauRat D τ)
    (hτ : 0 < τ) (hτ4 : τ ≤ 1 / 4) :
    ThetaZRat (S * D) (thetaNZ z τ).1 := by
  obtain ⟨r, s, hs, hsS, rfl⟩ := hz
  obtain ⟨u, m, hm, hmD, rfl⟩ := h
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hsR : (0 : ℝ) < s := by exact_mod_cast hs
  have hu0 : (0 : ℝ) < (u : ℝ) := by
    by_contra hneg
    push Not at hneg
    have : (u : ℝ) / (2 * (m : ℝ)) ≤ 0 :=
      div_nonpos_of_nonpos_of_nonneg hneg (by positivity)
    linarith
  have hu0' : (0 : ℤ) < u := by exact_mod_cast hu0
  obtain ⟨u', hu'⟩ : ∃ u' : ℕ, u = (u' : ℤ) := ⟨u.toNat, (Int.toNat_of_nonneg hu0'.le).symm⟩
  subst hu'
  have hu'pos : 0 < u' := by exact_mod_cast hu0'
  have hu'R : (0 : ℝ) < u' := by exact_mod_cast hu'pos
  have hle : (2 * u' : ℝ) ≤ m := by
    have h1 : (((u' : ℤ) : ℝ)) / (2 * (m : ℝ)) ≤ 1 / 4 := hτ4
    push_cast at h1
    rw [div_le_iff₀ (by positivity)] at h1
    linarith
  have hle' : 2 * u' ≤ m := by exact_mod_cast hle
  have hmne : (m : ℝ) ≠ 0 := hmR.ne'
  have hsne : (s : ℝ) ≠ 0 := hsR.ne'
  have hune : (u' : ℝ) ≠ 0 := hu'R.ne'
  refine thetaZRat_normalize (S * D) (s * u') (by positivity) ?_ (r * (m : ℤ)) _ _ ?_
  · calc 2 * (s * u') = s * (2 * u') := by ring
      _ ≤ S * D := Nat.mul_le_mul hsS (le_trans hle' hmD)
  · push_cast
    field_simp

/-- Closed form of the `τ = 0` leaf. -/

/-- At zero quadratic coefficient, the theta sum is the ordinary geometric
power sum. This identity also covers the removable singularity at z=0. -/
theorem thetaSum_zero_as_geometric_sum (n : ℕ) (z : ℝ) :
    thetaSum n z 0 =
      ∑ k ∈ Finset.range n, unitPhase z ^ k := by
  unfold thetaSum
  apply Finset.sum_congr rfl
  intro k hk
  rw [zero_mul, add_zero, mul_comm]
  exact unitPhase_nat_mul z k

/-- Doubling identity for a finite geometric power sum. -/
theorem complex_geom_sum_double (u : ℂ) (m : ℕ) :
    (∑ k ∈ Finset.range (2 * m), u ^ k) =
      (∑ k ∈ Finset.range m, u ^ k) * (1 + u ^ m) := by
  have hsplit :
      (∑ k ∈ Finset.range (m + m), u ^ k) =
        (∑ k ∈ Finset.range m, u ^ k) +
          ∑ k ∈ Finset.range m, u ^ (m + k) := by
    rw [Finset.sum_range_add]
  have hshift :
      (∑ k ∈ Finset.range m, u ^ (m + k)) =
        u ^ m * (∑ k ∈ Finset.range m, u ^ k) := by
    calc
      (∑ k ∈ Finset.range m, u ^ (m + k)) =
          ∑ k ∈ Finset.range m, u ^ m * u ^ k := by
            apply Finset.sum_congr rfl
            intro k hk
            rw [pow_add]
      _ = u ^ m * (∑ k ∈ Finset.range m, u ^ k) := by
            rw [Finset.mul_sum]
  calc
    (∑ k ∈ Finset.range (2 * m), u ^ k) =
        (∑ k ∈ Finset.range (m + m), u ^ k) := by congr 1 <;> omega
    _ = (∑ k ∈ Finset.range m, u ^ k) +
          u ^ m * (∑ k ∈ Finset.range m, u ^ k) := by rw [hsplit, hshift]
    _ = (∑ k ∈ Finset.range m, u ^ k) * (1 + u ^ m) := by ring

/-- Appending the next power gives the odd-length geometric sum. -/
theorem complex_geom_sum_odd (u : ℂ) (m : ℕ) :
    (∑ k ∈ Finset.range (2 * m + 1), u ^ k) =
      (∑ k ∈ Finset.range (2 * m), u ^ k) + u ^ (2 * m) := by
  rw [show 2 * m + 1 = (2 * m) + 1 by omega,
    Finset.sum_range_succ]

/-- Doubling formula for the zero-quadratic theta sum, with no division and
therefore no exceptional case at z=0. This is the algebraic kernel for a
logarithmic-time geometric leaf. -/
theorem thetaSum_zero_double (m : ℕ) (z : ℝ) :
    thetaSum (2 * m) z 0 =
      thetaSum m z 0 * (1 + unitPhase z ^ m) := by
  rw [thetaSum_zero_as_geometric_sum, complex_geom_sum_double,
    ← thetaSum_zero_as_geometric_sum]

/-- Odd-length formula for the zero-quadratic theta sum. -/
theorem thetaSum_zero_odd (m : ℕ) (z : ℝ) :
    thetaSum (2 * m + 1) z 0 =
      thetaSum (2 * m) z 0 + unitPhase z ^ (2 * m) := by
  rw [thetaSum_zero_as_geometric_sum, complex_geom_sum_odd,
    ← thetaSum_zero_as_geometric_sum]

theorem thetaSum_zero_tau (n : ℕ) (z : ℝ) (hz : z ≠ 0) (h : |z| ≤ 1 / 2) :
    thetaSum n z 0 = (unitPhase z ^ n - 1) / (unitPhase z - 1) := by
  have hne : unitPhase z ≠ 1 := by
    intro h1
    unfold unitPhase at h1
    obtain ⟨k, hk⟩ := Complex.exp_eq_one_iff.1 h1
    have h2π : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by
      simp [Real.pi_ne_zero]
    have hc : (z : ℂ) = (k : ℂ) := by
      apply mul_left_cancel₀ h2π
      rw [hk]
      ring
    have hr : z = (k : ℝ) := by exact_mod_cast hc
    rw [hr] at h hz
    rw [abs_le] at h
    have h3 : (k : ℝ) < 1 := by linarith [h.2]
    have h4 : -1 < (k : ℝ) := by linarith [h.1]
    have h5 : k < 1 := by exact_mod_cast h3
    have h6 : -1 < k := by exact_mod_cast h4
    have h7 : k = 0 := by omega
    exact hz (by simp [h7])
  have hterm : ∀ k : ℕ,
      unitPhase (z * (k : ℝ) + 0 * (k : ℝ) ^ 2) = unitPhase z ^ k := by
    intro k
    rw [zero_mul, add_zero, mul_comm]
    exact unitPhase_nat_mul z k
  unfold thetaSum
  rw [Finset.sum_congr rfl (fun k _ => hterm k)]
  exact geom_sum_eq hne n

end ThreeTen
end DirichletDivisor
