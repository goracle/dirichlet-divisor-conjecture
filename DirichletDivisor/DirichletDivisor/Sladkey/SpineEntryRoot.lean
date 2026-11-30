import DirichletDivisor.Sladkey.SpineEntry
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

/-!
# Sladkey: root entry `ε ≤ 2`  (`h1_removed` Lemma 2) and spine entry below a root

At a root the offsets are `ε = m x + Y + 1 − 2 m X` with `Y = ⌊n/x⌋`, `X = √(n/m)`, `|x − X| ≤ 1`.
Since `Y ≤ n/x = m X²/x`, `ε ≤ 1 + m (x − X)²/x ≤ 1 + m/x ≤ 2` once `m ≤ x`.
With `m ≤ t/10000` and `X ≥ 100 t` (`n = t³`, `t ≥ 1`) the condition `m ≤ x` holds.

* `root_eps_core`   : the real inequality;
* `root_eps1_le`    : `ε₁(root) ≤ 2` (first vector);
* `root_eps2_le`    : `ε₂(root) ≤ 2` (second vector);
* `left_spine_entry_of` : spine entry below any parent `P₀` with `ε₁(P₀) ≤ 5`, `g(P₀) > −2`
  (a root, or a right child); `right_spine_entry_of` the mirror.
-/

namespace DirichletDivisor
namespace Sladkey

theorem root_eps_core (m x Y X n : ℝ) (hm : 0 < m) (hx : 0 < x) (hn : n = m * X ^ 2)
    (hY : Y ≤ n / x) (hd : |x - X| ≤ 1) (hmx : m ≤ x) :
    m * x + Y + 1 - 2 * m * X ≤ 2 := by
  have h1 : m * x + n / x - 2 * m * X = m * (x - X) ^ 2 / x := by
    rw [hn]; field_simp; ring
  have hd' := abs_le.1 hd
  have hsq : (x - X) ^ 2 ≤ 1 := by nlinarith [hd'.1, hd'.2]
  have h2 : m * (x - X) ^ 2 / x ≤ 1 := by
    rw [div_le_one hx]
    nlinarith [mul_le_mul_of_nonneg_left hsq hm.le]
  linarith

theorem root_eps1_le (n s w h c1 c2 Y5 : ℕ) (t : ℝ) (hs : 1 ≤ s) (ht : 1 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5) :
    eps1 n (mkRoot s w h c1 c2) ≤ 2 := by
  have hp : (((mkRoot s w h c1 c2).F.p : ℕ) : ℝ) = (s : ℝ) + 1 := by
    simp only [mkRoot, rootS, Farey.p]; push_cast; ring
  have ha : (0 : ℝ) < (s : ℝ) + 1 := by positivity
  have hb := sqrt_div_bounds n (s + 1) (by omega)
  push_cast at hb
  set X := Real.sqrt ((n : ℝ) / ((s : ℝ) + 1)) with hXdef
  have hX2 : X ^ 2 = (n : ℝ) / ((s : ℝ) + 1) := Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = ((s : ℝ) + 1) * X ^ 2 := by rw [hX2]; field_simp
  have hsqrt : Real.sqrt (((s : ℝ) + 1) * n) = ((s : ℝ) + 1) * X :=
    (mul_sqrt_div ((s : ℝ) + 1) n ha).symm
  have hhc : (c1 : ℝ) = ((s : ℝ) + 1) * (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) + Y5 := by
    rw [hC1]; push_cast; ring
  have hY : (Y5 : ℝ) ≤ (n : ℝ) / (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) := by
    have : (Y5 : ℝ) ≤ (n : ℝ) / ((Nat.sqrt (n / (s + 1)) + 1 : ℕ) : ℝ) := by
      rw [hY5]; exact Nat.cast_div_le
    push_cast at this
    exact this
  have ht0 : 0 < t := by linarith
  have hX100 : 100 * t ≤ X := by
    have h : (100 * t) ^ 2 ≤ (n : ℝ) / ((s : ℝ) + 1) := by
      rw [le_div_iff₀ ha, ht3]
      nlinarith [mul_le_mul_of_nonneg_left hst (by positivity : (0 : ℝ) ≤ (100 * t) ^ 2)]
    calc 100 * t = Real.sqrt ((100 * t) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ ≤ X := Real.sqrt_le_sqrt h
  have hc := root_eps_core ((s : ℝ) + 1) (((Nat.sqrt (n / (s + 1)) : ℕ) : ℝ) + 1) Y5 X n ha
    (by positivity) hn hY (abs_le.2 ⟨by linarith [hb.1, hb.2], by linarith [hb.1, hb.2]⟩)
    (by linarith [hb.2])
  unfold eps1
  rw [hp, hsqrt]
  have hc1 : (((mkRoot s w h c1 c2).c1 : ℕ) : ℝ) = (c1 : ℝ) := rfl
  rw [hc1, hhc]
  linarith

theorem root_eps2_le (n s w h c1 c2 X2 Y2 : ℕ) (t : ℝ) (hs : 1 ≤ s) (ht : 1 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10000)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hC2 : c2 = s * X2 + Y2) :
    eps2 n (mkRoot s w h c1 c2) ≤ 2 := by
  have hq : (((mkRoot s w h c1 c2).F.q : ℕ) : ℝ) = (s : ℝ) := by
    simp only [mkRoot, rootS, Farey.q]; push_cast; ring
  have hs0 : (0 : ℝ) < s := by exact_mod_cast hs
  have hb := sqrt_div_bounds n s (by omega)
  rw [← hX2] at hb
  set X := Real.sqrt ((n : ℝ) / (s : ℝ)) with hXdef
  have hXs : X ^ 2 = (n : ℝ) / (s : ℝ) := Real.sq_sqrt (by positivity)
  have hn : (n : ℝ) = (s : ℝ) * X ^ 2 := by rw [hXs]; field_simp
  have hsqrt : Real.sqrt ((s : ℝ) * n) = (s : ℝ) * X := (mul_sqrt_div (s : ℝ) n hs0).symm
  have hhc : (c2 : ℝ) = (s : ℝ) * (X2 : ℝ) + Y2 := by rw [hC2]; push_cast; ring
  have hY : (Y2 : ℝ) ≤ (n : ℝ) / (X2 : ℝ) := by
    rw [hY2]; exact Nat.cast_div_le
  have ht0 : 0 < t := by linarith
  have hX100 : 100 * t ≤ X := by
    have h : (100 * t) ^ 2 ≤ (n : ℝ) / (s : ℝ) := by
      rw [le_div_iff₀ hs0, ht3]
      nlinarith [mul_le_mul_of_nonneg_left hst (by positivity : (0 : ℝ) ≤ (100 * t) ^ 2)]
    calc 100 * t = Real.sqrt ((100 * t) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ ≤ X := Real.sqrt_le_sqrt h
  have hx0 : (0 : ℝ) < X2 := by exact_mod_cast hX2pos
  have hc := root_eps_core (s : ℝ) (X2 : ℝ) Y2 X n hs0 hx0 hn hY
    (abs_le.2 ⟨by linarith [hb.1, hb.2], by linarith [hb.1, hb.2]⟩)
    (by linarith [hb.2])
  unfold eps2
  rw [hq, hsqrt]
  have hc2 : (((mkRoot s w h c1 c2).c2 : ℕ) : ℝ) = (c2 : ℝ) := rfl
  rw [hc2, hhc]
  linarith

/-- Left spine entry below a parent `P₀` (a root or a right child) with `ε₁(P₀) ≤ 5`, `g(P₀) > −2`. -/
theorem left_spine_entry_of (n C : ℕ) (P0 N0 R0 : Node) (w2 : ℕ)
    (hs : step n C P0 = .branch w2 N0 R0) (hI0 : OffInv n P0) (hp0 : 0 < P0.F.p)
    (he0 : eps1 n P0 ≤ 5) (hg0 : -2 < gOf n P0) (hh : 1 ≤ P0.h) :
    eps1 n N0 ≤ 13 / 2 ∧ -3 < gOf n N0 := by
  have hp2 : 0 < (postStrip n P0).F.p := by rw [postStrip_F]; exact hp0
  obtain ⟨v4, hv, hu, hL, hle⟩ := step_branch_L_le n C P0 N0 R0 w2 hs
  rw [hL]
  refine ⟨?_, ?_⟩
  · rw [eps1_left]
    have := (postStrip_eps1 n P0).2
    linarith
  · exact g_left_gt n (postStrip n P0) _ _ hle hp2 (postStrip_inv n P0 hI0)
      (by rw [gOf_postStrip n P0 hh]; exact hg0)

/-- Right spine entry below a parent `P₀` (a root or a left child) with `ε₂(P₀) ≤ 5`,
`g_w(P₀) > −2`. -/
theorem right_spine_entry_of (n C : ℕ) (P0 L0 N0 : Node) (w2 : ℕ)
    (hs : step n C P0 = .branch w2 L0 N0) (hI0 : OffInv n P0) (hq0 : 0 < P0.F.q)
    (he0 : eps2 n P0 ≤ 5) (hg0 : -2 < gwOf n P0) (hh : 1 ≤ P0.w) :
    eps2 n N0 ≤ 13 / 2 ∧ -3 < gwOf n N0 := by
  have hq2 : 0 < (postStrip n P0).F.q := by rw [postStrip_F]; exact hq0
  obtain ⟨v5, hv, hu, hR, hle⟩ := step_branch_R_le n C P0 L0 N0 w2 hs
  rw [hR]
  refine ⟨?_, ?_⟩
  · rw [eps2_right]
    have := (postStrip_eps2 n P0).2
    linarith
  · exact gw_right_gt n (postStrip n P0) _ _ hle hq2 (postStrip_inv n P0 hI0)
      (by rw [gwOf_postStrip n P0 hh]; exact hg0)

end Sladkey
end DirichletDivisor
