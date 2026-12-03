import DirichletDivisor.Sladkey.Basic

set_option linter.style.whitespace false

/-!
# WP2 (T3): integer core of the tail top-left corner

Notation (all integers): `a = X₅`, `b = X₂`, `Y5 = ⌊n/a⌋`, `Y2 = ⌊n/b⌋`, `d = b − a`.
For a root, the top row is `P₅ + k(−s,1)` with `H = f(k) = (Y5 − ks)(a + k)`.
Pre-strip `h = Y5 − Y2 − s d` and `w = d − h`.

When the column strip fires, the post-strip top-left corner is `f(2)`. This file proves
`n < f(2)` from:
* floor facts `a·Y5 ≤ n < a(Y5+1)`, `n < b(Y2+1)`, `s b² ≤ n`, `(s+1)(a−1)² ≤ n`;
* non-emptiness: `h ≥ 1` and `w ≥ 2` (the column strip removed one column and left one);
* if `h = 1`, the row strip did not fire: `n < (b−1)(Y2+s+1)` (otherwise post `h = 0`).

Writing `X = Y5 − s a − 2s` and `ρ = n − a Y5`, the identity is `f(2) − n = 2X − ρ`.
The cases are `a ≤ 8s+2` (uses `d ≥ 3`), `a ≥ 8s+5` (uses only the `a`-floor),
`a = 8s+4`, and `a = 8s+3` (the last needs the row fact in the `h = 1`, `Y2 = s b` corner).
-/

namespace DirichletDivisor
namespace Sladkey

/-- `f(2) − n = 2X − ρ`: if `ρ < 2X` the shifted corner is outside. -/
theorem tl_core' (n a Y s : ℤ)
    (h : n - a * Y < 2 * (Y - s * a - 2 * s)) :
    n < (Y - 2 * s) * (a + 2) := by
  nlinarith [h]

/-- Version with `ρ ≤ a − 1` built in. -/
theorem tl_core (n a Y s : ℤ)
    (hY : n < a * (Y + 1)) (h : a ≤ 2 * (Y - s * a - 2 * s)) :
    n < (Y - 2 * s) * (a + 2) := by
  apply tl_core' n a Y s
  nlinarith [hY, h]

/-- `Y2 ≥ s b` from `s b² ≤ n < b (Y2+1)`. -/
theorem tl_Y2_ge (n b Y2 s : ℤ) (hb : 0 < b)
    (hnb : s * b ^ 2 ≤ n) (hY2 : n < b * (Y2 + 1)) :
    s * b ≤ Y2 := by
  by_contra hc
  push_neg at hc
  have h1 : Y2 + 1 ≤ s * b := Int.lt_iff_add_one_le.mp hc
  have h2 : b * (Y2 + 1) ≤ b * (s * b) :=
    mul_le_mul_of_nonneg_left h1 hb.le
  nlinarith [h2, hnb, hY2]

/-- Large-`a` case: only the `a`-floor is needed. -/
theorem tl_large_a (n a Y5 s : ℤ) (hs : 0 ≤ s)
    (ha : 8 * s + 5 ≤ a)
    (hn : (s + 1) * (a - 1) ^ 2 ≤ n)
    (hY5 : a * Y5 ≤ n) (hY5' : n < a * (Y5 + 1)) :
    n < (Y5 - 2 * s) * (a + 2) := by
  have hρlt : n - a * Y5 < a := by nlinarith [hY5']
  have hρ : n - a * Y5 ≤ a - 1 := by
    have := Int.lt_iff_add_one_le.mp hρlt
    linarith
  have key : (a + 2) * (n - a * Y5) ≤ (a + 2) * (a - 1) :=
    mul_le_mul_of_nonneg_left hρ (by linarith)
  have hprod : 0 ≤ a * (a - 5 - 8 * s) :=
    mul_nonneg (by linarith) (by linarith)
  have h2 : (a + 2) * (a - 1) + 2 * s * a ^ 2 + 4 * s * a < 2 * n := by
    nlinarith [hn, hprod]
  by_contra hc
  push_neg at hc
  have hm : a * ((Y5 - 2 * s) * (a + 2)) ≤ a * n :=
    mul_le_mul_of_nonneg_left hc (by linarith)
  nlinarith [hm, key, h2]

/-- Lower bound for `X` from `h ≥ 1 + extra` and `Y2 ≥ s b + e`. -/
theorem tl_X_lower (a b Y2 Y5 s e k : ℤ)
    (hY2 : s * b + e ≤ Y2)
    (hh : Y2 + s * (b - a) + k ≤ Y5) :
    2 * (2 * s * (b - a) - 2 * s + k + e) ≤ 2 * (Y5 - s * a - 2 * s) := by
  nlinarith [hY2, hh]

/--
**T3 integer dispatcher.** Under the floor facts, non-emptiness after both strips,
and the row condition at `h = 1`, the shifted top-left corner `f(2)` is outside.
-/
theorem tl_shifted_corner_outside
    (n a b Y2 Y5 s : ℤ) (hs : 1 ≤ s) (ha0 : 0 < a)
    (hY5 : a * Y5 ≤ n) (hY5' : n < a * (Y5 + 1))
    (hY2' : n < b * (Y2 + 1))
    (hnb : s * b ^ 2 ≤ n) (hna : (s + 1) * (a - 1) ^ 2 ≤ n)
    (hh : Y2 + s * (b - a) + 1 ≤ Y5)
    (hw : Y5 + 2 ≤ Y2 + (s + 1) * (b - a))
    (hrow : Y5 = Y2 + s * (b - a) + 1 → n < (b - 1) * (Y2 + s + 1)) :
    n < (Y5 - 2 * s) * (a + 2) := by
  have hd3 : 3 ≤ b - a := by nlinarith [hh, hw]
  have hb : 0 < b := by linarith
  have hY2s : s * b ≤ Y2 := tl_Y2_ge n b Y2 s hb hnb hY2'
  have hs0 : 0 ≤ s := by linarith
  rcases le_or_gt a (8 * s + 2) with ha | ha
  · -- small a: d ≥ 3 suffices
    have hX := tl_X_lower a b Y2 Y5 s 0 1 (by linarith) hh
    have hsd : 3 * s ≤ s * (b - a) := by nlinarith [hd3, hs0]
    exact tl_core n a Y5 s hY5' (by nlinarith [hX, hsd, ha])
  rcases le_or_gt (8 * s + 5) a with ha5 | ha5
  · exact tl_large_a n a Y5 s hs0 ha5 hna hY5 hY5'
  rcases le_or_gt 4 (b - a) with hd4 | hd4
  · -- d ≥ 4: 2X ≥ 12s+2 ≥ a
    have hX := tl_X_lower a b Y2 Y5 s 0 1 (by linarith) hh
    have hsd : 4 * s ≤ s * (b - a) := by nlinarith [hd4, hs0]
    exact tl_core n a Y5 s hY5' (by nlinarith [hX, hsd, ha5])
  have hbd : b = a + 3 := by omega
  rcases (show a = 8 * s + 4 ∨ a = 8 * s + 3 by omega) with ha4 | ha3
  · -- a = 8s+4, b = 8s+7: the a-floor forces Y2 ≥ s b + 1
    have he : s * b + 1 ≤ Y2 := by
      by_contra hc
      push_neg at hc
      have h1 : Y2 + 1 ≤ s * b + 1 := Int.lt_iff_add_one_le.mp hc
      have h2 : b * (Y2 + 1) ≤ b * (s * b + 1) :=
        mul_le_mul_of_nonneg_left h1 hb.le
      subst hbd
      subst ha4
      nlinarith [h2, hna, hY2']
    have hX := tl_X_lower a b Y2 Y5 s 1 1 he hh
    have hsd : 3 * s ≤ s * (b - a) := by nlinarith [hd3, hs0]
    exact tl_core n a Y5 s hY5' (by nlinarith [hX, hsd, ha4])
  · -- a = 8s+3, b = 8s+6
    by_cases hslack : s * b + 1 ≤ Y2 ∨ Y2 + s * (b - a) + 2 ≤ Y5
    · rcases hslack with he | hh2
      · have hX := tl_X_lower a b Y2 Y5 s 1 1 he hh
        have hsd : 3 * s ≤ s * (b - a) := by nlinarith [hd3, hs0]
        exact tl_core n a Y5 s hY5' (by nlinarith [hX, hsd, ha3])
      · have hX := tl_X_lower a b Y2 Y5 s 0 2 (by linarith) hh2
        have hsd : 3 * s ≤ s * (b - a) := by nlinarith [hd3, hs0]
        exact tl_core n a Y5 s hY5' (by nlinarith [hX, hsd, ha3])
    · push_neg at hslack
      obtain ⟨he, hh2⟩ := hslack
      have he' := Int.lt_iff_add_one_le.mp he
      have hh2' := Int.lt_iff_add_one_le.mp hh2
      have hY2eq : Y2 = s * b := le_antisymm (by linarith) hY2s
      have hY5eq : Y5 = Y2 + s * (b - a) + 1 := le_antisymm (by linarith) hh
      have hr := hrow hY5eq
      apply tl_core' n a Y5 s
      subst hY5eq
      subst hY2eq
      subst hbd
      subst ha3
      nlinarith [hr]

end Sladkey
end DirichletDivisor
