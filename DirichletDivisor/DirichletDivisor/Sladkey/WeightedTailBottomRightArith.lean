import DirichletDivisor.Sladkey.Basic

set_option linter.style.whitespace false

/-!
# WP2 (T1): integer core of the tail bottom-right corner

Mirror of `WeightedTailTopLeftArith`. The bottom row of a root is `P₂ + j(s+1, −1)`,
`P₂ = (Y2, b)`, with `H = g(j) = (Y2 + j(s+1))(b − j)`. A column strip does not move the
right edge, so when the row strip fires the post-strip bottom-right corner is `g(2)`.

With `X' = (s+1)b − Y2 − 2(s+1)` and `ρ' = n − bY2`, `g(2) − n = 2X' − ρ'`.
Inputs: floor facts, `s ≤ b`, and non-emptiness after the row strip (`h ≥ 2`, `w ≥ 1`).
Two cases, overlapping (no gap): `b ≤ 8s+8` via `d ≥ 3` and `Y5 < (s+1)a`;
`b ≥ 8s+4` via `Y2 ≤ sb + 2s`. Brute-forced on 2.3·10⁵ integer tuples with free `a, b`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `g(2) − n = 2X' − ρ'`. -/
theorem br_core' (n b Y s : ℤ)
    (h : n - b * Y < 2 * ((s + 1) * b - Y - 2 * (s + 1))) :
    n < (Y + 2 * (s + 1)) * (b - 2) := by
  nlinarith [h]

/-- `Y5 < (s+1) a` from `a Y5 ≤ n < (s+1) a²`. -/
theorem br_Y5_lt (n a Y5 s : ℤ) (ha : 0 < a)
    (hY5 : a * Y5 ≤ n) (hna : n < (s + 1) * a ^ 2) :
    Y5 + 1 ≤ (s + 1) * a := by
  by_contra hc
  push_neg at hc
  have h1 : (s + 1) * a ≤ Y5 := by
    have := Int.lt_iff_add_one_le.mp hc
    linarith
  have h2 : a * ((s + 1) * a) ≤ a * Y5 :=
    mul_le_mul_of_nonneg_left h1 ha.le
  nlinarith [h2, hY5, hna]

/-- `Y2 ≤ s b + 2s` from `b Y2 ≤ n < s (b+1)²` and `s ≤ b`. -/
theorem br_Y2_le (n b Y2 s : ℤ) (hsb : s ≤ b) (hb : 0 < b)
    (hY2 : b * Y2 ≤ n) (hnb : n < s * (b + 1) ^ 2) :
    Y2 ≤ s * b + 2 * s := by
  by_contra hc
  push_neg at hc
  have h1 : s * b + 2 * s + 1 ≤ Y2 := Int.lt_iff_add_one_le.mp hc
  have h2 : b * (s * b + 2 * s + 1) ≤ b * Y2 :=
    mul_le_mul_of_nonneg_left h1 hb.le
  nlinarith [h2, hY2, hnb, hsb]

/--
**T1 integer dispatcher.** If the row strip fired and the node stays non-empty
(`h ≥ 2` before stripping, `w ≥ 1`), the post-strip bottom-right corner `g(2)` is outside.
-/
theorem br_shifted_corner_outside
    (n a b Y2 Y5 s : ℤ) (hs : 1 ≤ s) (ha0 : 0 < a) (hsb : s ≤ b)
    (hY5 : a * Y5 ≤ n)
    (hY2 : b * Y2 ≤ n) (hY2' : n < b * (Y2 + 1))
    (hnb : n < s * (b + 1) ^ 2) (hna : n < (s + 1) * a ^ 2)
    (hh : Y2 + s * (b - a) + 2 ≤ Y5)
    (hw : Y5 + 1 ≤ Y2 + (s + 1) * (b - a)) :
    n < (Y2 + 2 * (s + 1)) * (b - 2) := by
  have hd3 : 3 ≤ b - a := by nlinarith [hh, hw]
  have hb : 0 < b := by linarith
  have hs0 : 0 ≤ s := by linarith
  have hρlt : n - b * Y2 < b := by nlinarith [hY2']
  have hρ : n - b * Y2 ≤ b - 1 := by
    have := Int.lt_iff_add_one_le.mp hρlt
    linarith
  apply br_core' n b Y2 s
  rcases le_or_gt b (8 * s + 8) with hbs | hbs
  · have hY5a := br_Y5_lt n a Y5 s ha0 hY5 hna
    have hsd : 3 * s ≤ s * (b - a) := by nlinarith [hd3, hs0]
    nlinarith [hY5a, hh, hsd, hd3, hbs, hρ]
  · have hY2b := br_Y2_le n b Y2 s hsb hb hY2 hnb
    nlinarith [hY2b, hbs, hρ]

end Sladkey
end DirichletDivisor
