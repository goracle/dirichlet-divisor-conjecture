module

public import DirichletDivisor.FrequencyLocalized.AiryIntervalEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Two real roots of `φ'`: the stretches away from the roots

With `η4 = -(3c(r1+r2)/2)`, `η3 = 3c·r1·r2` the phase derivative is `3c(x-r1)(x-r2)`, and the
curvature `6c(x-m)` changes sign at `m = (r1+r2)/2`.  Away from the roots (distance `≥ d`) the
integral is bounded by the van der Corput first-derivative bound.
-/

open Complex MeasureTheory intervalIntegral Filter Topology

namespace DirichletDivisor
namespace ThreeTen

theorem airy_stretch_gen (c η4 η3 η0 r1 r2 a b lam' : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hab : a ≤ b) (ha : 0 ≤ a) (hl : 0 < lam')
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hP : ∀ x ∈ Set.Icc a b, lam' ≤ |(x - r1) * (x - r2)|)
    (hsgn : (∀ x ∈ Set.Icc a b, 0 ≤ (x - r1) * (x - r2)) ∨
      (∀ x ∈ Set.Icc a b, (x - r1) * (x - r2) ≤ 0))
    (hcurv : (∀ x ∈ Set.Icc a b, (r1 + r2) / 2 ≤ x) ∨
      (∀ x ∈ Set.Icc a b, x ≤ (r1 + r2) / 2)) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * lam'))) := by
  have hcp : 0 < |c| := abs_pos.2 hc
  have hlam : 0 < 3 * |c| * lam' := mul_pos (mul_pos (by norm_num) hcp) hl
  have hd : ∀ x : ℝ, 3 * c * x ^ 2 + 2 * η4 * x + η3 = 3 * c * ((x - r1) * (x - r2)) := by
    intro x
    rw [hη4, hη3]
    ring
  have hd2 : ∀ x : ℝ, 6 * c * x + 2 * η4 = 6 * c * (x - (r1 + r2) / 2) := by
    intro x
    rw [hη4]
    ring
  apply airy_no_saddle_bound_two c η4 η3 η0 a b _ j hab ha hlam
  · rcases lt_or_gt_of_ne hc with hn | hp
    · rcases hsgn with hs | hs
      · right
        intro x hx
        rw [hd, abs_of_neg hn]
        have h1 := hP x hx
        rw [abs_of_nonneg (hs x hx)] at h1
        nlinarith [mul_nonneg (neg_nonneg.2 hn.le) (sub_nonneg.2 h1)]
      · left
        intro x hx
        rw [hd, abs_of_neg hn]
        have h1 := hP x hx
        rw [abs_of_nonpos (hs x hx)] at h1
        nlinarith [mul_nonneg (neg_nonneg.2 hn.le) (by linarith : 0 ≤ -((x - r1) * (x - r2)) - lam')]
    · rcases hsgn with hs | hs
      · left
        intro x hx
        rw [hd, abs_of_pos hp]
        have h1 := hP x hx
        rw [abs_of_nonneg (hs x hx)] at h1
        nlinarith [mul_nonneg hp.le (sub_nonneg.2 h1)]
      · right
        intro x hx
        rw [hd, abs_of_pos hp]
        have h1 := hP x hx
        rw [abs_of_nonpos (hs x hx)] at h1
        nlinarith [mul_nonneg hp.le (by linarith : 0 ≤ -((x - r1) * (x - r2)) - lam')]
  · rcases lt_or_gt_of_ne hc with hn | hp
    · rcases hcurv with h | h
      · right
        intro x hx
        rw [hd2]
        nlinarith [mul_nonneg (neg_nonneg.2 hn.le) (sub_nonneg.2 (h x hx))]
      · left
        intro x hx
        rw [hd2]
        nlinarith [mul_nonneg (neg_nonneg.2 hn.le) (sub_nonneg.2 (h x hx))]
    · rcases hcurv with h | h
      · left
        intro x hx
        rw [hd2]
        nlinarith [mul_nonneg hp.le (sub_nonneg.2 (h x hx))]
      · right
        intro x hx
        rw [hd2]
        nlinarith [mul_nonneg hp.le (sub_nonneg.2 (h x hx))]

/-- Left of both roots by `d`. -/
theorem airy_stretch_left (c η4 η3 η0 r1 r2 d a b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hd : 0 < d) (hr : r1 ≤ r2) (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ r1 - d) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := by
  have hP : ∀ x ∈ Set.Icc a b, 0 ≤ (x - r1) * (x - r2) := by
    intro x hx
    nlinarith [hx.2]
  refine airy_stretch_gen c η4 η3 η0 r1 r2 a b (d ^ 2) j hc hab ha (by positivity) hη4 hη3 ?_
    (Or.inl hP) (Or.inr fun x hx => by linarith [hx.2])
  intro x hx
  rw [abs_of_nonneg (hP x hx)]
  nlinarith [hx.2]

/-- Right of both roots by `d`. -/
theorem airy_stretch_right (c η4 η3 η0 r1 r2 d a b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hd : 0 < d) (hr : r1 ≤ r2) (ha : 0 ≤ a) (hab : a ≤ b) (hA : r2 + d ≤ a) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      2 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := by
  have hP : ∀ x ∈ Set.Icc a b, 0 ≤ (x - r1) * (x - r2) := by
    intro x hx
    nlinarith [hx.1]
  refine airy_stretch_gen c η4 η3 η0 r1 r2 a b (d ^ 2) j hc hab ha (by positivity) hη4 hη3 ?_
    (Or.inl hP) (Or.inl fun x hx => by linarith [hx.1])
  intro x hx
  rw [abs_of_nonneg (hP x hx)]
  nlinarith [hx.1]

/-- Between the roots, at distance `≥ d` from both: cut at the inflection point. -/
theorem airy_stretch_mid (c η4 η3 η0 r1 r2 d a b : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hd : 0 < d) (ha : 0 ≤ a) (hab : a ≤ b) (hA : r1 + d ≤ a) (hB : b ≤ r2 - d) :
    ‖∫ y in a..b, airyPhaseTerm c η4 η3 η0 j y‖ ≤
      4 * b ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := by
  have hcp : 0 < |c| := abs_pos.2 hc
  have hK : 0 ≤ 3 / (2 * Real.pi * (3 * |c| * d ^ 2)) := by positivity
  have hb0 : 0 ≤ b := ha.trans hab
  have hPle : ∀ x : ℝ, a ≤ x → x ≤ b → (x - r1) * (x - r2) ≤ 0 := by
    intro x h1 h2
    nlinarith
  have hPabs : ∀ x : ℝ, a ≤ x → x ≤ b → d ^ 2 ≤ |(x - r1) * (x - r2)| := by
    intro x h1 h2
    rw [abs_of_nonpos (hPle x h1 h2)]
    nlinarith
  have piece : ∀ a' b' : ℝ, a ≤ a' → a' ≤ b' → b' ≤ b →
      ((r1 + r2) / 2 ≤ a' ∨ b' ≤ (r1 + r2) / 2) →
      ‖∫ y in a'..b', airyPhaseTerm c η4 η3 η0 j y‖ ≤
        2 * b' ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := by
    intro a' b' h1 h2 h3 hm
    refine airy_stretch_gen c η4 η3 η0 r1 r2 a' b' (d ^ 2) j hc h2 (ha.trans h1)
      (by positivity) hη4 hη3 ?_ (Or.inr fun x hx => hPle x (h1.trans hx.1) (hx.2.trans h3)) ?_
    · intro x hx
      exact hPabs x (h1.trans hx.1) (hx.2.trans h3)
    · rcases hm with hm | hm
      · exact Or.inl fun x hx => hm.trans hx.1
      · exact Or.inr fun x hx => hx.2.trans hm
  set m := (r1 + r2) / 2 with hm
  set K := 3 / (2 * Real.pi * (3 * |c| * d ^ 2)) with hKdef
  have hbpow : 0 ≤ b ^ j := pow_nonneg hb0 j
  rcases le_total b m with h1 | h1
  · have := piece a b le_rfl hab le_rfl (Or.inr h1)
    nlinarith
  · rcases le_total m a with h2 | h2
    · have := piece a b le_rfl hab le_rfl (Or.inl h2)
      nlinarith
    · have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
      have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j)
          MeasureTheory.volume x y := fun x y => hcont.intervalIntegrable x y
      have hsplit := intervalIntegral.integral_add_adjacent_intervals (hI a m) (hI m b)
      have hmb : m ≤ b := h1
      have p1 := piece a m le_rfl h2 hmb (Or.inr le_rfl)
      have p2 := piece m b h2 h1 le_rfl (Or.inl le_rfl)
      have hm0 : 0 ≤ m := ha.trans h2
      have hmpow : m ^ j ≤ b ^ j := pow_le_pow_left₀ hm0 h1 j
      rw [← hsplit]
      calc ‖(∫ y in a..m, airyPhaseTerm c η4 η3 η0 j y) +
            ∫ y in m..b, airyPhaseTerm c η4 η3 η0 j y‖
          ≤ ‖∫ y in a..m, airyPhaseTerm c η4 η3 η0 j y‖ +
            ‖∫ y in m..b, airyPhaseTerm c η4 η3 η0 j y‖ := norm_add_le _ _
        _ ≤ 2 * m ^ j * K + 2 * b ^ j * K := add_le_add p1 p2
        _ ≤ 4 * b ^ j * K := by nlinarith [mul_le_mul_of_nonneg_right hmpow hK]


theorem norm_add5_le' (a b c d e : ℂ) :
    ‖a + b + c + d + e‖ ≤ ‖a‖ + ‖b‖ + ‖c‖ + ‖d‖ + ‖e‖ := by
  linarith [norm_add_le (a + b + c + d) e, norm_add_le (a + b + c) d,
    norm_add_le (a + b) c, norm_add_le a b]

/-- **Two-saddle assembly.** Given the two window evaluations (any evaluators, concave or convex),
the integral over `[A,B] ⊇ both windows` equals `E1 + E2` up to the window errors plus the three
stretch bounds. Windows are `[r1-U1, r1+U2]` and `[r2-V1, r2+V2]`, all radii `≥ d`. -/
theorem airy_two_saddle_assemble (c η4 η3 η0 r1 r2 d A B U1 U2 V1 V2 : ℝ) (j : ℕ)
    (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hd : 0 < d) (hr : r1 ≤ r2) (hU1 : d ≤ U1) (hU2 : d ≤ U2) (hV1 : d ≤ V1) (hV2 : d ≤ V2)
    (hA : 0 ≤ A) (hAl : A ≤ r1 - U1) (hmid : r1 + U2 ≤ r2 - V1) (hB : r2 + V2 ≤ B)
    (E1 E2 : ℂ) (ε1 ε2 : ℝ)
    (h1 : ‖(∫ y in (r1 - U1)..(r1 + U2), airyPhaseTerm c η4 η3 η0 j y) - E1‖ ≤ ε1)
    (h2 : ‖(∫ y in (r2 - V1)..(r2 + V2), airyPhaseTerm c η4 η3 η0 j y) - E2‖ ≤ ε2) :
    ‖(∫ y in A..B, airyPhaseTerm c η4 η3 η0 j y) - (E1 + E2)‖ ≤
      ε1 + ε2 + 2 * (r1 - U1) ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) +
        4 * (r2 - V1) ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) +
        2 * B ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) := by
  have hcont := airyPhaseTerm_continuous c η4 η3 η0 j
  have hI : ∀ x y : ℝ, IntervalIntegrable (airyPhaseTerm c η4 η3 η0 j)
      MeasureTheory.volume x y := fun x y => hcont.intervalIntegrable x y
  have e1 := intervalIntegral.integral_add_adjacent_intervals (hI A (r1 - U1)) (hI (r1 - U1) B)
  have e2 := intervalIntegral.integral_add_adjacent_intervals
    (hI (r1 - U1) (r1 + U2)) (hI (r1 + U2) B)
  have e3 := intervalIntegral.integral_add_adjacent_intervals
    (hI (r1 + U2) (r2 - V1)) (hI (r2 - V1) B)
  have e4 := intervalIntegral.integral_add_adjacent_intervals
    (hI (r2 - V1) (r2 + V2)) (hI (r2 + V2) B)
  have hr1 : 0 ≤ r1 := by linarith
  have hL := airy_stretch_left c η4 η3 η0 r1 r2 d A (r1 - U1) j hc hη4 hη3 hd hr hA hAl
    (by linarith)
  have hM := airy_stretch_mid c η4 η3 η0 r1 r2 d (r1 + U2) (r2 - V1) j hc hη4 hη3 hd
    (by linarith) hmid (by linarith) (by linarith)
  have hR := airy_stretch_right c η4 η3 η0 r1 r2 d (r2 + V2) B j hc hη4 hη3 hd hr
    (by linarith) hB (by linarith)
  rw [← e1, ← e2, ← e3, ← e4]
  have key := norm_add5_le'
    (∫ y in A..(r1 - U1), airyPhaseTerm c η4 η3 η0 j y)
    ((∫ y in (r1 - U1)..(r1 + U2), airyPhaseTerm c η4 η3 η0 j y) - E1)
    (∫ y in (r1 + U2)..(r2 - V1), airyPhaseTerm c η4 η3 η0 j y)
    ((∫ y in (r2 - V1)..(r2 + V2), airyPhaseTerm c η4 η3 η0 j y) - E2)
    (∫ y in (r2 + V2)..B, airyPhaseTerm c η4 η3 η0 j y)
  have hrw : ((∫ y in A..(r1 - U1), airyPhaseTerm c η4 η3 η0 j y) +
      ((∫ y in (r1 - U1)..(r1 + U2), airyPhaseTerm c η4 η3 η0 j y) +
        ((∫ y in (r1 + U2)..(r2 - V1), airyPhaseTerm c η4 η3 η0 j y) +
          ((∫ y in (r2 - V1)..(r2 + V2), airyPhaseTerm c η4 η3 η0 j y) +
            ∫ y in (r2 + V2)..B, airyPhaseTerm c η4 η3 η0 j y)))) - (E1 + E2) =
      (∫ y in A..(r1 - U1), airyPhaseTerm c η4 η3 η0 j y) +
      ((∫ y in (r1 - U1)..(r1 + U2), airyPhaseTerm c η4 η3 η0 j y) - E1) +
      (∫ y in (r1 + U2)..(r2 - V1), airyPhaseTerm c η4 η3 η0 j y) +
      ((∫ y in (r2 - V1)..(r2 + V2), airyPhaseTerm c η4 η3 η0 j y) - E2) +
      ∫ y in (r2 + V2)..B, airyPhaseTerm c η4 η3 η0 j y := by ring
  rw [hrw]
  linarith

end ThreeTen
end DirichletDivisor
