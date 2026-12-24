module

public import DirichletDivisor.FrequencyLocalized.QuadI1Region
public import DirichletDivisor.FrequencyLocalized.QuadI2Region
public import DirichletDivisor.FrequencyLocalized.YSplitClosed
public import DirichletDivisor.FrequencyLocalized.ApproxThree

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.5 for `β ≤ L`: the packaged three-piece evaluation

`ysplit_closed` cuts `[0, K₁]` into `[0, lo] ∪ [lo, hi] ∪ [hi, K₁]`, where the pole `α₁ - θy` stays
*far* on the two outer windows and *near* on the middle one.  `quad_I1_region` evaluates a far
window, `quad_I2_region_closed` a near one, and `approx_three_adjacent` adds the three.  Each window
can collapse to a point — for `α₁ < D` the left one does, for `α₁ > θK₁ + D` the right one, and for
`θK₁ < D` the middle can — and `approx_window_or_degenerate` discharges those cases, which is why
the three bounds coming out of `ysplit_closed` are conditional.

The assembly itself never looks at the sign of `θ`: the region lemmas need only `|θ| = 1`.  So
`lemma55_small_beta_core` takes the split points and their three conditional bounds as hypotheses,
and the sign enters only through which split lemma feeds it — `ysplit_closed` for `θ > 0`,
`ysplit_closed_neg` for `θ < 0`.  `lemma55_small_beta_abs` joins the two under `|θ| = 1`.

The two error aggregates are named here (`i1RegionErr`, `i2RegionErr`) purely so the statements stay
readable; they unfold definitionally to the bounds the region lemmas produce.
-/

namespace DirichletDivisor
namespace ThreeTen

open scoped BigOperators

/-- Total error of the `P`-window `I₁` partition of `[A, B]`. -/
noncomputable def i1RegionErr (α1 θ β w δ A B : ℝ) (j R m P : ℕ) : ℝ :=
  ∑ k ∈ Finset.range P,
    i1WindowErr α1 θ β w δ (((B - A) / (P : ℝ)) / 2) (max |A| |B|)
      (uniformCentre A B P k) j R m ((B - A) / (P : ℝ))

/-- Total error of the `I₂` evaluation of a window of length `len`. -/
noncomputable def i2RegionErr (β w p q Y ρ ε : ℝ) (j T N : ℕ) (len : ℝ) : ℝ :=
  (Y ^ j * i2XErr β w ρ T N) * len +
    ((⌊w⌋₊ : ℝ) + 1) * Real.exp (2 * Real.pi * |β| * (1 + w) ^ 2) *
      (ε * Real.exp (2 * Real.pi * (|q| + |p|)))

/-! ## Nonnegativity of the two error aggregates

Needed because a degenerate window is closed by `approx_degenerate`, whose bound is `0 ≤ e`.
`positivity` cannot do these on its own: `w`, `Y`, `ρ` and `ε` are variables whose sign it has no
way to see, so the nonnegativity hypotheses are threaded by hand. -/

theorem i1WindowErr_nonneg (α1 θ β w δ Y Y0 t0 : ℝ) (j R m : ℕ) (len : ℝ)
    (hw : 0 ≤ w) (hδ : 0 ≤ δ) (hY : 0 ≤ Y) (hY0 : 0 ≤ Y0) (hlen : 0 ≤ len) :
    0 ≤ i1WindowErr α1 θ β w δ Y Y0 t0 j R m len := by
  have key : ∀ (d : ℝ) (r : ℕ),
      0 ≤ ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
        (Y0 ^ j * (((2 * r + 1 : ℕ) : ℝ) *
          (4 / |d|) ^ (2 * r + 1 - 1) *
          (2 * (Y / |d|) ^ m / |d|))) := by
    intro d r
    have h1 : (0:ℝ) ≤ (4 / |d|) ^ (2 * r + 1 - 1) :=
      pow_nonneg (div_nonneg (by norm_num) (abs_nonneg d)) _
    have h2 : (0:ℝ) ≤ (Y / |d|) ^ m := pow_nonneg (div_nonneg hY (abs_nonneg d)) m
    have h3 : (0:ℝ) ≤ 2 * (Y / |d|) ^ m / |d| :=
      div_nonneg (by linarith) (abs_nonneg d)
    have h4 : (0:ℝ) ≤ ((2 * r + 1 : ℕ) : ℝ) := Nat.cast_nonneg _
    exact mul_nonneg (norm_nonneg _)
      (mul_nonneg (pow_nonneg hY0 j) (mul_nonneg (mul_nonneg h4 h1) h3))
  have h0 : 0 ≤ Y0 ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * len :=
    mul_nonneg (mul_nonneg (pow_nonneg hY0 j)
      (mul_nonneg (div_nonneg (norm_nonneg _) (pow_nonneg hδ _)) hw)) hlen
  unfold i1WindowErr
  exact add_nonneg h0
    (Finset.sum_nonneg fun r _ => mul_nonneg (add_nonneg (key _ r) (key _ r)) hlen)

theorem i1RegionErr_nonneg (α1 θ β w δ A B : ℝ) (j R m P : ℕ)
    (hw : 0 ≤ w) (hδ : 0 ≤ δ) (hAB : A ≤ B) :
    0 ≤ i1RegionErr α1 θ β w δ A B j R m P := by
  have hlen : (0:ℝ) ≤ (B - A) / (P : ℝ) := div_nonneg (by linarith) (Nat.cast_nonneg _)
  have hY0 : (0:ℝ) ≤ max |A| |B| := le_trans (abs_nonneg A) (le_max_left _ _)
  exact Finset.sum_nonneg fun k _ =>
    i1WindowErr_nonneg _ _ _ _ _ _ _ _ _ _ _ _ hw hδ (by linarith) hY0 hlen

theorem i2XErr_nonneg (β w ρ : ℝ) (T N : ℕ) (hw : 0 ≤ w) (hρ : 0 ≤ ρ) :
    0 ≤ i2XErr β w ρ T N := by
  unfold i2XErr
  have h0 : 0 ≤ w * (2 * (2 * Real.pi * |β| * w ^ 2) ^ T / (T.factorial : ℝ)) :=
    mul_nonneg hw (div_nonneg (by positivity) (Nat.cast_nonneg _))
  refine add_nonneg h0 (Finset.sum_nonneg fun t _ => ?_)
  have hpN : (0:ℝ) ≤ (2 * Real.pi * ρ) ^ N := pow_nonneg (mul_nonneg (by positivity) hρ) N
  have h1 : (0:ℝ) ≤ 2 * (2 * Real.pi * ρ) ^ N / (N.factorial : ℝ) :=
    div_nonneg (by linarith) (Nat.cast_nonneg _)
  have h2 : (0:ℝ) ≤ (w + 1) ^ (2 * t) := pow_nonneg (by linarith) _
  exact mul_nonneg (norm_nonneg _) (mul_nonneg (by positivity) (mul_nonneg h2 h1))

theorem i2RegionErr_nonneg (β w p q Y ρ ε : ℝ) (j T N : ℕ) (len : ℝ)
    (hw : 0 ≤ w) (hρ : 0 ≤ ρ) (hε : 0 ≤ ε) (hY : 0 ≤ Y) (hlen : 0 ≤ len) :
    0 ≤ i2RegionErr β w p q Y ρ ε j T N len := by
  unfold i2RegionErr
  refine add_nonneg
    (mul_nonneg (mul_nonneg (pow_nonneg hY j) (i2XErr_nonneg β w ρ T N hw hρ)) hlen) ?_
  exact mul_nonneg (mul_nonneg (by positivity) (Real.exp_pos _).le)
    (mul_nonneg hε (Real.exp_pos _).le)

/-! ## The assembly, for any split -/

/-- **Lemma 5.5 in the range `β ≤ L`, given a split.**

The cubic-phase integral against the inner quadratic integral is evaluated over the whole range
`[0, K₁]`: the two far windows by the `I₁` expansion, the near window by the `I₂` moment expansion.
`hA` is the Airy contract — the `(5.27)` evaluator on *every* subwindow of `[0, K₁]`, which
`airyApprox_bounded_sel` supplies — and `hPK` the single partition hypothesis, `K₁/P ≤ δ`, which
dominates the per-window requirement on both outer windows, since `lo ≤ K₁` and `K₁ - hi ≤ K₁`.

Nothing here constrains the sign of `θ`, so the same statement serves both signs. -/
theorem lemma55_small_beta_core (c η4 η3 η0 α1 θ β w δ K1 ε lo hi : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hε : 0 ≤ ε) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1)
    (hlo0 : 0 ≤ lo) (hlohi : lo ≤ hi) (hhiK : hi ≤ K1)
    (hL : 0 < lo → ∀ y ∈ Set.Icc (0 : ℝ) lo, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hRt : hi < K1 → ∀ y ∈ Set.Icc hi K1, δ + 2 * |β| * w ≤ |α1 - θ * y|)
    (hM : lo < hi → ∀ y ∈ Set.Icc lo hi, |α1 - θ * y| ≤ δ + 2 * |β| * w)
    (hA : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K1 → ∀ (r : ℝ) (i : ℕ),
      AiryApprox c η4 (η3 + r * (-θ)) (η0 + r * α1) (j + i) a b ε) :
    ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
      i1RegionErr α1 θ β w δ 0 lo j R m P +
        i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) +
        i1RegionErr α1 θ β w δ hi K1 j R m P := by
  have hδ0 : (0:ℝ) ≤ δ := by linarith
  have hβw : (0:ℝ) ≤ 2 * |β| * w := mul_nonneg (by positivity) hw
  have hD0 : (0:ℝ) ≤ δ + 2 * |β| * w := by linarith
  have hPpos : (0:ℝ) < (P : ℝ) := by exact_mod_cast hP
  -- `K₁ ≤ δP`, the form the per-window partition hypothesis needs.
  have hKP : K1 ≤ δ * (P : ℝ) := by
    first
    | exact (div_le_iff hPpos).mp hPK
    | exact (div_le_iff₀ hPpos).mp hPK
  -- The left window `[0, lo]`.
  have hleft : ∃ v : ℂ, ‖(∫ y in (0:ℝ)..lo, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
      i1RegionErr α1 θ β w δ 0 lo j R m P := by
    refine approx_window_or_degenerate _ 0 lo _ hlo0
      (i1RegionErr_nonneg α1 θ β w δ 0 lo j R m P hw hδ0 hlo0) ?_
    intro hpos
    have hh : (lo - 0) / (P : ℝ) ≤ δ := by
      first
      | rw [div_le_iff hPpos]
      | rw [div_le_iff₀ hPpos]
      linarith
    exact quad_I1_region c η4 η3 η0 α1 θ β w δ 0 lo j R m P hθ1 hlo0 hw hδ1 hP (hL hpos) hh
  -- The right window `[hi, K₁]`.
  have hright : ∃ v : ℂ, ‖(∫ y in hi..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
      i1RegionErr α1 θ β w δ hi K1 j R m P := by
    refine approx_window_or_degenerate _ hi K1 _ hhiK
      (i1RegionErr_nonneg α1 θ β w δ hi K1 j R m P hw hδ0 hhiK) ?_
    intro hpos
    have hh : (K1 - hi) / (P : ℝ) ≤ δ := by
      first
      | rw [div_le_iff hPpos]
      | rw [div_le_iff₀ hPpos]
      linarith
    exact quad_I1_region c η4 η3 η0 α1 θ β w δ hi K1 j R m P hθ1 hhiK hw hδ1 hP
      (hRt hpos) hh
  -- The middle window `[lo, hi]`.
  have hmid : ∃ v : ℂ, ‖(∫ y in lo..hi, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
      i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) := by
    refine approx_window_or_degenerate _ lo hi _ hlohi
      (i2RegionErr_nonneg β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo)
        hw hD0 hε hK (by linarith)) ?_
    intro hlt
    have hY : ∀ y ∈ Set.Icc lo hi, |y| ≤ K1 := by
      intro y hy
      have h1 : lo ≤ y := hy.1
      have h2 : y ≤ hi := hy.2
      rw [abs_of_nonneg (by linarith)]
      linarith
    have hρ : ∀ y ∈ Set.Icc lo hi, |α1 + (-θ) * y| ≤ δ + 2 * |β| * w := by
      intro y hy
      have h := hM hlt y hy
      rw [show α1 + (-θ) * y = α1 - θ * y from by ring]
      exact h
    have hmid0 := quad_I2_region_closed c η4 η3 η0 β w α1 (-θ) lo hi K1
      (δ + 2 * |β| * w) ε j T N hlohi hw hY hρ hT hN hε
      (hA lo hi hlo0 hlohi hhiK)
    have hcongr : (∫ y in lo..hi, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 + (-θ) * y) β (x : ℂ)) =
        (∫ y in lo..hi, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) := by
      refine intervalIntegral.integral_congr ?_
      intro y _
      simp only
      rw [show α1 + (-θ) * y = α1 - θ * y from by ring]
    rw [hcongr] at hmid0
    exact hmid0
  -- Add the three adjacent windows.
  exact approx_three_adjacent _ 0 lo hi K1 _ _ _
    (quad_I1_hi1 c η4 η3 η0 α1 θ β w 0 lo j)
    (quad_I1_hi1 c η4 η3 η0 α1 θ β w lo hi j)
    (quad_I1_hi1 c η4 η3 η0 α1 θ β w hi K1 j)
    hleft hmid hright

/-! ## The two signs, and the two joined -/

/-- **Lemma 5.5 for `β ≤ L`, positive slope.** -/
theorem lemma55_small_beta (c η4 η3 η0 α1 θ β w δ K1 ε : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hθ : 0 < θ) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hε : 0 ≤ ε) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1)
    (hA : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K1 → ∀ (r : ℝ) (i : ℕ),
      AiryApprox c η4 (η3 + r * (-θ)) (η0 + r * α1) (j + i) a b ε) :
    ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧
      hi - lo ≤ 2 * (δ + 2 * |β| * w) / |θ| ∧
      ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
        i1RegionErr α1 θ β w δ 0 lo j R m P +
          i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) +
          i1RegionErr α1 θ β w δ hi K1 j R m P := by
  have hδ0 : (0:ℝ) ≤ δ := by linarith
  have hβw : (0:ℝ) ≤ 2 * |β| * w := mul_nonneg (by positivity) hw
  have hD0 : (0:ℝ) ≤ δ + 2 * |β| * w := by linarith
  obtain ⟨lo, hi, hlo0, hlohi, hhiK, hlen, hL, hRt, hM⟩ :=
    ysplit_closed K1 α1 θ (δ + 2 * |β| * w) hK hθ hD0
  refine ⟨lo, hi, hlo0, hlohi, hhiK, ?_, ?_⟩
  · rw [abs_of_pos hθ]
    exact hlen
  · exact lemma55_small_beta_core c η4 η3 η0 α1 θ β w δ K1 ε lo hi j R m P T N
      hθ1 hK hw hδ1 hP hε hPK hT hN hlo0 hlohi hhiK hL hRt hM hA

/-- **Lemma 5.5 for `β ≤ L`, negative slope.**  Same statement; only the split lemma changes. -/
theorem lemma55_small_beta_neg (c η4 η3 η0 α1 θ β w δ K1 ε : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hθ : θ < 0) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hε : 0 ≤ ε) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1)
    (hA : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K1 → ∀ (r : ℝ) (i : ℕ),
      AiryApprox c η4 (η3 + r * (-θ)) (η0 + r * α1) (j + i) a b ε) :
    ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧
      hi - lo ≤ 2 * (δ + 2 * |β| * w) / |θ| ∧
      ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
        i1RegionErr α1 θ β w δ 0 lo j R m P +
          i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) +
          i1RegionErr α1 θ β w δ hi K1 j R m P := by
  have hδ0 : (0:ℝ) ≤ δ := by linarith
  have hβw : (0:ℝ) ≤ 2 * |β| * w := mul_nonneg (by positivity) hw
  have hD0 : (0:ℝ) ≤ δ + 2 * |β| * w := by linarith
  obtain ⟨lo, hi, hlo0, hlohi, hhiK, hlen, hL, hRt, hM⟩ :=
    ysplit_closed_neg K1 α1 θ (δ + 2 * |β| * w) hK hθ hD0
  refine ⟨lo, hi, hlo0, hlohi, hhiK, ?_, ?_⟩
  · rw [abs_of_neg hθ]
    exact hlen
  · exact lemma55_small_beta_core c η4 η3 η0 α1 θ β w δ K1 ε lo hi j R m P T N
      hθ1 hK hw hδ1 hP hε hPK hT hN hlo0 hlohi hhiK hL hRt hM hA

/-- **Lemma 5.5 for `β ≤ L`, either slope.**  With `|θ| = 1` the near window has length at most
`2(δ + 2|β|w)`, whichever way `θ` points. -/
theorem lemma55_small_beta_abs (c η4 η3 η0 α1 θ β w δ K1 ε : ℝ) (j R m P T N : ℕ)
    (hθ1 : |θ| = 1) (hK : 0 ≤ K1) (hw : 0 ≤ w) (hδ1 : 1 ≤ δ) (hP : 0 < P)
    (hε : 0 ≤ ε) (hPK : K1 / (P : ℝ) ≤ δ)
    (hT : 4 * Real.pi * |β| * w ^ 2 ≤ (T : ℝ) + 1)
    (hN : 4 * Real.pi * (δ + 2 * |β| * w) ≤ (N : ℝ) + 1)
    (hA : ∀ a b : ℝ, 0 ≤ a → a ≤ b → b ≤ K1 → ∀ (r : ℝ) (i : ℕ),
      AiryApprox c η4 (η3 + r * (-θ)) (η0 + r * α1) (j + i) a b ε) :
    ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧
      hi - lo ≤ 2 * (δ + 2 * |β| * w) ∧
      ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
        i1RegionErr α1 θ β w δ 0 lo j R m P +
          i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) +
          i1RegionErr α1 θ β w δ hi K1 j R m P := by
  have hne : θ ≠ 0 := by
    intro h
    rw [h, abs_zero] at hθ1
    norm_num at hθ1
  have hsplit : ∃ lo hi : ℝ, 0 ≤ lo ∧ lo ≤ hi ∧ hi ≤ K1 ∧
      hi - lo ≤ 2 * (δ + 2 * |β| * w) / |θ| ∧
      ∃ v : ℂ, ‖(∫ y in (0:ℝ)..K1, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - v‖ ≤
        i1RegionErr α1 θ β w δ 0 lo j R m P +
          i2RegionErr β w α1 (-θ) K1 (δ + 2 * |β| * w) ε j T N (hi - lo) +
          i1RegionErr α1 θ β w δ hi K1 j R m P := by
    rcases lt_or_gt_of_ne hne with hneg | hpos
    · exact lemma55_small_beta_neg c η4 η3 η0 α1 θ β w δ K1 ε j R m P T N
        hθ1 hneg hK hw hδ1 hP hε hPK hT hN hA
    · exact lemma55_small_beta c η4 η3 η0 α1 θ β w δ K1 ε j R m P T N
        hθ1 hpos hK hw hδ1 hP hε hPK hT hN hA
  obtain ⟨lo, hi, hlo0, hlohi, hhiK, hlen, hv⟩ := hsplit
  rw [hθ1, div_one] at hlen
  exact ⟨lo, hi, hlo0, hlohi, hhiK, hlen, hv⟩

end ThreeTen
end DirichletDivisor
