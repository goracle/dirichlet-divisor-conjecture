module

public import DirichletDivisor.FrequencyLocalized.AiryRealSaddleAuto
public import DirichletDivisor.FrequencyLocalized.AiryCloseRoots
public import DirichletDivisor.FrequencyLocalized.AiryDiscRoots

@[expose] public section

set_option linter.style.whitespace false

/-!
# Top-level Airy dispatcher (Hiary (5.27))

`AiryApprox c η4 η3 η0 j A B ε` says the oscillatory integral over `[A, B]` is within `ε` of some
explicit complex value.  Three ways to establish it, according to the discriminant of `φ'`:

* `airyApprox_noSaddle`      : `η4² < 3cη3` (no real critical point); value `0`.
* `airyApprox_closeRoots`    : two close real roots; value `0`.
* `airyApprox_saddle`        : a concave real saddle with the automatic-parameter evaluator;
  value `exp(2πiφ(y0)) · ∑ binom · (…saddleTotalApprox…)`.

`airy_saddle_data_of_roots` converts the roots of `φ'` (`c > 0`) into the saddle data
`(y0, s)` of the evaluator, and `airy_dispatch` assembles the case split.
-/

open Complex MeasureTheory intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- The Airy integral over `[A, B]` is `ε`-approximated by some complex value. -/
def AiryApprox (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε : ℝ) : Prop :=
  ∃ v : ℂ, ‖(∫ y in A..B, airyPhaseTerm c η4 η3 η0 j y) - v‖ ≤ ε

theorem airyApprox_of_small (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε : ℝ)
    (h : ‖∫ y in A..B, airyPhaseTerm c η4 η3 η0 j y‖ ≤ ε) :
    AiryApprox c η4 η3 η0 j A B ε :=
  ⟨0, by simpa using h⟩

theorem airyApprox_noSaddle (c η4 η3 η0 a b ε : ℝ) (j : ℕ) (hab : a ≤ b) (ha : 0 ≤ a)
    (hc : c ≠ 0) (hD : η4 ^ 2 < 3 * c * η3)
    (hsmall : 4 * (max (-η4 / (3 * c)) b) ^ j *
        (3 / (2 * Real.pi * ((3 * c * η3 - η4 ^ 2) / (3 * |c|)))) ≤ ε) :
    AiryApprox c η4 η3 η0 j a b ε :=
  airyApprox_of_small c η4 η3 η0 j a b ε
    ((airy_no_saddle_any c η4 η3 η0 a b j hab ha hc hD).trans hsmall)

theorem airyApprox_closeRoots (c η4 η3 η0 r1 r2 d A B ε : ℝ) (j : ℕ) (hc : c ≠ 0)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2))
    (hd : 0 < d) (hr : r1 ≤ r2) (hA : 0 ≤ A) (hAl : A ≤ r1 - d) (hB : r2 + d ≤ B)
    (hsmall : 2 * (r1 - d) ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) +
      (r2 + d) ^ j * (r2 - r1 + 2 * d) +
      2 * B ^ j * (3 / (2 * Real.pi * (3 * |c| * d ^ 2))) ≤ ε) :
    AiryApprox c η4 η3 η0 j A B ε :=
  airyApprox_of_small c η4 η3 η0 j A B ε
    ((airy_close_roots_bound c η4 η3 η0 r1 r2 d A B j hc hη4 hη3 hd hr hA hAl hB).trans hsmall)

/-- Saddle data from the roots of `φ'`: for `c > 0` the smaller root `r1` is a concave saddle
with `s = 3c(r2 − r1)/2`. -/
theorem airy_saddle_data_of_roots (c η4 η3 r1 r2 : ℝ)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2)) :
    3 * c * r1 + η4 = -(3 * c * (r2 - r1) / 2) ∧
      3 * c * r1 ^ 2 + 2 * η4 * r1 + η3 = 0 := by
  subst hη4 hη3
  constructor <;> ring

theorem airy_saddle_s_pos (c r1 r2 : ℝ) (hc : 0 < c) (hr : r1 < r2) :
    0 < 3 * c * (r2 - r1) / 2 := by
  have : 0 < r2 - r1 := by linarith
  positivity

/-- Saddle case: the auto evaluator, packaged as `AiryApprox` with the window `(y0-U1, y0+U2)`
around the smaller root `y0 = r1` of `φ'`. -/
theorem airyApprox_saddle (c η4 η3 η0 r1 r2 δ U1 U2 U ε' ε : ℝ) (j : ℕ) (hc : 0 < c)
    (hη4 : η4 = -(3 * c * (r1 + r2) / 2)) (hη3 : η3 = 3 * c * (r1 * r2)) (hr : r1 < r2)
    (hδ1 : 1 ≤ δ) (hδU : δ ≤ U1) (hδU2 : δ ≤ U2)
    (hcU : 5 * |c| * U1 ≤ 3 * c * (r2 - r1) / 2)
    (hcU2 : 3 * |c| * U2 ≤ 3 * c * (r2 - r1) / 2) (ha : 0 ≤ r1 - U1)
    (hb : 1 ≤ 2 * (2 * Real.pi * (3 * c * (r2 - r1) / 2)))
    (hpbK : 1 ≤ Real.pi * (3 * c * (r2 - r1) / 2) * δ)
    (hε' : 0 < ε') (hU1 : 1 ≤ U) (hUR : U ≤ δ * Real.sqrt 2)
    (hz : 2 * Real.pi * |c| * U ^ 3 ≤ 1)
    (hLU : satCapL j c (δ * Real.sqrt 2) ε' U ≤ Real.pi * (3 * c * (r2 - r1) / 2) * U ^ 2)
    (hB : 15 * (3 * c * (r2 - r1) / 2) + ((j : ℝ) + 3 * satNV j δ ε' + 1) *
        Real.log ((j : ℝ) + 3 * satNV j δ ε' + 1) +
      (j : ℝ) * Real.log (2 * δ) + Real.log (6 / ε') ≤
      Real.pi * (3 * c * (r2 - r1) / 2) * δ *
        (1 / Real.sqrt (8 * Real.pi * (3 * c * (r2 - r1) / 2))))
    (ht1 : 2 * (r1 - δ) ^ j * (3 / (2 * Real.pi * ((3 * c * (r2 - r1) / 2) * δ))) ≤ ε / 4)
    (ht2 : 2 * (r1 + U2) ^ j * (3 / (2 * Real.pi * ((3 * c * (r2 - r1) / 2) * δ))) ≤ ε / 4)
    (hw : (∑ i ∈ Finset.range (j + 1),
          ‖(((j.choose i : ℕ) : ℂ) * (r1 : ℂ) ^ (j - i))‖) * (2 * ε') ≤ ε / 2) :
    AiryApprox c η4 η3 η0 j (r1 - U1) (r1 + U2) ε := by
  obtain ⟨hp, hq⟩ := airy_saddle_data_of_roots c η4 η3 r1 r2 hη4 hη3
  have hs := airy_saddle_s_pos c r1 r2 hc hr
  obtain ⟨n, nE, n2, nE2, _, h⟩ :=
    airy_eval_real_saddle_auto c η4 η3 η0 r1 (3 * c * (r2 - r1) / 2) δ U1 U2 U ε' ε j hp hq hs
      hδ1 hδU hδU2 hcU hcU2 ha hb hpbK hε' hU1 hUR hz hLU hB ht1 ht2 hw
  exact ⟨_, h⟩

/-- Trichotomy input: either no real critical point or two ordered real roots. -/
theorem airy_disc_cases (c η4 η3 : ℝ) (hc : c ≠ 0) :
    η4 ^ 2 < 3 * c * η3 ∨
      ∃ r1 r2 : ℝ, r1 ≤ r2 ∧ η4 = -(3 * c * (r1 + r2) / 2) ∧ η3 = 3 * c * (r1 * r2) := by
  rcases lt_or_ge (η4 ^ 2) (3 * c * η3) with h | h
  · exact Or.inl h
  · obtain ⟨r1, r2, h12, h4, h3, _⟩ := airy_roots_of_disc c η4 η3 hc (by linarith)
    exact Or.inr ⟨r1, r2, h12, h4, h3⟩

/-- **Airy dispatcher.** If the no-critical-point case and every ordered-root case are covered,
the integral is approximable. -/
theorem airy_dispatch (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε : ℝ) (hc : c ≠ 0)
    (hno : η4 ^ 2 < 3 * c * η3 → AiryApprox c η4 η3 η0 j A B ε)
    (hroots : ∀ r1 r2 : ℝ, r1 ≤ r2 → η4 = -(3 * c * (r1 + r2) / 2) →
      η3 = 3 * c * (r1 * r2) → AiryApprox c η4 η3 η0 j A B ε) :
    AiryApprox c η4 η3 η0 j A B ε := by
  rcases airy_disc_cases c η4 η3 hc with h | ⟨r1, r2, h12, h4, h3⟩
  · exact hno h
  · exact hroots r1 r2 h12 h4 h3


/-- Threshold on the saddle strength `s` above which the real-saddle evaluator applies. -/
noncomputable def airySaddleThreshold (δ : ℝ) : ℝ :=
  max (1 / (4 * Real.pi)) (1 / (Real.pi * δ))

theorem airy_threshold_hb (s δ : ℝ) (h : airySaddleThreshold δ ≤ s) :
    1 ≤ 2 * (2 * Real.pi * s) := by
  have hπ := Real.pi_pos
  have h1 : 1 / (4 * Real.pi) ≤ s := (le_max_left _ _).trans h
  rw [div_le_iff₀ (by positivity)] at h1
  nlinarith

theorem airy_threshold_hpbK (s δ : ℝ) (hδ : 0 < δ) (h : airySaddleThreshold δ ≤ s) :
    1 ≤ Real.pi * s * δ := by
  have hπ := Real.pi_pos
  have h1 : 1 / (Real.pi * δ) ≤ s := (le_max_right _ _).trans h
  rw [div_le_iff₀ (by positivity)] at h1
  nlinarith

/-- **Dispatcher for `c > 0` with the saddle threshold.**  Three exhaustive cases: no real critical
point; two roots with strength `s = 3c(r2-r1)/2` below the threshold (degenerate regime);
two roots with `s` at or above the threshold (real-saddle evaluator applies, see
`airy_threshold_hb`, `airy_threshold_hpbK`). -/
theorem airy_dispatch_pos (c η4 η3 η0 : ℝ) (j : ℕ) (A B ε δ : ℝ) (hc : 0 < c)
    (hno : η4 ^ 2 < 3 * c * η3 → AiryApprox c η4 η3 η0 j A B ε)
    (hdeg : ∀ r1 r2 : ℝ, r1 ≤ r2 → η4 = -(3 * c * (r1 + r2) / 2) → η3 = 3 * c * (r1 * r2) →
      3 * c * (r2 - r1) / 2 < airySaddleThreshold δ → AiryApprox c η4 η3 η0 j A B ε)
    (hsad : ∀ r1 r2 : ℝ, r1 < r2 → η4 = -(3 * c * (r1 + r2) / 2) → η3 = 3 * c * (r1 * r2) →
      airySaddleThreshold δ ≤ 3 * c * (r2 - r1) / 2 → AiryApprox c η4 η3 η0 j A B ε)
    (hthr : 0 < airySaddleThreshold δ) :
    AiryApprox c η4 η3 η0 j A B ε := by
  refine airy_dispatch c η4 η3 η0 j A B ε hc.ne' hno ?_
  intro r1 r2 h12 h4 h3
  rcases lt_or_ge (3 * c * (r2 - r1) / 2) (airySaddleThreshold δ) with h | h
  · exact hdeg r1 r2 h12 h4 h3 h
  · have hlt : r1 < r2 := by
      rcases h12.lt_or_eq with h' | h'
      · exact h'
      · exfalso
        have h0 : 3 * c * (r2 - r1) / 2 = 0 := by rw [h']; ring
        linarith
    exact hsad r1 r2 hlt h4 h3 h

end ThreeTen
end DirichletDivisor
