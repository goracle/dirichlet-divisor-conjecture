module

public import DirichletDivisor.FrequencyLocalized.MordellKerGood

@[expose] public section

set_option linter.style.whitespace false

/-!
# The Mordell kernel is `GoodW` on every window (WP4 assembly)

For every `τ > 0` and every affine argument `u0 + βx` on every window `[xa, xb]`, both
`K(τ, u0+βx)` and its conjugate are `GoodW`.  Proof: windows of width `|β| w ≤ 1/20` sit in a unit
window about an integer, reached from window 0 by the step relation
`K(u) + K(u+1) = (2/√(2τ)) e(-1/8 - (u+1/2)²/(4τ))`; long windows are cut into such pieces.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

def KerP (τ u0 β xa xb : ℝ) : Prop :=
  GoodW xa xb (fun x => mordellK τ (u0 + β * x)) ∧
    GoodW xa xb (fun x => (starRingEnd ℂ) (mordellK τ (u0 + β * x)))

theorem qphase_stepA (τ u0 β : ℝ) :
    QPhase (fun x => 2 / (Real.sqrt (2 * τ) : ℂ) *
      unitPhase (-1 / 8 - (u0 + β * x + 1 / 2) ^ 2 / (4 * τ))) := by
  refine ⟨2 / (Real.sqrt (2 * τ) : ℂ), -1 / 8 - (u0 + 1 / 2) ^ 2 / (4 * τ),
    -(2 * β * (u0 + 1 / 2)) / (4 * τ), -(β ^ 2) / (4 * τ), fun x => ?_⟩
  congr 2
  ring

theorem kerP_step_down (τ u0 β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb)
    (h : KerP τ (u0 + 1) β xa xb) : KerP τ u0 β xa xb := by
  have hd := mordellK_diff1 τ hτ
  have hcont : Continuous fun x : ℝ => mordellK τ (u0 + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  refine ⟨goodW_neg_add xa xb _ _ _ hxab hcont h.1 (qphase_stepA τ u0 β) (fun x _ _ => ?_),
    goodW_neg_add xa xb _ _ _ hxab (Complex.continuous_conj.comp hcont) h.2
      (qphase_stepA τ u0 β).conj (fun x _ _ => ?_)⟩
  · have := hd (u0 + β * x)
    rw [show u0 + 1 + β * x = u0 + β * x + 1 by ring]
    linear_combination this
  · have := hd (u0 + β * x)
    show (starRingEnd ℂ) (mordellK τ (u0 + β * x)) =
      -(starRingEnd ℂ) (mordellK τ (u0 + 1 + β * x)) +
        (starRingEnd ℂ) (2 / (Real.sqrt (2 * τ) : ℂ) *
          unitPhase (-1 / 8 - (u0 + β * x + 1 / 2) ^ 2 / (4 * τ)))
    rw [show u0 + 1 + β * x = u0 + β * x + 1 by ring, ← map_neg, ← map_add]
    congr 1
    linear_combination this

theorem kerP_step_up (τ u0 β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb)
    (h : KerP τ (u0 - 1) β xa xb) : KerP τ u0 β xa xb := by
  have hd := mordellK_diff1 τ hτ
  have hcont : Continuous fun x : ℝ => mordellK τ (u0 + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  refine ⟨goodW_neg_add xa xb _ _ _ hxab hcont h.1 (qphase_stepA τ (u0 - 1) β) (fun x _ _ => ?_),
    goodW_neg_add xa xb _ _ _ hxab (Complex.continuous_conj.comp hcont) h.2
      (qphase_stepA τ (u0 - 1) β).conj (fun x _ _ => ?_)⟩
  · have := hd (u0 - 1 + β * x)
    rw [show u0 - 1 + β * x + 1 = u0 + β * x by ring] at this
    linear_combination this
  · have := hd (u0 - 1 + β * x)
    rw [show u0 - 1 + β * x + 1 = u0 + β * x by ring] at this
    show (starRingEnd ℂ) (mordellK τ (u0 + β * x)) =
      -(starRingEnd ℂ) (mordellK τ (u0 - 1 + β * x)) +
        (starRingEnd ℂ) (2 / (Real.sqrt (2 * τ) : ℂ) *
          unitPhase (-1 / 8 - (u0 - 1 + β * x + 1 / 2) ^ 2 / (4 * τ)))
    rw [← map_neg, ← map_add]
    congr 1
    linear_combination this

theorem kerP_window_nat (τ β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (n : ℕ) : ∀ u0 : ℝ, (∀ x : ℝ, xa ≤ x → x ≤ xb → |u0 + β * x - n| ≤ 1 / 2) →
      KerP τ u0 β xa xb := by
  induction n with
  | zero =>
    intro u0 h
    exact goodW_kernel_window0 τ u0 β xa xb hτ hxab hs (fun x h1 h2 => by simpa using h x h1 h2)
  | succ n ih =>
    intro u0 h
    refine kerP_step_up τ u0 β xa xb hτ hxab (ih (u0 - 1) (fun x h1 h2 => ?_))
    have := h x h1 h2
    rw [show u0 - 1 + β * x - n = u0 + β * x - ((n + 1 : ℕ) : ℝ) by push_cast; ring]
    exact this

theorem kerP_window_neg (τ β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (n : ℕ) : ∀ u0 : ℝ, (∀ x : ℝ, xa ≤ x → x ≤ xb → |u0 + β * x + n| ≤ 1 / 2) →
      KerP τ u0 β xa xb := by
  induction n with
  | zero =>
    intro u0 h
    exact goodW_kernel_window0 τ u0 β xa xb hτ hxab hs (fun x h1 h2 => by simpa using h x h1 h2)
  | succ n ih =>
    intro u0 h
    refine kerP_step_down τ u0 β xa xb hτ hxab (ih (u0 + 1) (fun x h1 h2 => ?_))
    have := h x h1 h2
    rw [show u0 + 1 + β * x + n = u0 + β * x + ((n + 1 : ℕ) : ℝ) by push_cast; ring]
    exact this

theorem kerP_window_int (τ β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb) (hs : |β| * (xb - xa) ≤ 1 / 20)
    (s : ℤ) (u0 : ℝ) (h : ∀ x : ℝ, xa ≤ x → x ≤ xb → |u0 + β * x - s| ≤ 1 / 2) :
    KerP τ u0 β xa xb := by
  rcases s with n | n
  · exact kerP_window_nat τ β xa xb hτ hxab hs n u0 (fun x h1 h2 => by simpa using h x h1 h2)
  · refine kerP_window_neg τ β xa xb hτ hxab hs (n + 1) u0 (fun x h1 h2 => ?_)
    have := h x h1 h2
    rw [show u0 + β * x + ((n + 1 : ℕ) : ℝ) = u0 + β * x - ((Int.negSucc n : ℤ) : ℝ) by
      simp [Int.negSucc_eq]; ring]
    exact this

theorem kerP_glue (τ u0 β xa xm xb : ℝ) (h1 : KerP τ u0 β xa xm) (h2 : KerP τ u0 β xm xb) :
    KerP τ u0 β xa xb :=
  ⟨goodW_glue xa xm xb _ h1.1 h2.1, goodW_glue xa xm xb _ h1.2 h2.2⟩

theorem kerP_small (τ u0 β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb)
    (hs : |β| * (xb - xa) ≤ 1 / 20) : KerP τ u0 β xa xb := by
  set U : ℝ := u0 + β * xa with hU
  set s : ℤ := round U with hsdef
  have hUs : |U - s| ≤ 1 / 2 := abs_sub_round U
  have hUs' := abs_le.mp hUs
  have hw0 := sub_nonneg.2 hxab
  have hsub : ∀ a b : ℝ, xa ≤ a → a ≤ b → b ≤ xb → |β| * (b - a) ≤ 1 / 20 := by
    intro a b ha hab hb
    have : b - a ≤ xb - xa := by linarith
    exact (mul_le_mul_of_nonneg_left this (abs_nonneg β)).trans hs
  rcases lt_trichotomy β 0 with hneg | hzero | hpos
  · have hb : -(1 / 20) ≤ β * (xb - xa) := by
      have : |β| * (xb - xa) = -(β * (xb - xa)) := by rw [abs_of_neg hneg]; ring
      linarith
    by_cases hall : -(1 / 2) ≤ u0 + β * xb - s
    · refine kerP_window_int τ β xa xb hτ hxab hs s u0 (fun x h1 h2 => ?_)
      have hx : β * x ≤ β * xa := mul_le_mul_of_nonpos_left h1 hneg.le
      have hx2 : β * xb ≤ β * x := mul_le_mul_of_nonpos_left h2 hneg.le
      rw [abs_le]; constructor <;> linarith
    · push_neg at hall
      set xs : ℝ := xa + (s - 1 / 2 - U) / β with hxs
      have hxe : β * (xs - xa) = s - 1 / 2 - U := by
        have hb0 : β ≠ 0 := hneg.ne
        rw [hxs]; field_simp; ring
      have hxs1 : xa ≤ xs := by
        by_contra hc; push_neg at hc; nlinarith
      have hxs2 : xs ≤ xb := by
        by_contra hc; push_neg at hc; nlinarith
      have hux : u0 + β * xs = s - 1 / 2 := by linarith
      refine kerP_glue τ u0 β xa xs xb
        (kerP_window_int τ β xa xs hτ hxs1 (hsub _ _ le_rfl hxs1 hxs2) s u0 (fun x h1 h2 => ?_))
        (kerP_window_int τ β xs xb hτ hxs2 (hsub _ _ hxs1 hxs2 le_rfl) (s - 1) u0 (fun x h1 h2 => ?_))
      · have hx : β * x ≤ β * xa := mul_le_mul_of_nonpos_left h1 hneg.le
        have hx2 : β * xs ≤ β * x := mul_le_mul_of_nonpos_left h2 hneg.le
        rw [abs_le]; constructor <;> linarith
      · have hx : β * x ≤ β * xs := mul_le_mul_of_nonpos_left h1 hneg.le
        have hx2 : β * xb ≤ β * x := mul_le_mul_of_nonpos_left h2 hneg.le
        rw [abs_le]; constructor <;> push_cast <;> linarith
  · subst hzero
    exact kerP_window_int τ 0 xa xb hτ hxab hs s u0 (fun x _ _ => by simpa [hU] using hUs)
  · have hb : β * (xb - xa) ≤ 1 / 20 := by
      have : |β| * (xb - xa) = β * (xb - xa) := by rw [abs_of_pos hpos]
      linarith
    by_cases hall : u0 + β * xb - s ≤ 1 / 2
    · refine kerP_window_int τ β xa xb hτ hxab hs s u0 (fun x h1 h2 => ?_)
      have hx : β * xa ≤ β * x := mul_le_mul_of_nonneg_left h1 hpos.le
      have hx2 : β * x ≤ β * xb := mul_le_mul_of_nonneg_left h2 hpos.le
      rw [abs_le]; constructor <;> linarith
    · push_neg at hall
      set xs : ℝ := xa + (s + 1 / 2 - U) / β with hxs
      have hxe : β * (xs - xa) = s + 1 / 2 - U := by
        have hb0 : β ≠ 0 := hpos.ne'
        rw [hxs]; field_simp; ring
      have hxs1 : xa ≤ xs := by
        by_contra hc; push_neg at hc; nlinarith
      have hxs2 : xs ≤ xb := by
        by_contra hc; push_neg at hc; nlinarith
      have hux : u0 + β * xs = s + 1 / 2 := by linarith
      refine kerP_glue τ u0 β xa xs xb
        (kerP_window_int τ β xa xs hτ hxs1 (hsub _ _ le_rfl hxs1 hxs2) s u0 (fun x h1 h2 => ?_))
        (kerP_window_int τ β xs xb hτ hxs2 (hsub _ _ hxs1 hxs2 le_rfl) (s + 1) u0 (fun x h1 h2 => ?_))
      · have hx : β * xa ≤ β * x := mul_le_mul_of_nonneg_left h1 hpos.le
        have hx2 : β * x ≤ β * xs := mul_le_mul_of_nonneg_left h2 hpos.le
        rw [abs_le]; constructor <;> linarith
      · have hx : β * xs ≤ β * x := mul_le_mul_of_nonneg_left h1 hpos.le
        have hx2 : β * x ≤ β * xb := mul_le_mul_of_nonneg_left h2 hpos.le
        rw [abs_le]; constructor <;> push_cast <;> linarith

theorem kerP_all (τ u0 β xa xb : ℝ) (hτ : 0 < τ) (hxab : xa ≤ xb) : KerP τ u0 β xa xb := by
  obtain ⟨n, hn⟩ := exists_nat_ge (20 * (|β| * (xb - xa)))
  induction n generalizing xa with
  | zero =>
    exact kerP_small τ u0 β xa xb hτ hxab (by
      have : (0 : ℝ) ≤ |β| * (xb - xa) := by have := sub_nonneg.2 hxab; positivity
      simp at hn; linarith)
  | succ n ih =>
    by_cases hβ : β = 0
    · exact kerP_small τ u0 β xa xb hτ hxab (by simp [hβ])
    · have hβp : 0 < |β| := abs_pos.2 hβ
      set xm : ℝ := xa + 1 / (20 * |β|) with hxm
      by_cases hle : xb ≤ xm
      · exact kerP_small τ u0 β xa xb hτ hxab (by
          have : |β| * (xb - xa) ≤ |β| * (1 / (20 * |β|)) :=
            mul_le_mul_of_nonneg_left (by linarith) hβp.le
          have h2 : |β| * (1 / (20 * |β|)) = 1 / 20 := by field_simp
          linarith)
      · push_neg at hle
        have hpos : 0 < 1 / (20 * |β|) := by positivity
        have hxa : xa ≤ xm := by rw [hxm]; linarith
        refine kerP_glue τ u0 β xa xm xb
          (kerP_small τ u0 β xa xm hτ hxa (by
            rw [hxm, add_sub_cancel_left]
            have h2 : |β| * (1 / (20 * |β|)) = 1 / 20 := by field_simp
            exact h2.le))
          (ih xm hle.le ?_)
        have h2 : |β| * (1 / (20 * |β|)) = 1 / 20 := by field_simp
        have : |β| * (xb - xm) = |β| * (xb - xa) - 1 / 20 := by
          rw [hxm]; linear_combination (-1) * h2
        push_cast at hn
        linarith

end ThreeTen
end DirichletDivisor
