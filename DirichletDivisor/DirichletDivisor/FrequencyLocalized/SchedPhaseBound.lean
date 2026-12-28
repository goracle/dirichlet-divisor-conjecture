module

public import DirichletDivisor.FrequencyLocalized.QuadBandSize
public import DirichletDivisor.FrequencyLocalized.MordellLeafSum
public import DirichletDivisor.FrequencyLocalized.QuadRemZeroValue
public import DirichletDivisor.FrequencyLocalized.ThetaRemBound
public import DirichletDivisor.FrequencyLocalized.QuadSeparation

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase-sum sizes of the schedule

Bounds for the linear and quadratic phase coefficients `pfxQ.2.2.1`, `pfxQ.2.2.2` accumulated over
the first `l` levels, in terms of `|α₀| n₀` and `n₀`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem state_alpha_le (s0 : RecipState) (n0 l : ℕ) (hl : 0 < schedLens s0 n0 l) :
    |(schedStates s0 l).2.1| ≤ |s0.2.1| * n0 := by
  have h := alpha_len_le s0 n0 l
  have h1 : (1 : ℝ) ≤ schedLens s0 n0 l := by exact_mod_cast hl
  exact (le_mul_of_one_le_right (abs_nonneg _) h1).trans h

theorem phase_lin_le (z a t n : ℝ) (hz : |z| ≤ 1 / 2) (hn : 0 ≤ n) (ht : 1 ≤ 2 * n * |t|) :
    |-(2 * z * a) / (4 * t)| ≤ |a| * n / 2 := by
  have hp : 0 < |t| := by
    rcases (abs_nonneg t).lt_or_eq with h | h
    · exact h
    · rw [← h] at ht; simp at ht; linarith
  have e : |-(2 * z * a) / (4 * t)| = 2 * |z| * |a| / (4 * |t|) := by
    rw [abs_div, abs_neg, abs_mul, abs_mul, abs_mul]
    norm_num [abs_of_pos]
  rw [e, div_le_iff₀ (by positivity)]
  have h1 : 2 * |z| * |a| ≤ |a| := by nlinarith [abs_nonneg a]
  have h2 : |a| ≤ |a| * (2 * n * |t|) := le_mul_of_one_le_right (abs_nonneg _) ht
  nlinarith

theorem phase_quad_le (a t n : ℝ) (hn : 0 ≤ n) (ht : 1 ≤ 2 * n * |t|) :
    |-(a ^ 2) / (4 * t)| ≤ a ^ 2 * n / 2 := by
  have hp : 0 < |t| := by
    rcases (abs_nonneg t).lt_or_eq with h | h
    · exact h
    · rw [← h] at ht; simp at ht; linarith
  have e : |-(a ^ 2) / (4 * t)| = |a| ^ 2 / (4 * |t|) := by
    rw [abs_div, abs_neg, abs_pow, abs_mul]
    norm_num [abs_of_pos]
  rw [e, div_le_iff₀ (by positivity)]
  have h2 : |a| ^ 2 ≤ |a| ^ 2 * (2 * n * |t|) := le_mul_of_one_le_right (by positivity) ht
  rw [← sq_abs a]
  nlinarith

theorem coeffQ_lin_le (s0 : RecipState) (n0 L j : ℕ) (hj : j < L) (hL : 0 < schedLens s0 n0 L) :
    |(coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1| ≤
      (|s0.2.1| * n0) * n0 / 2 := by
  have hj0 : 0 < schedLens s0 n0 j := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hj.le)
  have hα := state_alpha_le s0 n0 j hj0
  have hz := schedLevel_z'_abs_le (schedStates s0 j)
  have ht := tau_lower s0 n0 L j hj hL
  have h := phase_lin_le _ (schedStates s0 j).2.1 ((schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) n0 hz
    (Nat.cast_nonneg _) ht
  have e : (coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.1 =
      -(2 * (schedLevel (schedStates s0 j)).z' (schedStates s0 j) * (schedStates s0 j).2.1) /
        (4 * (schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) := by
    unfold coeffQ; split_ifs <;> rfl
  rw [e]
  refine h.trans ?_
  have : (0 : ℝ) ≤ n0 := Nat.cast_nonneg _
  nlinarith [mul_le_mul_of_nonneg_right hα this]

theorem coeffQ_quad_le (s0 : RecipState) (n0 L j : ℕ) (hj : j < L) (hL : 0 < schedLens s0 n0 L) :
    |(coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.2| ≤
      (|s0.2.1| * n0) ^ 2 * n0 / 2 := by
  have hj0 : 0 < schedLens s0 n0 j := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hj.le)
  have hα := state_alpha_le s0 n0 j hj0
  have ht := tau_lower s0 n0 L j hj hL
  have h := phase_quad_le (schedStates s0 j).2.1 ((schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) n0
    (Nat.cast_nonneg _) ht
  have e : (coeffQ (schedLevel (schedStates s0 j)) (schedStates s0 j)).2.2.2 =
      -((schedStates s0 j).2.1 ^ 2) / (4 * (schedLevel (schedStates s0 j)).τ' (schedStates s0 j)) := by
    unfold coeffQ; split_ifs <;> rfl
  rw [e]
  refine h.trans ?_
  have : (0 : ℝ) ≤ n0 := Nat.cast_nonneg _
  have h2 : (schedStates s0 j).2.1 ^ 2 ≤ (|s0.2.1| * n0) ^ 2 := by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hα 2
  nlinarith [mul_le_mul_of_nonneg_right h2 this]

theorem pfx_lin_le (s0 : RecipState) (n0 L l : ℕ) (hl : l ≤ L) (hL : 0 < schedLens s0 n0 L) :
    |(pfxQ s0 l).2.2.1| ≤ l * ((|s0.2.1| * n0) * n0 / 2) := by
  unfold pfxQ
  simp only
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc _ ≤ ∑ _j ∈ range l, ((|s0.2.1| * n0) * n0 / 2) :=
        Finset.sum_le_sum (fun j hj => coeffQ_lin_le s0 n0 L j
          (lt_of_lt_of_le (Finset.mem_range.1 hj) hl) hL)
    _ = _ := by simp

theorem pfx_quad_le (s0 : RecipState) (n0 L l : ℕ) (hl : l ≤ L) (hL : 0 < schedLens s0 n0 L) :
    |(pfxQ s0 l).2.2.2| ≤ l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) := by
  unfold pfxQ
  simp only
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc _ ≤ ∑ _j ∈ range l, ((|s0.2.1| * n0) ^ 2 * n0 / 2) :=
        Finset.sum_le_sum (fun j hj => coeffQ_quad_le s0 n0 L j
          (lt_of_lt_of_le (Finset.mem_range.1 hj) hl) hL)
    _ = _ := by simp

theorem lvKT1_b1_le (d : RecipLevel) (st : RecipState) (m n : ℕ) (A N : ℝ) (hα : |st.2.1| ≤ A) (hn : (n : ℝ) ≤ N)
    (hN : 0 ≤ N) : |(lvKT1 d st m n).b1| ≤ (N + 1) * A := by
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  have h1 : |(n : ℝ) - 1 / 2| ≤ N + 1 := by
    rw [abs_le]; constructor <;> linarith
  have hA : 0 ≤ A := (abs_nonneg _).trans hα
  unfold lvKT1
  split_ifs
  · simp only [btPos, abs_mul]
    exact mul_le_mul h1 hα (abs_nonneg _) (by linarith)
  · simp only [btNeg, abs_neg, abs_mul, abs_neg]
    exact mul_le_mul h1 hα (abs_nonneg _) (by linarith)

theorem lvKT1_b2 (d : RecipLevel) (st : RecipState) (m n : ℕ) : (lvKT1 d st m n).b2 = 0 := by
  unfold lvKT1; split_ifs <;> rfl

theorem lvTerm_phase_le (s0 : RecipState) (n0 L l : ℕ) (hl : l < L) (hL : 0 < schedLens s0 n0 L) :
    (|(lvTerm1 s0 n0 l).b1| ≤ l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ∧
      |(lvTerm1 s0 n0 l).b2| ≤ l * ((|s0.2.1| * n0) ^ 2 * n0 / 2)) ∧
    (|(lvTerm2 s0 l).b1| ≤ l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ∧
      |(lvTerm2 s0 l).b2| ≤ l * ((|s0.2.1| * n0) ^ 2 * n0 / 2)) := by
  have hj0 : 0 < schedLens s0 n0 l := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)
  have hα := state_alpha_le s0 n0 l hj0
  have h1 := pfx_lin_le s0 n0 L l hl.le hL
  have h2 := pfx_quad_le s0 n0 L l hl.le hL
  have hnl : (schedLens s0 n0 (l + 1) : ℝ) ≤ n0 := by
    have := schedLens_le s0 n0 (l + 1)
    have h6 : ((2 ^ (l + 1) * schedLens s0 n0 (l + 1) : ℕ) : ℝ) ≤ n0 := by exact_mod_cast this
    push_cast at h6
    have h5 : (1 : ℝ) ≤ 2 ^ (l + 1) := one_le_pow₀ (by norm_num)
    nlinarith [Nat.cast_nonneg (α := ℝ) (schedLens s0 n0 (l + 1))]
  have hnl' : (schedLens s0 n0 l : ℝ) ≤ n0 := by
    have := schedLens_le s0 n0 l
    have h6 : ((2 ^ l * schedLens s0 n0 l : ℕ) : ℝ) ≤ n0 := by exact_mod_cast this
    push_cast at h6
    have h5 : (1 : ℝ) ≤ 2 ^ l := one_le_pow₀ (by norm_num)
    nlinarith [Nat.cast_nonneg (α := ℝ) (schedLens s0 n0 l)]
  have hn0 : (0 : ℝ) ≤ n0 := Nat.cast_nonneg _
  have k1 := lvKT1_b1_le (schedLevel (schedStates s0 l)) (schedStates s0 l) (schedLens s0 n0 (l + 1))
    (schedLens s0 n0 l) _ _ hα hnl' hn0
  have k0 := lvKT1_b1_le (schedLevel (schedStates s0 l)) (schedStates s0 l) 0 0 _ _ hα
    (by simp : ((0 : ℕ) : ℝ) ≤ n0) hn0
  have k0' : |(lvKT1 (schedLevel (schedStates s0 l)) (schedStates s0 l) 0 0).b1| ≤ (n0 + 1) * (|s0.2.1| * n0) := k0
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · show |(pfxQ s0 l).2.2.1 + (lvKT1 _ _ _ _).b1| ≤ _
    exact (abs_add_le _ _).trans (add_le_add h1 k1)
  · show |(pfxQ s0 l).2.2.2 + (lvKT1 _ _ _ _).b2| ≤ _
    rw [lvKT1_b2, add_zero]; exact h2
  · show |(pfxQ s0 l).2.2.1 + (lvKT1 _ _ _ _).b1| ≤ _
    exact (abs_add_le _ _).trans (add_le_add h1 k0')
  · show |(pfxQ s0 l).2.2.2 + (lvKT1 _ _ _ _).b2| ≤ _
    rw [lvKT1_b2, add_zero]; exact h2

/-- The size `Aα` of the three moment numerators of `winSz3_P`. -/
noncomputable def alphaBound (q1 q2 η B1 B2 X : ℝ) : ℝ := |q1| + B1 + 2 * (|q2| + B2 + |η|) * X

theorem alpha_args_le (q1 q2 η b1 b2 xa xb B1 B2 X : ℝ) (hb1 : |b1| ≤ B1) (hb2 : |b2| ≤ B2)
    (hxa : |xa| ≤ X) (hxb : |xb| ≤ X) :
    |(q1 + b1) - 2 * (-(q2 + b2)) * xa| ≤ alphaBound q1 q2 η B1 B2 X ∧
    |2 * (q2 + b2) * xb - (-(q1 + b1))| ≤ alphaBound q1 q2 η B1 B2 X ∧
    |(q1 + b1) - 2 * (-(-η)) * xa| ≤ alphaBound q1 q2 η B1 B2 X := by
  unfold alphaBound
  have hX : 0 ≤ X := (abs_nonneg _).trans hxa
  have hB2 : 0 ≤ B2 := (abs_nonneg _).trans hb2
  have h0 : |q1 + b1| ≤ |q1| + B1 := (abs_add_le _ _).trans (by linarith)
  have h2 : |q2 + b2| ≤ |q2| + B2 := (abs_add_le _ _).trans (by linarith)
  have p1 : |2 * (-(q2 + b2)) * xa| ≤ 2 * (|q2| + B2 + |η|) * X := by
    rw [abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have := mul_le_mul h2 hxa (abs_nonneg _) (add_nonneg (abs_nonneg _) hB2)
    nlinarith [abs_nonneg η, abs_nonneg (q2 + b2), abs_nonneg xa]
  have p2 : |2 * (q2 + b2) * xb| ≤ 2 * (|q2| + B2 + |η|) * X := by
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have := mul_le_mul h2 hxb (abs_nonneg _) (add_nonneg (abs_nonneg _) hB2)
    nlinarith [abs_nonneg η, abs_nonneg (q2 + b2), abs_nonneg xb]
  have p3 : |2 * (-(-η)) * xa| ≤ 2 * (|q2| + B2 + |η|) * X := by
    rw [abs_mul, abs_mul, neg_neg, abs_of_pos (by norm_num : (0:ℝ) < 2)]
    have := mul_le_mul (le_refl |η|) hxa (abs_nonneg _) (abs_nonneg _)
    nlinarith [abs_nonneg q2, abs_nonneg xa, hb2, abs_nonneg b2]
  refine ⟨?_, ?_, ?_⟩
  · calc _ ≤ |q1 + b1| + |2 * (-(q2 + b2)) * xa| := abs_sub _ _
      _ ≤ _ := by linarith
  · calc _ ≤ |2 * (q2 + b2) * xb| + |-(q1 + b1)| := abs_sub _ _
      _ ≤ _ := by rw [abs_neg]; linarith
  · calc _ ≤ |q1 + b1| + |2 * (-(-η)) * xa| := abs_sub _ _
      _ ≤ _ := by linarith

/-- **Per-window size `S`**: every subwindow `[ra, rb] ⊆ [xa, xb]` of a term with controlled data. -/
theorem winSz3_window_le (τ : ℝ) (γ : ℂ) (b1 b2 q1 q2 β η δ xa xb ra rb : ℝ) (b : ℕ) (hτ : 0 < τ)
    (hxa : xa ≤ ra) (hab : ra ≤ rb) (hrb : rb ≤ xb)
    (Bq : ℝ) (hq2 : q2 + b2 ≠ 0) (hη : η ≠ 0) (hB1 : 1 / |q2 + b2| ≤ Bq) (hB3 : 1 / |η| ≤ Bq)
    (Γ Bβ B1 B2 : ℝ) (bmax : ℕ) (hγ : ‖γ‖ ≤ Γ) (hβ : |β| ≤ Bβ) (hb1 : |b1| ≤ B1) (hb2 : |b2| ≤ B2)
    (hb : b ≤ bmax) :
    winSz3 τ γ b1 b2 q1 q2 β η δ ra rb b ≤
      winSzBound τ δ Γ Bβ (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax := by
  have hX : ∀ x, xa ≤ x → x ≤ xb → |x| ≤ max |xa| |xb| := fun x h1 h2 =>
    abs_le.2 ⟨by
      have := neg_abs_le xa; have := le_max_left |xa| |xb|; linarith [abs_nonneg xa],
      by have := le_abs_self xb; have := le_max_right |xa| |xb|; linarith⟩
  have ha := alpha_args_le q1 q2 η b1 b2 ra rb B1 B2 (max |xa| |xb|) hb1 hb2
    (hX ra hxa (hab.trans hrb)) (hX rb (hxa.trans hab) hrb)
  exact winSz3_le_bound τ γ b1 b2 q1 q2 β η δ ra rb b hτ hab _ Bq (xb - xa) (by linarith)
    ha.1 ha.2.1 ha.2.2 hq2 hη hB1 hB3 Γ Bβ bmax hγ hβ hb

/-- **`ktErr` coefficient bound with explicit `S` and `M`.** -/
theorem ktErr_coef_bound (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (Bq Γ Bβ B1 B2 M : ℝ) (bmax : ℕ) (hτ : 0 < τ) (hδ : 0 < δ) (hxab : xa ≤ xb)
    (hq2 : q2 + t.b2 ≠ 0) (hη : η ≠ 0) (hB1 : 1 / |q2 + t.b2| ≤ Bq) (hB3 : 1 / |η| ≤ Bq)
    (hγ : ‖t.γ‖ ≤ Γ) (hβ : |t.β| ≤ Bβ) (hb1 : |t.b1| ≤ B1) (hb2 : |t.b2| ≤ B2)
    (hM1 : 0 < t.β → (((csOf τ).W * NOf t.u0 t.β xa xb : ℕ) : ℝ) ≤ M)
    (hM2 : ¬ 0 < t.β → t.β < 0 → (((csOf τ).W * NOf (-t.u0) (-t.β) xa xb : ℕ) : ℝ) ≤ M) (hM3 : 1 ≤ M)
    (hband1 : 0 < t.β → ∀ i < (csOf τ).W * NOf t.u0 t.β xa xb,
      (nOf t.u0 t.β xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax)
    (hband2 : ¬ 0 < t.β → t.β < 0 → ∀ i < (csOf τ).W * NOf (-t.u0) (-t.β) xa xb,
      (nOf (-t.u0) (-t.β) xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax)
    (hband3 : ¬ 0 < t.β → ¬ t.β < 0 → (⌊t.u0 + 1 / 2⌋).natAbs ≤ bmax) :
    CoefLe (fun e eA => ktErr τ t q0 q1 q2 c K xa xb e eA δ η j R m)
      (M * winSzBound τ δ Γ Bβ (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax)
      (M * (2 * winSzBound τ δ Γ Bβ (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax)) := by
  have hS0 : 0 ≤ winSzBound τ δ Γ Bβ (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax := by
    have hΓ : 0 ≤ Γ := (norm_nonneg _).trans hγ
    have hB0 : 0 ≤ Bβ := (abs_nonneg _).trans hβ
    unfold winSzBound
    have := mordellCoeffAmp_nonneg (2 * τ) δ
    have hs : 0 ≤ 2 / Real.sqrt (2 * τ) := by positivity
    positivity
  refine ktErr_coef_sized τ t q0 q1 q2 c K xa xb δ η j R m _ M hS0 hM1 hM2 hM3 hτ hδ hxab ?_ ?_ ?_
  · intro hβp i hi
    have hm := rSub_mem (csOf τ) t.u0 t.β xa xb (nOf t.u0 t.β xa) i hxab
    have hm1 := rSub_mem (csOf τ) t.u0 t.β xa xb (nOf t.u0 t.β xa) (i + 1) hxab
    have hmo := rSub_mono (csOf τ) t.u0 t.β xa xb (nOf t.u0 t.β xa) i hβp
    exact winSz3_window_le τ t.γ t.b1 t.b2 q1 q2 _ η δ xa xb _ _ _ hτ hm.1 hmo hm1.2 Bq hq2 hη hB1 hB3
      Γ Bβ B1 B2 bmax hγ (by rw [abs_intB]; exact hβ) hb1 hb2 (hband1 hβp i (Finset.mem_range.1 hi))
  · intro hn hβn i hi
    have hβ' : 0 < -t.β := by linarith
    have hm := rSub_mem (csOf τ) (-t.u0) (-t.β) xa xb (nOf (-t.u0) (-t.β) xa) i hxab
    have hm1 := rSub_mem (csOf τ) (-t.u0) (-t.β) xa xb (nOf (-t.u0) (-t.β) xa) (i + 1) hxab
    have hmo := rSub_mono (csOf τ) (-t.u0) (-t.β) xa xb (nOf (-t.u0) (-t.β) xa) i hβ'
    exact winSz3_window_le τ t.γ t.b1 t.b2 q1 q2 _ η δ xa xb _ _ _ hτ hm.1 hmo hm1.2 Bq hq2 hη hB1 hB3
      Γ Bβ B1 B2 bmax hγ (by rw [abs_intB, abs_neg]; exact hβ) hb1 hb2 (hband2 hn hβn i (Finset.mem_range.1 hi))
  · intro hn hβn
    have hz : t.β = 0 := by linarith [not_lt.1 hn, not_lt.1 hβn]
    have hb0 : intB ⌊t.u0 + 1 / 2⌋ 0 = 0 := by unfold intB; split_ifs <;> simp
    exact winSz3_window_le τ t.γ t.b1 t.b2 q1 q2 _ η δ xa xb xa xb _ hτ le_rfl hxab le_rfl Bq hq2 hη hB1 hB3
      Γ Bβ B1 B2 bmax hγ (by rw [hb0, abs_zero]; exact (abs_nonneg _).trans hβ) hb1 hb2 (hband3 hn hβn)

theorem termBands_hband (τ : ℝ) (t : KTd) (xa xb : ℝ) (bmax : ℕ) (hb : TermBands t xa xb bmax) :
    (0 < t.β → ∀ i < (csOf τ).W * NOf t.u0 t.β xa xb,
      (nOf t.u0 t.β xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax) ∧
    (¬ 0 < t.β → t.β < 0 → ∀ i < (csOf τ).W * NOf (-t.u0) (-t.β) xa xb,
      (nOf (-t.u0) (-t.β) xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax) ∧
    (¬ 0 < t.β → ¬ t.β < 0 → (⌊t.u0 + 1 / 2⌋).natAbs ≤ bmax) := by
  have hbd : ∀ (u β : ℝ), (nOf u β xa).natAbs + NOf u β xa xb ≤ bmax →
      ∀ i < (csOf τ).W * NOf u β xa xb, (nOf u β xa + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs ≤ bmax := by
    intro u β hb i hi
    have : i / (csOf τ).W < NOf u β xa xb := Nat.div_lt_of_lt_mul hi
    have h := Int.natAbs_add_le (nOf u β xa) ((i / (csOf τ).W : ℕ) : ℤ)
    simp only [Int.natAbs_natCast] at h
    omega
  exact ⟨fun hp => hbd _ _ (hb.1 hp), fun hp hn => hbd _ _ (hb.2.1 hn), fun hp hn => hb.2.2 (by linarith [not_lt.1 hp, not_lt.1 hn])⟩

/-- Per-level `S` (depends on the level's `τ'`). -/
noncomputable def levelS (s0 : RecipState) (n0 : ℕ) (l : ℕ) (δ q1 q2 η Bq B1 B2 xa xb : ℝ) (bmax : ℕ) : ℝ :=
  winSzBound |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| δ (Real.sqrt n0 / 2) (|s0.2.1| * n0)
    (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax

theorem levelS_nonneg (s0 : RecipState) (n0 : ℕ) (l : ℕ) (δ q1 q2 η Bq B1 B2 xa xb : ℝ) (bmax : ℕ)
    (hl : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    0 ≤ levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax := by
  unfold levelS winSzBound
  have h := mordellCoeffAmp_nonneg (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) δ
  have hs : 0 ≤ 2 / Real.sqrt (2 * |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) := by positivity
  positivity

/-- **Schedule remainder coefficient bound** with explicit `A = M · Σ_l S_l`. -/
theorem schedRemErr_coef_bound (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (Bq B1 B2 M : ℝ) (hxab : xa ≤ xb) (hδ : 0 < δ) (hL : 0 < schedLens s0 n0 L)
    (hη : η ≠ 0) (hB3 : 1 / |η| ≤ Bq)
    (hq1 : ∀ l < L, q2 + (lvTerm1 s0 n0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm1 s0 n0 l).b2| ≤ Bq)
    (hq2 : ∀ l < L, q2 + (lvTerm2 s0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm2 s0 l).b2| ≤ Bq)
    (hB1 : ∀ l < L, l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ≤ B1)
    (hB2 : ∀ l < L, l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) ≤ B2)
    (hM3 : 1 ≤ M)
    (hM1 : ∀ l < L, (0 < (lvTerm1 s0 n0 l).β →
        (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf (lvTerm1 s0 n0 l).u0 (lvTerm1 s0 n0 l).β xa xb : ℕ) : ℝ) ≤ M) ∧
      (¬ 0 < (lvTerm1 s0 n0 l).β → (lvTerm1 s0 n0 l).β < 0 →
        (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf (-(lvTerm1 s0 n0 l).u0) (-(lvTerm1 s0 n0 l).β) xa xb : ℕ) : ℝ) ≤ M))
    (hM2 : ∀ l < L, (0 < (lvTerm2 s0 l).β →
        (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf (lvTerm2 s0 l).u0 (lvTerm2 s0 l).β xa xb : ℕ) : ℝ) ≤ M) ∧
      (¬ 0 < (lvTerm2 s0 l).β → (lvTerm2 s0 l).β < 0 →
        (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf (-(lvTerm2 s0 l).u0) (-(lvTerm2 s0 l).β) xa xb : ℕ) : ℝ) ≤ M)) :
    CoefLe (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m)
      (L * ((M * ∑ l ∈ range L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb
          ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊) +
        (M * ∑ l ∈ range L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb
          ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊)))
      (L * (2 * (M * ∑ l ∈ range L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb
          ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊) +
        2 * (M * ∑ l ∈ range L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb
          ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊))) := by
  set bmax : ℕ := ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊ with hbmax
  set A : ℝ := M * ∑ l ∈ range L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax with hA
  have hM0 : 0 ≤ M := by linarith
  have hτl : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := fun l hl => by
    have := tau_lower s0 n0 L l hl hL
    rcases (abs_nonneg ((schedLevel (schedStates s0 l)).τ' (schedStates s0 l))).lt_or_eq with h | h
    · exact h
    · rw [← h] at this; simp at this; linarith
  have hSl : ∀ l < L, M * levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax ≤ A := fun l hl => by
    rw [hA]
    apply mul_le_mul_of_nonneg_left _ hM0
    exact Finset.single_le_sum (f := fun l => levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax)
      (fun i hi => levelS_nonneg s0 n0 i δ q1 q2 η Bq B1 B2 xa xb bmax (hτl i (Finset.mem_range.1 hi)))
      (Finset.mem_range.2 hl)
  have key : ∀ l < L, ∀ (t : KTd), (|t.u0| ≤ 2 * n0 + 2 ∧ |t.β| ≤ |s0.2.1| * n0) →
      ‖t.γ‖ ≤ Real.sqrt n0 / 2 → |t.b1| ≤ B1 → |t.b2| ≤ B2 →
      q2 + t.b2 ≠ 0 → 1 / |q2 + t.b2| ≤ Bq →
      (0 < t.β → (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf t.u0 t.β xa xb : ℕ) : ℝ) ≤ M) →
      (¬ 0 < t.β → t.β < 0 → (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf (-t.u0) (-t.β) xa xb : ℕ) : ℝ) ≤ M) →
      CoefLe (fun e eA => ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| t q0 q1 q2 c K xa xb e eA δ η j R m)
        A (2 * A) := by
    intro l hl t ht hγ hb1 hb2 hq hB hm1 hm2
    have hbands := termBands_of_bounds t xa xb _ _ hxab ht.1 ht.2
    have hh := termBands_hband |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| t xa xb _ hbands
    have := ktErr_coef_bound |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| t q0 q1 q2 c K xa xb δ η j R m
      Bq (Real.sqrt n0 / 2) (|s0.2.1| * n0) B1 B2 M bmax (hτl l hl) hδ hxab hq hη hB hB3 hγ ht.2 hb1 hb2
      hm1 hm2 hM3 hh.1 hh.2.1 hh.2.2
    have h0 := hSl l hl
    unfold levelS at h0
    exact this.mono h0 (by linarith)
  have hΓ : ∀ l < L, ‖(lvTerm1 s0 n0 l).γ‖ ≤ Real.sqrt n0 / 2 ∧ ‖(lvTerm2 s0 l).γ‖ ≤ Real.sqrt n0 / 2 :=
    fun l hl => lvTerm_gamma_le s0 n0 l _ (prefix_abs_le s0 n0 l
      (lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)))
  refine schedRemErr_coef_sized s0 n0 L q0 q1 q2 c K xa xb δ η j R m A ?_
  intro l hl
  have hl' := Finset.mem_range.1 hl
  have hb := lvTerm_bounds s0 n0 L l hl' hL
  have hp := lvTerm_phase_le s0 n0 L l hl' hL
  refine ⟨key l hl' _ hb.1 (hΓ l hl').1 ((hp.1.1).trans (hB1 l hl')) ((hp.1.2).trans (hB2 l hl'))
    (hq1 l hl').1 (hq1 l hl').2 (hM1 l hl').1 (hM1 l hl').2,
    key l hl' _ hb.2 (hΓ l hl').2 ((hp.2.1).trans (hB1 l hl')) ((hp.2.2).trans (hB2 l hl'))
    (hq2 l hl').1 (hq2 l hl').2 (hM2 l hl').1 (hM2 l hl').2⟩

theorem winCount_anti (τ τ' β β' xa xb : ℝ) (hτ : 0 < τ) (h : τ ≤ τ') (hβ : |β| ≤ |β'|) (hx : xa ≤ xb) :
    winCount τ' β xa xb ≤ winCount τ β' xa xb := by
  unfold winCount
  have hA : 0 < edgeA (2 * τ) := edgeA_pos _ (by linarith)
  have hAm : edgeA (2 * τ) ≤ edgeA (2 * τ') := by
    unfold edgeA
    have := Real.sqrt_le_sqrt (show 2 * τ ≤ 2 * τ' by linarith)
    linarith
  have hm : min (edgeA (2 * τ)) (1 / 20) ≤ min (edgeA (2 * τ')) (1 / 20) := min_le_min hAm le_rfl
  have hm0 : 0 < min (edgeA (2 * τ)) (1 / 20) := lt_min hA (by norm_num)
  have hl : Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ')) (1 / 20))) ≤
      Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20))) := by
    apply Real.logb_le_logb_of_le (by norm_num) (one_div_pos.2 (by linarith))
    exact one_div_le_one_div_of_le (by linarith) (by linarith)
  have hc := Nat.ceil_mono hl
  have hn : ((2 * (⌈Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ')) (1 / 20)))⌉₊ + 7) : ℕ) : ℝ) ≤
      ((2 * (⌈Real.logb (5 / 4) (1 / (5 * min (edgeA (2 * τ)) (1 / 20)))⌉₊ + 7) : ℕ) : ℝ) := by
    exact_mod_cast (by omega)
  have hw : 0 ≤ xb - xa := by linarith
  have h2 : |β| * (xb - xa) + 2 ≤ |β'| * (xb - xa) + 2 := by nlinarith
  exact mul_le_mul hn h2 (by positivity) (Nat.cast_nonneg _)

theorem poleM_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') (hδ : 0 < δ) : poleM σ' δ ≤ poleM σ δ := by
  unfold poleM
  have hs := Real.sqrt_pos.2 h0
  have hs' : Real.sqrt σ ≤ Real.sqrt σ' := Real.sqrt_le_sqrt h
  have : Real.log (12 / (δ * Real.sqrt σ')) ≤ Real.log (12 / (δ * Real.sqrt σ)) := by
    apply Real.log_le_log (by have := lt_of_lt_of_le hs hs'; positivity)
    exact div_le_div_of_nonneg_left (by norm_num) (by positivity) (mul_le_mul_of_nonneg_left hs' hδ.le)
  have hc := Nat.ceil_mono this
  exact max_le_max le_rfl hc

theorem mordellNmax_anti (σ σ' δ : ℝ) (h0 : 0 < σ) (h : σ ≤ σ') (hδ : 0 < δ) :
    mordellNmax σ' δ ≤ mordellNmax σ δ := by
  unfold mordellNmax
  have hA : 0 < edgeA σ := edgeA_pos σ h0
  have hAle : edgeA σ ≤ edgeA σ' := by
    unfold edgeA
    have := Real.sqrt_le_sqrt h
    linarith
  have e1 : edgeNDy (edgeA σ') δ ≤ edgeNDy (edgeA σ) δ := by
    unfold edgeNDy
    exact max_le_max le_rfl (dyadicDeg_anti _ _ δ hA hAle hδ)
  have e2 := poleM_anti σ σ' δ h0 h hδ
  have e3 : poleSelN σ' δ ≤ poleSelN σ δ := by
    unfold poleSelN poleCm
    exact max_le_max le_rfl (by have := poleM_anti σ σ' (δ / (2 * (poleCn δ : ℝ) + 1)) h0 h
                                  (by have := poleCn_pos δ; positivity); omega)
  have e4 := edgeNstar_mono σ σ' δ h0 h hδ
  omega

theorem mordellLeafR_sigma_anti (σ σ' δ β ρ : ℝ) (n n' : ℕ) (h0 : 0 < σ) (h : σ ≤ σ') (h2 : σ' ≤ 1 / 2)
    (hρ : 0 ≤ ρ) (hn : n' ≤ n) :
    mordellLeafR σ' δ β ρ n' ≤ mordellLeafR σ δ β ρ n := by
  unfold mordellLeafR
  have hY : mordellYmax σ' δ = mordellYmax σ δ := rfl
  have hs := Real.sqrt_pos.2 h0
  have hs' : Real.sqrt σ ≤ Real.sqrt σ' := Real.sqrt_le_sqrt h
  have hpi := Real.pi_pos
  have hnn : (n' : ℝ) ≤ n := by exact_mod_cast hn
  have hb : 0 ≤ |β| * ρ := by positivity
  have h0' : 0 < σ' := lt_of_lt_of_le h0 h
  have hq : (1 : ℝ) ≤ 2 / (Real.pi * σ) := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith [Real.pi_lt_d2, Real.pi_gt_three]
  have hq' : (1 : ℝ) ≤ 2 / (Real.pi * σ') := by
    rw [le_div_iff₀ (by positivity)]
    nlinarith [Real.pi_lt_d2, Real.pi_gt_three]
  rw [max_eq_right hq, max_eq_right hq', hY]
  refine max_le_max le_rfl (max_le_max ?_ ?_)
  · apply div_le_div₀ (by positivity) (by have := mul_le_mul_of_nonneg_right hnn hb; linarith) hs hs'
  · have ea : σ = Real.sqrt σ ^ 2 := (Real.sq_sqrt h0.le).symm
    have ea' : σ' = Real.sqrt σ' ^ 2 := (Real.sq_sqrt (by linarith)).symm
    set a := Real.sqrt σ with ha
    set a' := Real.sqrt σ' with ha'
    have hap : 0 < a' := lt_of_lt_of_le hs hs'
    have e1 : 2 * Real.pi * (2 / (Real.pi * σ)) = 4 / a ^ 2 := by rw [ea]; field_simp; ring
    have e2 : 2 * Real.pi * (2 / (Real.pi * σ')) = 4 / a' ^ 2 := by rw [ea']; field_simp; ring
    rw [e1, e2]
    have hb' : 0 ≤ (n : ℝ) * (|β| * ρ) := by positivity
    have t1 : 4 / a' ^ 2 * (a' / 16) ≤ 4 / a ^ 2 * (a / 16) := by
      have : 4 / a' ^ 2 * (a' / 16) = 1 / (4 * a') := by field_simp; ring
      have h2' : 4 / a ^ 2 * (a / 16) = 1 / (4 * a) := by field_simp; ring
      rw [this, h2']
      exact one_div_le_one_div_of_le (by positivity) (by linarith)
    have t2 : 4 / a' ^ 2 * (n' * (|β| * ρ)) ≤ 4 / a ^ 2 * (n * (|β| * ρ)) := by
      have : 4 / a' ^ 2 ≤ 4 / a ^ 2 := div_le_div_of_nonneg_left (by norm_num) (by positivity) (by nlinarith)
      have h5 : (n' : ℝ) * (|β| * ρ) ≤ n * (|β| * ρ) := mul_le_mul_of_nonneg_right hnn hb
      exact mul_le_mul this h5 (by positivity) (by positivity)
    nlinarith [t1, t2]

theorem winSzBound_anti (τ τ' δ Γ Bβ P : ℝ) (bmax : ℕ) (hτ : 0 < τ) (h : τ ≤ τ') (h2 : 2 * τ' ≤ 1 / 2)
    (hδ : 0 < δ) (hΓ : 0 ≤ Γ) (hB : 0 ≤ Bβ) (hP : 0 ≤ P) :
    winSzBound τ' δ Γ Bβ P bmax ≤ winSzBound τ δ Γ Bβ P bmax := by
  unfold winSzBound
  have hN : mordellNmax (2 * τ') δ ≤ mordellNmax (2 * τ) δ :=
    mordellNmax_anti _ _ δ (by linarith) (by linarith) hδ
  have hNr : ((mordellNmax (2 * τ') δ : ℕ) : ℝ) ≤ mordellNmax (2 * τ) δ := by exact_mod_cast hN
  have hR := mordellLeafR_sigma_anti (2 * τ) (2 * τ') δ Bβ P _ _ (by linarith) (by linarith) h2 hP hN
  have hm : max 1 (mordellLeafR (2 * τ') δ Bβ P (mordellNmax (2 * τ') δ)) ≤
      max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ)) := max_le_max le_rfl hR
  have hm1 : (1 : ℝ) ≤ max 1 (mordellLeafR (2 * τ') δ Bβ P (mordellNmax (2 * τ') δ)) := le_max_left _ _
  have hp1 := pow_le_pow_left₀ (by linarith) hm (mordellNmax (2 * τ') δ)
  have hp2 : max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ)) ^ mordellNmax (2 * τ') δ ≤
      max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ)) ^ mordellNmax (2 * τ) δ :=
    pow_le_pow_right₀ (le_trans hm1 hm) hN
  have hpp := hp1.trans hp2
  have hAm := mordellCoeffAmp_anti (2 * τ) (2 * τ') δ (by linarith) (by linarith) hδ
  have hA0 := mordellCoeffAmp_nonneg (2 * τ') δ
  have hn0 : (0 : ℝ) ≤ mordellNmax (2 * τ') δ := Nat.cast_nonneg _
  have hs : 2 / Real.sqrt (2 * τ') ≤ 2 / Real.sqrt (2 * τ) :=
    div_le_div_of_nonneg_left (by norm_num) (Real.sqrt_pos.2 (by linarith)) (Real.sqrt_le_sqrt (by linarith))
  have hpw : 0 ≤ max 1 (mordellLeafR (2 * τ') δ Bβ P (mordellNmax (2 * τ') δ)) ^ mordellNmax (2 * τ') δ := by positivity
  have hnn : (mordellNmax (2 * τ') δ : ℝ) * mordellNmax (2 * τ') δ ≤ (mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ :=
    mul_le_mul hNr hNr hn0 (Nat.cast_nonneg _)
  have hq : (mordellNmax (2 * τ') δ : ℝ) * mordellNmax (2 * τ') δ *
        max 1 (mordellLeafR (2 * τ') δ Bβ P (mordellNmax (2 * τ') δ)) ^ mordellNmax (2 * τ') δ ≤
      (mordellNmax (2 * τ) δ : ℝ) * mordellNmax (2 * τ) δ *
        max 1 (mordellLeafR (2 * τ) δ Bβ P (mordellNmax (2 * τ) δ)) ^ mordellNmax (2 * τ) δ :=
    mul_le_mul hnn hpp hpw (by positivity)
  have hq' := mul_le_mul hAm hq (by positivity) (mordellCoeffAmp_nonneg _ _)
  have h1 := mul_le_mul_of_nonneg_left hq' hΓ
  have h3 : (bmax : ℝ) * (Γ * (2 / Real.sqrt (2 * τ'))) ≤ bmax * (Γ * (2 / Real.sqrt (2 * τ))) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hs hΓ) (Nat.cast_nonneg _)
  linarith

/-- Each level's `S` is bounded by the value at the smallest admissible `τ = 1/(2 n0)`. -/
theorem levelS_le (s0 : RecipState) (n0 L l : ℕ) (δ q1 q2 η Bq B1 B2 xa xb : ℝ) (bmax : ℕ)
    (hl : l < L) (hL : 0 < schedLens s0 n0 L) (hδ : 0 < δ) (hn : 0 < n0)
    (hΓ : 0 ≤ Real.sqrt n0 / 2) (hB : 0 ≤ |s0.2.1| * n0)
    (hP : 0 ≤ rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) :
    levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax ≤
      winSzBound (1 / (2 * n0)) δ (Real.sqrt n0 / 2) (|s0.2.1| * n0)
        (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax := by
  have hn' : (0 : ℝ) < n0 := by exact_mod_cast hn
  have h1 := tau_lower s0 n0 L l hl hL
  have h4 := schedLevel_τ'_abs_le (schedStates s0 l)
  unfold levelS
  apply winSzBound_anti _ _ δ _ _ _ _ (by positivity) _ (by linarith) hδ hΓ hB hP
  rw [div_le_iff₀ (by positivity)]; nlinarith

/-- Window-count `M` for any term of level `l`: bounded by `winCount` at `τ = 1/(2 n0)`. -/
theorem windowCount_le (s0 : RecipState) (n0 L l : ℕ) (u β xa xb Bβ : ℝ)
    (hl : l < L) (hL : 0 < schedLens s0 n0 L) (hn : 0 < n0) (hxab : xa ≤ xb)
    (hβp : 0 < β) (hβ : |β| ≤ Bβ) :
    (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W * NOf u β xa xb : ℕ) : ℝ) ≤
      winCount (1 / (2 * n0)) Bβ xa xb := by
  have hn' : (0 : ℝ) < n0 := by exact_mod_cast hn
  have h1 := tau_lower s0 n0 L l hl hL
  have h4 := schedLevel_τ'_abs_le (schedStates s0 l)
  have hτ : 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := by
    rcases (abs_nonneg ((schedLevel (schedStates s0 l)).τ' (schedStates s0 l))).lt_or_eq with h | h
    · exact h
    · rw [← h] at h1; simp at h1; linarith
  refine (csW_NOf_le _ u β xa xb hτ hβp hxab).trans (winCount_anti (1 / (2 * n0)) _ β Bβ xa xb
    (by positivity) ?_ (hβ.trans (le_abs_self _)) hxab)
  rw [div_le_iff₀ (by positivity)]; nlinarith

/-- **WP5 final coefficient bound**: explicit `A, B` for `schedRemErr` at any `δ > 0`. -/
theorem schedRemErr_coef_final (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (Bq B1 B2 : ℝ) (hxab : xa ≤ xb) (hδ : 0 < δ) (hL : 0 < schedLens s0 n0 L) (hL0 : 0 < L) (hn : 0 < n0)
    (hη : η ≠ 0) (hB3 : 1 / |η| ≤ Bq)
    (hq1 : ∀ l < L, q2 + (lvTerm1 s0 n0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm1 s0 n0 l).b2| ≤ Bq)
    (hq2 : ∀ l < L, q2 + (lvTerm2 s0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm2 s0 l).b2| ≤ Bq)
    (hB1 : ∀ l < L, l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ≤ B1)
    (hB2 : ∀ l < L, l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) ≤ B2)
    (hP : 0 ≤ rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) :
    ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧ CoefLe (fun e eA => schedRemErr s0 n0 L q0 q1 q2 c K xa xb e eA δ η j R m) A B := by
  set bmax : ℕ := ⌈(2 * n0 + 2) + 3 * (|s0.2.1| * n0) * (|xa| + |xb|) + 4⌉₊ with hbmax
  set S0 := winSzBound (1 / (2 * n0)) δ (Real.sqrt n0 / 2) (|s0.2.1| * n0)
    (rhoP (alphaBound q1 q2 η B1 B2 (max |xa| |xb|)) Bq (xb - xa)) bmax with hS0
  set M : ℝ := max 1 (winCount (1 / (2 * n0)) (|s0.2.1| * n0) xa xb) with hM
  have hM0 : 0 ≤ M := le_trans zero_le_one (le_max_left _ _)
  have hn' : (0 : ℝ) < n0 := by exact_mod_cast hn
  have hl0 : 0 < L := hL0
  have hτl : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := fun l hl => by
    have := tau_lower s0 n0 L l hl hL
    rcases (abs_nonneg ((schedLevel (schedStates s0 l)).τ' (schedStates s0 l))).lt_or_eq with h | h
    · exact h
    · rw [← h] at this; simp at this; linarith
  have hΓ : (0 : ℝ) ≤ Real.sqrt n0 / 2 := by positivity
  have hB : (0 : ℝ) ≤ |s0.2.1| * n0 := by positivity
  have hSl : ∀ l < L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax ≤ S0 := fun l hl =>
    levelS_le s0 n0 L l δ q1 q2 η Bq B1 B2 xa xb bmax hl hL hδ hn hΓ hB hP
  have hS00 : 0 ≤ S0 := le_trans (levelS_nonneg s0 n0 0 δ q1 q2 η Bq B1 B2 xa xb bmax (hτl 0 hl0)) (hSl 0 hl0)
  have hsum : ∑ l ∈ range L, levelS s0 n0 l δ q1 q2 η Bq B1 B2 xa xb bmax ≤ L * S0 := by
    calc _ ≤ ∑ l ∈ range L, S0 := Finset.sum_le_sum (fun l hl => hSl l (Finset.mem_range.1 hl))
      _ = L * S0 := by simp
  have hbd : ∀ l < L, ∀ t : KTd, (|t.u0| ≤ 2 * n0 + 2 ∧ |t.β| ≤ |s0.2.1| * n0) →
      (0 < t.β → (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf t.u0 t.β xa xb : ℕ) : ℝ) ≤ M) ∧
      (¬ 0 < t.β → t.β < 0 → (((csOf |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|).W *
          NOf (-t.u0) (-t.β) xa xb : ℕ) : ℝ) ≤ M) := fun l hl t ht =>
    ⟨fun hp => (windowCount_le s0 n0 L l _ _ xa xb _ hl hL hn hxab hp ht.2).trans (le_max_right _ _),
     fun _ hn' => (windowCount_le s0 n0 L l _ _ xa xb _ hl hL hn hxab (by linarith) (by rw [abs_neg]; exact ht.2)).trans (le_max_right _ _)⟩
  have hbl : ∀ l < L, (|(lvTerm1 s0 n0 l).u0| ≤ 2 * n0 + 2 ∧ |(lvTerm1 s0 n0 l).β| ≤ |s0.2.1| * n0) ∧
      (|(lvTerm2 s0 l).u0| ≤ 2 * n0 + 2 ∧ |(lvTerm2 s0 l).β| ≤ |s0.2.1| * n0) := fun l hl =>
    lvTerm_bounds s0 n0 L l hl hL
  have h := schedRemErr_coef_bound s0 n0 L q0 q1 q2 c K xa xb δ η j R m Bq B1 B2 M hxab hδ hL hη hB3
    hq1 hq2 hB1 hB2 (le_max_left _ _) (fun l hl => hbd l hl _ (hbl l hl).1) (fun l hl => hbd l hl _ (hbl l hl).2)
  have hLM : (0 : ℝ) ≤ L * (L * S0 * M) := by positivity
  refine ⟨L * (2 * (M * (L * S0))), L * (2 * (2 * (M * (L * S0)))), by positivity, by positivity, h.mono ?_ ?_⟩
  · have := mul_le_mul_of_nonneg_left hsum hM0
    nlinarith [Nat.cast_nonneg (α := ℝ) L]
  · have := mul_le_mul_of_nonneg_left hsum hM0
    nlinarith [Nat.cast_nonneg (α := ℝ) L]

/-- **WP5 remainder bound**: the schedule remainder is `≤ T` at explicit parameters. -/
theorem schedRemErr_le_T (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (Bq B1 B2 : ℝ) (hK : 0 ≤ K) (hxab : xa ≤ xb) (T : ℝ) (hT : 0 < T)
    (hL : 0 < schedLens s0 n0 L) (hL0 : 0 < L) (hn : 0 < n0)
    (hη : remParEta s0 n0 L K xa xb j T ≠ 0) (hB3 : 1 / |remParEta s0 n0 L K xa xb j T| ≤ Bq)
    (hq1 : ∀ l < L, q2 + (lvTerm1 s0 n0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm1 s0 n0 l).b2| ≤ Bq)
    (hq2 : ∀ l < L, q2 + (lvTerm2 s0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm2 s0 l).b2| ≤ Bq)
    (hB1 : ∀ l < L, l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ≤ B1)
    (hB2 : ∀ l < L, l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) ≤ B2)
    (hP : 0 ≤ rhoP (alphaBound q1 q2 (remParEta s0 n0 L K xa xb j T) B1 B2 (max |xa| |xb|)) Bq (xb - xa)) :
    ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb (T / (4 * (A + 1))) (T / (4 * (B + 1)))
        (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m ≤ T := by
  have hδ : 0 < remParDelta s0 n0 L K xa xb j T := by unfold remParDelta; positivity
  obtain ⟨A, B, hA, hB, hco⟩ := schedRemErr_coef_final s0 n0 L q0 q1 q2 c K xa xb _ _ j R m Bq B1 B2
    hxab hδ hL hL0 hn hη hB3 hq1 hq2 hB1 hB2 hP
  exact ⟨A, B, hA, hB, schedRemErr_param_sized s0 n0 L q0 q1 q2 c K xa xb j R m hK hxab T hT A B hA hB hco⟩

/-- Nondegeneracy of `q2 + b2`: if `|q2| ≥ 2 B2` and `q2 ≠ 0` then `1/|q2+b2| ≤ 2/|q2|`. -/
theorem q2_nondeg (q2 b2 B2 : ℝ) (hq : q2 ≠ 0) (hB : 2 * B2 ≤ |q2|) (hb : |b2| ≤ B2) :
    q2 + b2 ≠ 0 ∧ 1 / |q2 + b2| ≤ 2 / |q2| := by
  have hq0 : 0 < |q2| := abs_pos.2 hq
  have h : |q2| / 2 ≤ |q2 + b2| := by
    have := abs_sub_abs_le_abs_sub q2 (-b2)
    rw [sub_neg_eq_add, abs_neg] at this
    linarith
  have hp : 0 < |q2 + b2| := lt_of_lt_of_le (by positivity) h
  refine ⟨fun h0 => by rw [h0, abs_zero] at hp; exact lt_irrefl _ hp, ?_⟩
  rw [div_le_div_iff₀ hp hq0]; linarith

/-- **WP5 remainder bound in terms of the free parameters** `q1, q2, η`. -/
theorem schedRemErr_le_T_free (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (hK : 0 ≤ K) (hxab : xa ≤ xb) (T : ℝ) (hT : 0 < T)
    (hL : 0 < schedLens s0 n0 L) (hL0 : 0 < L) (hn : 0 < n0)
    (hq : q2 ≠ 0) (hη : remParEta s0 n0 L K xa xb j T ≠ 0)
    (hq2B : 2 * ((L : ℝ) * ((|s0.2.1| * n0) ^ 2 * n0 / 2)) ≤ |q2|) :
    ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb (T / (4 * (A + 1))) (T / (4 * (B + 1)))
        (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m ≤ T := by
  set η := remParEta s0 n0 L K xa xb j T with hηd
  set B1 : ℝ := L * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) with hB1d
  set B2 : ℝ := L * ((|s0.2.1| * n0) ^ 2 * n0 / 2) with hB2d
  set Bq : ℝ := max (2 / |q2|) (1 / |η|) with hBq
  have hB1 : ∀ l < L, l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ≤ B1 := fun l hl => by
    have : (l : ℝ) ≤ L := by exact_mod_cast hl.le
    have h0 : 0 ≤ (|s0.2.1| * n0) * n0 / 2 := by positivity
    rw [hB1d]; nlinarith
  have hB2 : ∀ l < L, l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) ≤ B2 := fun l hl => by
    have : (l : ℝ) ≤ L := by exact_mod_cast hl.le
    have h0 : 0 ≤ (|s0.2.1| * n0) ^ 2 * n0 / 2 := by positivity
    rw [hB2d]; nlinarith
  have hq1 : ∀ l < L, q2 + (lvTerm1 s0 n0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm1 s0 n0 l).b2| ≤ Bq := fun l hl => by
    have hp := lvTerm_phase_le s0 n0 L l hl hL
    have := q2_nondeg q2 _ B2 hq hq2B (hp.1.2.trans (hB2 l hl))
    exact ⟨this.1, this.2.trans (le_max_left _ _)⟩
  have hq2' : ∀ l < L, q2 + (lvTerm2 s0 l).b2 ≠ 0 ∧ 1 / |q2 + (lvTerm2 s0 l).b2| ≤ Bq := fun l hl => by
    have hp := lvTerm_phase_le s0 n0 L l hl hL
    have := q2_nondeg q2 _ B2 hq hq2B (hp.2.2.trans (hB2 l hl))
    exact ⟨this.1, this.2.trans (le_max_left _ _)⟩
  exact schedRemErr_le_T s0 n0 L q0 q1 q2 c K xa xb j R m Bq B1 B2 hK hxab T hT hL hL0 hn hη
    (le_max_right _ _) hq1 hq2' hB1 hB2 (rhoP_nonneg _ _ _)

/-- **WP5 remainder bound under separation**: if every effective quadratic coefficient
`q2 + b2` of the `2L` terms has `|q2 + b2| ≥ σmin > 0` (arranged by `exists_separated`), the
remainder is `≤ T` at the explicit parameters. -/
theorem schedRemErr_le_T_sep (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ)
    (σmin : ℝ) (hK : 0 ≤ K) (hxab : xa ≤ xb) (T : ℝ) (hT : 0 < T)
    (hL : 0 < schedLens s0 n0 L) (hL0 : 0 < L) (hn : 0 < n0) (hσ : 0 < σmin)
    (hη : remParEta s0 n0 L K xa xb j T ≠ 0)
    (hs1 : ∀ l < L, σmin ≤ |q2 + (lvTerm1 s0 n0 l).b2|)
    (hs2 : ∀ l < L, σmin ≤ |q2 + (lvTerm2 s0 l).b2|) :
    ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb (T / (4 * (A + 1))) (T / (4 * (B + 1)))
        (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m ≤ T := by
  set η := remParEta s0 n0 L K xa xb j T with hηd
  set B1 : ℝ := L * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) with hB1d
  set B2 : ℝ := L * ((|s0.2.1| * n0) ^ 2 * n0 / 2) with hB2d
  set Bq : ℝ := max (1 / σmin) (1 / |η|) with hBq
  have hB1 : ∀ l < L, l * ((|s0.2.1| * n0) * n0 / 2) + (n0 + 1) * (|s0.2.1| * n0) ≤ B1 := fun l hl => by
    have : (l : ℝ) ≤ L := by exact_mod_cast hl.le
    have h0 : 0 ≤ (|s0.2.1| * n0) * n0 / 2 := by positivity
    rw [hB1d]; nlinarith
  have hB2 : ∀ l < L, l * ((|s0.2.1| * n0) ^ 2 * n0 / 2) ≤ B2 := fun l hl => by
    have : (l : ℝ) ≤ L := by exact_mod_cast hl.le
    have h0 : 0 ≤ (|s0.2.1| * n0) ^ 2 * n0 / 2 := by positivity
    rw [hB2d]; nlinarith
  have key : ∀ x : ℝ, σmin ≤ |x| → x ≠ 0 ∧ 1 / |x| ≤ Bq := fun x hx =>
    ⟨fun h0 => by rw [h0, abs_zero] at hx; linarith,
     (one_div_le_one_div_of_le hσ hx).trans (le_max_left _ _)⟩
  exact schedRemErr_le_T s0 n0 L q0 q1 q2 c K xa xb j R m Bq B1 B2 hK hxab T hT hL hL0 hn hη
    (le_max_right _ _) (fun l hl => key _ (hs1 l hl)) (fun l hl => key _ (hs2 l hl)) hB1 hB2
    (rhoP_nonneg _ _ _)

theorem schedRem_continuous (s0 : RecipState) (n0 L : ℕ)
    (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) :
    Continuous (schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) L) := by
  set τl : ℕ → ℝ := fun l => |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| with hτl
  have hf : schedRem s0 n0 (fun l => mordellK (τl l)) L = fun x =>
      (∑ l ∈ range L, (lvTerm1 s0 n0 l).eval (τl l) x) +
        ∑ l ∈ range L, (lvTerm2 s0 l).eval (τl l) x := by
    funext x
    rw [schedRem_explicit, Finset.sum_add_distrib]
  rw [hf]
  have hc : ∀ (t : ℕ → KTd), Continuous fun x => ∑ l ∈ range L, (t l).eval (τl l) x := by
    intro t
    exact continuous_finsetSum _ (fun l hl => by
      rw [KTd.eval_eq]; exact ktW_continuous _ _ (hτ l (Finset.mem_range.1 hl)) _ _ _ _ _ _)
  exact (hc _).add (hc _)

/-- **Perturbed remainder value.** The exact remainder integral at `q2` is within
`schedRemErr(q2') + perturbation error` of the computed value at the separated `q2'`. -/
theorem schedRem_value_perturbed (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 q2' c K xa xb ε εA δ η B : ℝ)
    (j R m : ℕ) (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η)
    (hB : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) L x‖ ≤ B) :
    ‖remI c K j xa xb q0 q1 q2
        (schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) L) -
      schedRemVal s0 n0 L q0 q1 q2' c K xa xb ε εA δ η j R m‖ ≤
      schedRemErr s0 n0 L q0 q1 q2' c K xa xb ε εA δ η j R m +
        K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) := by
  have h := schedRem_value s0 n0 L q0 q1 q2' c K xa xb ε εA δ η j R m hτ hK hxab hε hεA hδ hη
  exact rem_perturb_of c K j xa xb q0 q1 q2 q2' B _ (schedRem_continuous s0 n0 L hτ) hK.le hxab hB _ _ h

/-- **Sup bound `B` of the remainder** on `[xa, xb]` when `|α_l x| ≤ 1/2` is guaranteed by `|x| ≤ X`. -/
theorem schedRem_sup_le (s0 : RecipState) (n0 L : ℕ) (xa xb X : ℝ) (hL : 0 < schedLens s0 n0 L)
    (hxa : |xa| ≤ X) (hxb : |xb| ≤ X) (hX : (|s0.2.1| * n0) * X ≤ 1 / 2) :
    ∀ x : ℝ, xa ≤ x → x ≤ xb →
      ‖schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) L x‖ ≤
        35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) := by
  intro x h1 h2
  have hx : |x| ≤ X := abs_le.2 ⟨by linarith [neg_abs_le xa], by linarith [le_abs_self xb]⟩
  exact sched_rem_norm_le s0 n0 L x hL (fun l hl => by
    have hl0 : 0 < schedLens s0 n0 l := lt_of_lt_of_le hL (schedLens_antitone s0 n0 hl.le)
    have hα := state_alpha_le s0 n0 l hl0
    rw [abs_mul]
    have hX0 : 0 ≤ X := (abs_nonneg _).trans hxa
    calc |(schedStates s0 l).2.1| * |x| ≤ (|s0.2.1| * n0) * X :=
          mul_le_mul hα hx (abs_nonneg _) (by positivity)
      _ ≤ 1 / 2 := hX)

/-- **Choice of `σ0`**: the perturbation error is `≤ T`. -/
theorem perturb_term_le (K : ℝ) (j : ℕ) (xa xb B T q2 q2' : ℝ) (hK : 0 ≤ K) (hxab : xa ≤ xb)
    (hB : 0 ≤ B) (hT : 0 < T)
    (hq : |q2 - q2'| ≤ T / (K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|xa| + |xb|) ^ 2))) + 1)) :
    K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) ≤ T := by
  set D := K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|xa| + |xb|) ^ 2))) with hD
  have hD0 : 0 ≤ D := by
    have := Real.pi_pos
    have : 0 ≤ xb - xa := by linarith
    positivity
  have e : K ^ j * K * ((xb - xa) * (B * (2 * Real.pi * (|q2 - q2'| * (|xa| + |xb|) ^ 2)))) = D * |q2 - q2'| := by
    rw [hD]; ring
  rw [e]
  calc D * |q2 - q2'| ≤ D * (T / (D + 1)) := mul_le_mul_of_nonneg_left hq hD0
    _ = T * (D / (D + 1)) := by ring
    _ ≤ T * 1 := mul_le_mul_of_nonneg_left (by rw [div_le_one (by linarith)]; linarith) hT.le
    _ = T := mul_one _

/-- **WP5 combined value bound.** There is a separated `q2' ∈ [q2, q2+σ0]` and explicit
parameters `ε, εA, δ, η` such that the computed remainder value at `q2'` is within `2T` of the
exact remainder integral at `q2`. -/
theorem schedRem_value_final (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb X : ℝ) (j R m : ℕ)
    (hK : 0 < K) (hxab : xa ≤ xb) (T : ℝ) (hT : 0 < T)
    (hL : 0 < schedLens s0 n0 L) (hL0 : 0 < L) (hn : 0 < n0)
    (hxa : |xa| ≤ X) (hxb : |xb| ≤ X) (hX : (|s0.2.1| * n0) * X ≤ 1 / 2) :
    ∃ q2' : ℝ, q2 ≤ q2' ∧ ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
      ‖remI c K j xa xb q0 q1 q2
          (schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) L) -
        schedRemVal s0 n0 L q0 q1 q2' c K xa xb (T / (4 * (A + 1))) (T / (4 * (B + 1)))
          (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) j R m‖ ≤ 2 * T := by
  set Bs : ℝ := 35 * Real.sqrt ((n0 : ℝ) / (schedLens s0 n0 L : ℝ)) with hBs
  have hBs0 : 0 ≤ Bs := by positivity
  set D : ℝ := K ^ j * K * ((xb - xa) * (Bs * (2 * Real.pi * (|xa| + |xb|) ^ 2))) with hD
  have hD0 : 0 ≤ D := by
    have := Real.pi_pos
    have : 0 ≤ xb - xa := by linarith
    positivity
  set σ0 : ℝ := T / (D + 1) with hσ0
  have hσ0p : 0 < σ0 := by positivity
  let c' : Fin (2 * L) → ℝ := fun i =>
    if h : i.val < L then (lvTerm1 s0 n0 i.val).b2 else (lvTerm2 s0 (i.val - L)).b2
  obtain ⟨q2', hq1, hq2', hsep⟩ := exists_separated q2 σ0 hσ0p (2 * L) c'
  have hs1 : ∀ l < L, σ0 / (2 * ((2 * L : ℕ) : ℝ) + 2) ≤ |q2' + (lvTerm1 s0 n0 l).b2| := fun l hl => by
    have := hsep ⟨l, by omega⟩
    simpa [c', hl] using this
  have hs2 : ∀ l < L, σ0 / (2 * ((2 * L : ℕ) : ℝ) + 2) ≤ |q2' + (lvTerm2 s0 l).b2| := fun l hl => by
    have := hsep ⟨L + l, by omega⟩
    have hn : ¬ (L + l < L) := by omega
    simpa [c', hn] using this
  have hσm : 0 < σ0 / (2 * ((2 * L : ℕ) : ℝ) + 2) := by positivity
  obtain ⟨A, B, hA, hB, hrem⟩ := schedRemErr_le_T_sep s0 n0 L q0 q1 q2' c K xa xb j R m _ hK.le hxab T hT hL hL0 hn
    hσm (by unfold remParEta; positivity) hs1 hs2
  refine ⟨q2', hq1, A, B, hA, hB, ?_⟩
  have hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| := fun l hl => by
    have := tau_lower s0 n0 L l hl hL
    rcases (abs_nonneg ((schedLevel (schedStates s0 l)).τ' (schedStates s0 l))).lt_or_eq with h | h
    · exact h
    · rw [← h] at this; simp at this; linarith
  have hv := schedRem_value_perturbed s0 n0 L q0 q1 q2 q2' c K xa xb (T / (4 * (A + 1))) (T / (4 * (B + 1)))
    (remParDelta s0 n0 L K xa xb j T) (remParEta s0 n0 L K xa xb j T) Bs j R m hτ hK hxab
    (by positivity) (by positivity) (by unfold remParDelta; positivity) (by unfold remParEta; positivity)
    (schedRem_sup_le s0 n0 L xa xb X hL hxa hxb hX)
  have hp := perturb_term_le K j xa xb Bs T q2 q2' hK.le hxab hBs0 hT
    (by rw [abs_sub_comm, abs_of_nonneg (by linarith)]; linarith)
  linarith

end ThreeTen
end DirichletDivisor
