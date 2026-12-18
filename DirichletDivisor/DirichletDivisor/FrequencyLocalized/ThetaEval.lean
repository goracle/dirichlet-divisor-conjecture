module

public import DirichletDivisor.FrequencyLocalized.ThetaRecursion
public import DirichletDivisor.FrequencyLocalized.ThetaNormalize
public import DirichletDivisor.FrequencyLocalized.MordellContourLimit

@[expose] public section

set_option linter.style.whitespace false

/-!
# The recursive quadratic theta-sum evaluator and its end-to-end error bound

Given a Mordell-kernel approximation `E.Kt τ u ≈ mordellK τ u` (error `≤ E.eps`, for
`0 < τ ≤ 1/4`), `thetaEval` evaluates `thetaSum n z τ` by repeating the exact shortening step
`thetaSum_reduction` with the normalisation of `ThetaNormalize`: each level has length at most
half the previous one, so there are at most `⌊log₂ n⌋ + 1` levels, and

  `‖thetaEval E n z τ − thetaSum n z τ‖ ≤ E.eps · (⌊log₂ n⌋ + 1) · √n`.

(`thetaEval_error`.)  The kernel `E.Kt` is the only external ingredient; `mordellK` satisfies
both difference equations unconditionally (`mordellK_diff1`, `mordellK_diff2_of_pos`).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- An approximate Mordell-kernel evaluator. -/
structure KernelApprox where
  Kt : ℝ → ℝ → ℂ
  eps : ℝ
  eps_nonneg : 0 ≤ eps
  acc : ∀ τ : ℝ, 0 < τ → τ ≤ 1 / 4 → ∀ u : ℝ, -1 / 2 ≤ u → u ≤ 2 →
    ‖Kt τ u - mordellK τ u‖ ≤ eps

/-- Conjugate when the flag is set. -/
def thetaConjIf (b : Bool) (w : ℂ) : ℂ := if b then (starRingEnd ℂ) w else w

theorem norm_thetaConjIf_sub (b : Bool) (w v : ℂ) :
    ‖thetaConjIf b w - thetaConjIf b v‖ = ‖w - v‖ := by
  cases b
  · simp [thetaConjIf]
  · simp only [thetaConjIf, if_true]
    rw [← map_sub, Complex.norm_conj]

theorem thetaSum_normalize' (n : ℕ) (z τ : ℝ) :
    thetaSum n z τ = thetaConjIf (thetaNormalize z τ).2.2
      (thetaSum n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1) :=
  thetaSum_normalize n z τ

/-- Parameters of the dual sum, normalised. -/
noncomputable abbrev thetaNZ (z τ : ℝ) : ℝ × ℝ × Bool :=
  thetaNormalize (z / (2 * τ)) (-1 / (4 * τ))

/-- The dual length `⌊2nτ⌋`. -/
noncomputable abbrev thetaDualLen (n : ℕ) (τ : ℝ) : ℕ := ⌊2 * (n : ℝ) * τ⌋₊

/-- The recursive evaluator, with explicit fuel. -/
noncomputable def thetaEvalAux (E : KernelApprox) : ℕ → ℕ → ℝ → ℝ → ℂ
  | 0, _, _, _ => 0
  | f + 1, n, z, τ =>
    if n = 0 then 0
    else if τ ≤ 0 then thetaSum n z 0
    else if 2 * (n : ℝ) * τ < 1 then thetaSum n z τ
    else
      thetaPrefactor z τ *
          thetaConjIf (thetaNZ z τ).2.2
            (thetaEvalAux E f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1) +
        (thetaBoundary (E.Kt τ) z τ (thetaDualLen n τ) n - thetaBoundary (E.Kt τ) z τ 0 0)

theorem thetaEvalAux_succ (E : KernelApprox) (f n : ℕ) (z τ : ℝ) (hn : n ≠ 0) (hτ : 0 < τ)
    (hd : 1 ≤ 2 * (n : ℝ) * τ) :
    thetaEvalAux E (f + 1) n z τ =
      thetaPrefactor z τ *
          thetaConjIf (thetaNZ z τ).2.2
            (thetaEvalAux E f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1) +
        (thetaBoundary (E.Kt τ) z τ (thetaDualLen n τ) n - thetaBoundary (E.Kt τ) z τ 0 0) := by
  rw [thetaEvalAux, if_neg hn, if_neg (not_le.2 hτ), if_neg (not_lt.2 hd)]

theorem thetaEvalAux_error (E : KernelApprox) :
    ∀ (f n : ℕ) (z τ : ℝ), n < 2 ^ f → 0 ≤ τ → τ ≤ 1 / 4 → |z| ≤ 1 / 2 →
      ‖thetaEvalAux E f n z τ - thetaSum n z τ‖ ≤ E.eps * (f : ℝ) * Real.sqrt (n : ℝ) := by
  intro f
  induction f with
  | zero =>
    intro n z τ hn _ _ _
    have h0 : n = 0 := by simpa using hn
    subst h0
    simp [thetaEvalAux, thetaSum_zero]
  | succ f ih =>
    intro n z τ hn hτ0 hτ1 hz
    by_cases hn0 : n = 0
    · subst hn0
      simp [thetaEvalAux, thetaSum_zero]
    by_cases hτ : τ ≤ 0
    · have hτ' : τ = 0 := le_antisymm hτ hτ0
      subst hτ'
      have h1 : thetaEvalAux E (f + 1) n z 0 = thetaSum n z 0 := by
        simp [thetaEvalAux, hn0]
      rw [h1, sub_self, norm_zero]
      have := E.eps_nonneg
      positivity
    have hτpos : 0 < τ := not_le.1 hτ
    by_cases hsmall : 2 * (n : ℝ) * τ < 1
    · have h1 : thetaEvalAux E (f + 1) n z τ = thetaSum n z τ := by
        simp [thetaEvalAux, hn0, hτ, hsmall]
      rw [h1, sub_self, norm_zero]
      have := E.eps_nonneg
      positivity
    rw [thetaEvalAux_succ E f n z τ hn0 hτpos (not_lt.1 hsmall)]
    have hm2 := dual_length_le_half n τ hτ0 hτ1
    have hmle : ((thetaDualLen n τ : ℕ) : ℝ) ≤ 2 * (n : ℝ) * τ :=
      Nat.floor_le (by positivity)
    have hmlt : thetaDualLen n τ < 2 ^ f := by
      have h2 : n < 2 ^ f * 2 := by rw [pow_succ] at hn; exact hn
      have hm2' : 2 * thetaDualLen n τ ≤ n := hm2
      obtain ⟨P, hP⟩ : ∃ P, P = 2 ^ f := ⟨_, rfl⟩
      rw [← hP] at h2 ⊢
      omega
    obtain ⟨hb1, hb2, hb3⟩ := thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))
    have hIH := ih (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1 hmlt hb2 hb3 hb1
    have hS : ‖thetaConjIf (thetaNZ z τ).2.2
          (thetaEvalAux E f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1) -
        thetaSum (thetaDualLen n τ) (z / (2 * τ)) (-1 / (4 * τ))‖ ≤
        E.eps * (f : ℝ) * Real.sqrt ((thetaDualLen n τ : ℕ) : ℝ) := by
      rw [thetaSum_normalize' (thetaDualLen n τ) (z / (2 * τ)) (-1 / (4 * τ)),
        norm_thetaConjIf_sub]
      exact hIH
    have hstep := thetaSum_approx_step (mordellK τ) (E.Kt τ) τ hτpos
      (mordellK_diff1 τ hτpos) (mordellK_diff2_of_pos τ hτpos) E.eps
      (fun u h1 h2 => E.acc τ hτpos hτ1 u h1 h2) z hz hτ1 (thetaDualLen n τ) n hmle
      (by have := Nat.lt_floor_add_one (2 * (n : ℝ) * τ); exact this) _ _ hS
    refine hstep.trans ?_
    have hsq : Real.sqrt ((thetaDualLen n τ : ℕ) : ℝ) ≤
        Real.sqrt (n : ℝ) * Real.sqrt (2 * τ) := by
      rw [← Real.sqrt_mul (Nat.cast_nonneg n)]
      exact Real.sqrt_le_sqrt (by linarith)
    have hs2 : 0 < Real.sqrt (2 * τ) := Real.sqrt_pos.2 (by linarith)
    have hn1 : (1 : ℝ) ≤ Real.sqrt (n : ℝ) := by
      rw [Real.one_le_sqrt]
      exact_mod_cast Nat.pos_of_ne_zero hn0
    have hef : 0 ≤ E.eps * (f : ℝ) := mul_nonneg E.eps_nonneg (Nat.cast_nonneg f)
    have h1 : E.eps * (f : ℝ) * Real.sqrt ((thetaDualLen n τ : ℕ) : ℝ) / Real.sqrt (2 * τ) ≤
        E.eps * (f : ℝ) * Real.sqrt (n : ℝ) := by
      rw [div_le_iff₀ hs2]
      calc E.eps * (f : ℝ) * Real.sqrt ((thetaDualLen n τ : ℕ) : ℝ)
          ≤ E.eps * (f : ℝ) * (Real.sqrt (n : ℝ) * Real.sqrt (2 * τ)) :=
            mul_le_mul_of_nonneg_left hsq hef
        _ = E.eps * (f : ℝ) * Real.sqrt (n : ℝ) * Real.sqrt (2 * τ) := by ring
    push_cast
    nlinarith [mul_le_mul_of_nonneg_left hn1 E.eps_nonneg]

/-- The top-level evaluator: normalise, then run with fuel `⌊log₂ n⌋ + 1`. -/
noncomputable def thetaEval (E : KernelApprox) (n : ℕ) (z τ : ℝ) : ℂ :=
  thetaConjIf (thetaNormalize z τ).2.2
    (thetaEvalAux E (Nat.log 2 n + 1) n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1)

/-- **End-to-end accuracy** of the recursive evaluator. -/
theorem thetaEval_error (E : KernelApprox) (n : ℕ) (z τ : ℝ) :
    ‖thetaEval E n z τ - thetaSum n z τ‖ ≤
      E.eps * ((Nat.log 2 n : ℝ) + 1) * Real.sqrt (n : ℝ) := by
  obtain ⟨hb1, hb2, hb3⟩ := thetaNormalize_bounds z τ
  have h := thetaEvalAux_error E (Nat.log 2 n + 1) n (thetaNormalize z τ).1
    (thetaNormalize z τ).2.1 (Nat.lt_pow_succ_log_self (by norm_num) n) hb2 hb3 hb1
  unfold thetaEval
  rw [thetaSum_normalize' n z τ, norm_thetaConjIf_sub]
  push_cast at h
  exact h

end ThreeTen
end DirichletDivisor
