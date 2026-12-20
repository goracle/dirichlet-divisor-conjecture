module

public import DirichletDivisor.FrequencyLocalized.LowEvaluatorTerms
public import DirichletDivisor.FrequencyLocalized.ThetaTauRational

@[expose] public section

set_option linter.style.whitespace false

/-!
# The theta evaluator without the direct-sum fallback (low band, polylog scale)

`thetaEvalAux'` is `thetaEvalAux` with the `2nτ < 1` direct-sum branch removed: for a dual
length of `0` the Mordell boundary step is used instead. Accuracy is proved exactly as before
(`thetaEvalAux'_error`). Cost: by `ThetaTauRational`, if the top-level coefficient has
`ThetaTauRat D` then at every level `τ = 0` or `kernelLog τ ≤ ⌊log₂ D⌋ + 1`
(`thetaScaleOK_of_tauRat`), so every kernel call has scale `L = ⌊log₂ D⌋ + 1`; with `D = K²`
this is `2⌊log₂ K⌋ + 1`, polylogarithmic.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The recursive evaluator with no direct-sum fallback for `τ > 0`. -/
noncomputable def thetaEvalAux' (E : KernelApprox) : ℕ → ℕ → ℝ → ℝ → ℂ
  | 0, _, _, _ => 0
  | f + 1, n, z, τ =>
    if n = 0 then 0
    else if τ ≤ 0 then thetaSum n z 0
    else
      thetaPrefactor z τ *
          thetaConjIf (thetaNZ z τ).2.2
            (thetaEvalAux' E f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1) +
        (thetaBoundary (E.Kt τ) z τ (thetaDualLen n τ) n - thetaBoundary (E.Kt τ) z τ 0 0)

theorem thetaEvalAux'_succ (E : KernelApprox) (f n : ℕ) (z τ : ℝ) (hn : n ≠ 0) (hτ : 0 < τ) :
    thetaEvalAux' E (f + 1) n z τ =
      thetaPrefactor z τ *
          thetaConjIf (thetaNZ z τ).2.2
            (thetaEvalAux' E f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1) +
        (thetaBoundary (E.Kt τ) z τ (thetaDualLen n τ) n - thetaBoundary (E.Kt τ) z τ 0 0) := by
  rw [thetaEvalAux', if_neg hn, if_neg (not_le.2 hτ)]

theorem thetaEvalAux'_error (E : KernelApprox) :
    ∀ (f n : ℕ) (z τ : ℝ), n < 2 ^ f → 0 ≤ τ → τ ≤ 1 / 4 → |z| ≤ 1 / 2 →
      ‖thetaEvalAux' E f n z τ - thetaSum n z τ‖ ≤ E.eps * (f : ℝ) * Real.sqrt (n : ℝ) := by
  intro f
  induction f with
  | zero =>
    intro n z τ hn _ _ _
    have h0 : n = 0 := by simpa using hn
    subst h0
    simp [thetaEvalAux', thetaSum_zero]
  | succ f ih =>
    intro n z τ hn hτ0 hτ1 hz
    by_cases hn0 : n = 0
    · subst hn0
      simp [thetaEvalAux', thetaSum_zero]
    by_cases hτ : τ ≤ 0
    · have hτ' : τ = 0 := le_antisymm hτ hτ0
      subst hτ'
      have h1 : thetaEvalAux' E (f + 1) n z 0 = thetaSum n z 0 := by
        simp [thetaEvalAux', hn0]
      rw [h1, sub_self, norm_zero]
      have := E.eps_nonneg
      positivity
    have hτpos : 0 < τ := not_le.1 hτ
    rw [thetaEvalAux'_succ E f n z τ hn0 hτpos]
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
          (thetaEvalAux' E f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1) -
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

/-- The top-level evaluator without the direct-sum fallback. -/
noncomputable def thetaEval' (E : KernelApprox) (n : ℕ) (z τ : ℝ) : ℂ :=
  thetaConjIf (thetaNormalize z τ).2.2
    (thetaEvalAux' E (Nat.log 2 n + 1) n (thetaNormalize z τ).1 (thetaNormalize z τ).2.1)

/-- **End-to-end accuracy**, same bound as `thetaEval_error`. -/
theorem thetaEval'_error (E : KernelApprox) (n : ℕ) (z τ : ℝ) :
    ‖thetaEval' E n z τ - thetaSum n z τ‖ ≤
      E.eps * ((Nat.log 2 n : ℝ) + 1) * Real.sqrt (n : ℝ) := by
  obtain ⟨hb1, hb2, hb3⟩ := thetaNormalize_bounds z τ
  have h := thetaEvalAux'_error E (Nat.log 2 n + 1) n (thetaNormalize z τ).1
    (thetaNormalize z τ).2.1 (Nat.lt_pow_succ_log_self (by norm_num) n) hb2 hb3 hb1
  unfold thetaEval'
  rw [thetaSum_normalize' n z τ, norm_thetaConjIf_sub]
  push_cast at h
  exact h

/-! ### Kernel scale at every level -/

/-- `kernelLog τ ≤ ⌊log₂ D⌋ + 1` for a positive `ThetaTauRat D` coefficient. -/
theorem kernelLog_le_of_tauRat {D : ℕ} {τ : ℝ} (h : ThetaTauRat D τ) (hτ : 0 < τ) :
    kernelLog τ ≤ Nat.log 2 D + 1 := by
  have hlb := h.lower_bound hτ
  have hD : 0 < D := by
    obtain ⟨u, m, hm, hmD, _⟩ := h
    omega
  have hDR : (0 : ℝ) < D := by exact_mod_cast hD
  have h1 : 1 / (2 * τ) ≤ (D : ℝ) := by
    rw [div_le_iff₀ (by positivity)]
    rw [div_le_iff₀ (by positivity)] at hlb
    linarith
  have h2 : ⌈1 / (2 * τ)⌉₊ ≤ D := Nat.ceil_le.2 h1
  have := Nat.log_mono_right (b := 2) h2
  unfold kernelLog
  omega

/-- Every kernel call along the recursion (the positive-`τ`, nonzero-length levels) has
`kernelLog τ ≤ Lmax`. -/
noncomputable def thetaScaleOK (Lmax : ℕ) : ℕ → ℕ → ℝ → ℝ → Prop
  | 0, _, _, _ => True
  | f + 1, n, z, τ =>
    if n = 0 then True
    else if τ ≤ 0 then True
    else kernelLog τ ≤ Lmax ∧
      thetaScaleOK Lmax f (thetaDualLen n τ) (thetaNZ z τ).1 (thetaNZ z τ).2.1

/-- If the top-level coefficient is `ThetaTauRat D`, every kernel call has scale
`⌊log₂ D⌋ + 1`. -/
theorem thetaScaleOK_of_tauRat (D : ℕ) :
    ∀ (f n : ℕ) (z τ : ℝ), ThetaTauRat D τ → 0 ≤ τ → τ ≤ 1 / 4 →
      thetaScaleOK (Nat.log 2 D + 1) f n z τ := by
  intro f
  induction f with
  | zero => intro n z τ _ _ _; trivial
  | succ f ih =>
    intro n z τ h h0 h1
    unfold thetaScaleOK
    by_cases hn : n = 0
    · simp [hn]
    by_cases ht : τ ≤ 0
    · simp [hn, ht]
    have hτ : 0 < τ := not_le.1 ht
    simp only [hn, ht, if_false]
    refine ⟨kernelLog_le_of_tauRat h hτ, ?_⟩
    obtain ⟨_, hb2, hb3⟩ := thetaNormalize_bounds (z / (2 * τ)) (-1 / (4 * τ))
    exact ih _ _ _ (thetaTauRat_dual h hτ h1 z) hb2 hb3

/-- Top-level form: for `τ₀ = q / K²` every kernel call of `thetaEval'` has scale
`⌊log₂ (K²)⌋ + 1`. -/
theorem thetaEval'_scaleOK (K : ℕ) (hK : 0 < K) (q : ℤ) (n : ℕ) (z : ℝ) :
    thetaScaleOK (Nat.log 2 (K ^ 2) + 1) (Nat.log 2 n + 1) n
      (thetaNormalize z ((q : ℝ) / (K : ℝ) ^ 2)).1
      (thetaNormalize z ((q : ℝ) / (K : ℝ) ^ 2)).2.1 := by
  obtain ⟨_, hb2, hb3⟩ := thetaNormalize_bounds z ((q : ℝ) / (K : ℝ) ^ 2)
  exact thetaScaleOK_of_tauRat (K ^ 2) _ n _ _ (thetaTauRat_init K hK q z) hb2 hb3

end ThreeTen
end DirichletDivisor
