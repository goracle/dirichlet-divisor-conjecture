module

public import DirichletDivisor.FrequencyLocalized.FixedPointArith
public import DirichletDivisor.FrequencyLocalized.MordellKernelEval

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point multiplicative chains, and the Watson series as a chain

**Generic chain lemma.**  If `T (m+1) = T m * c m` with `‖c m‖ ≤ 1/2`, and fixed-point
`Th (m+1) = mulR (Th m) (ch m)` with `‖val ch m - c m‖ ≤ γ ≤ 1/4`, then the absolute error stays
bounded by `α + 4(Aγ + 2^{-p})` for all `m ≤ N` (`A` bounds `‖T 0‖`, `α` the initial error).

**Watson series.**  With `θ² = i` one has `rate² = i (2πv)²`, hence the summands of `watsonApprox`
satisfy `term_{m+1} = term_m · (i (2m+1) ρ)` with the *real* parameter `ρ = σ/(2π v²) = 1/(2w)`,
and `term_0 = 1/rate`.  So `watsonApprox σ v N = rate⁻¹ · ∑_{m<N} P m` with
`P 0 = 1`, `P (m+1) = P m · (i (2m+1) ρ)`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

namespace GFx

theorem chain_error (p : ℕ) (T : ℕ → ℂ) (Th : ℕ → GFx) (c : ℕ → ℂ) (ch : ℕ → GFx) (N : ℕ)
    (A α γ : ℝ)
    (hT : ∀ m < N, T (m + 1) = T m * c m)
    (hTh : ∀ m < N, Th (m + 1) = mulR p (Th m) (ch m))
    (hc : ∀ m < N, ‖c m‖ ≤ 1 / 2)
    (hch : ∀ m < N, ‖val p (ch m) - c m‖ ≤ γ)
    (hγ : γ ≤ 1 / 4) (hγ0 : 0 ≤ γ)
    (hA : ‖T 0‖ ≤ A) (hA0 : 0 ≤ A)
    (h0 : ‖val p (Th 0) - T 0‖ ≤ α) (hα0 : 0 ≤ α) :
    ∀ m, m ≤ N → ‖T m‖ ≤ A ∧
      ‖val p (Th m) - T m‖ ≤ α + 4 * (A * γ + 1 / 2 ^ p) := by
  have hc0 : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  intro m
  induction m with
  | zero =>
    intro _
    refine ⟨hA, ?_⟩
    have : 0 ≤ 4 * (A * γ + 1 / 2 ^ p) := by positivity
    linarith
  | succ m ih =>
    intro hm
    have hmN : m < N := hm
    obtain ⟨hTm, hEm⟩ := ih (le_of_lt hmN)
    set E : ℝ := α + 4 * (A * γ + 1 / 2 ^ p) with hE
    have hE0 : 0 ≤ E := by rw [hE]; positivity
    have hTn : ‖T (m + 1)‖ ≤ A := by
      rw [hT m hmN, norm_mul]
      calc ‖T m‖ * ‖c m‖ ≤ A * (1 / 2) :=
            mul_le_mul hTm (hc m hmN) (norm_nonneg _) hA0
        _ ≤ A := by linarith
    refine ⟨hTn, ?_⟩
    have hval : ‖val p (Th m)‖ ≤ A + E := by
      calc ‖val p (Th m)‖ = ‖T m + (val p (Th m) - T m)‖ := by congr 1; ring
        _ ≤ ‖T m‖ + ‖val p (Th m) - T m‖ := norm_add_le _ _
        _ ≤ A + E := add_le_add hTm hEm
    have hr := mulR_error p (Th m) (ch m)
    have hsplit : val p (Th m) * val p (ch m) - T m * c m =
        val p (Th m) * (val p (ch m) - c m) + (val p (Th m) - T m) * c m := by ring
    have hsec : ‖val p (Th m) * val p (ch m) - T m * c m‖ ≤ (A + E) * γ + E * (1 / 2) := by
      rw [hsplit]
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [norm_mul]
        exact mul_le_mul hval (hch m hmN) (norm_nonneg _) (by positivity)
      · rw [norm_mul]
        exact mul_le_mul hEm (hc m hmN) (norm_nonneg _) hE0
    rw [hTh m hmN, hT m hmN]
    calc ‖val p (mulR p (Th m) (ch m)) - T m * c m‖
        ≤ ‖val p (mulR p (Th m) (ch m)) - val p (Th m) * val p (ch m)‖ +
          ‖val p (Th m) * val p (ch m) - T m * c m‖ :=
          norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ p + ((A + E) * γ + E * (1 / 2)) := add_le_add hr hsec
      _ ≤ E := by
          have h1 : E * γ ≤ E * (1 / 4) := mul_le_mul_of_nonneg_left hγ hE0
          have h2 : 4 * (A * γ + 1 / 2 ^ p) ≤ E := by rw [hE]; linarith
          nlinarith

end GFx

/-- `P 0 = 1`, `P (m+1) = P m · (i (2m+1) ρ)`. -/
noncomputable def watsonP (ρ : ℝ) : ℕ → ℂ
  | 0 => 1
  | m + 1 => watsonP ρ m * (Complex.I * (2 * (m : ℂ) + 1) * (ρ : ℂ))

theorem mordellRate_sq (v : ℝ) :
    mordellRate v ^ 2 = ((2 * Real.pi * v : ℝ) : ℂ) ^ 2 * Complex.I := by
  unfold mordellRate
  rw [mul_pow, mordellTheta_sq]

theorem mordellRate_ne_zero (v : ℝ) (hv : 0 < v) : mordellRate v ≠ 0 := by
  intro h
  have := mordellRate_re_pos v hv
  rw [h] at this
  simp at this

/-- The Watson summands as a chain. -/
theorem watson_term_eq (σ v : ℝ) (hv : 0 < v) (hσ : 0 < σ) (m : ℕ) :
    (-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
        (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1)) =
      (mordellRate v)⁻¹ * watsonP (σ / (2 * Real.pi * v ^ 2)) m := by
  have hpi : (Real.pi : ℝ) ≠ 0 := Real.pi_ne_zero
  have hv0 : v ≠ 0 := hv.ne'
  have hr : mordellRate v ≠ 0 := mordellRate_ne_zero v hv
  have hr2 : mordellRate v ^ 2 ≠ 0 := pow_ne_zero 2 hr
  set ρ : ℝ := σ / (2 * Real.pi * v ^ 2) with hρ
  have hρσ : ρ * (2 * Real.pi * v ^ 2) = σ := by
    rw [hρ]; field_simp
  have hρc : (ρ : ℂ) * (2 * (Real.pi : ℂ) * (v : ℂ) ^ 2) = (σ : ℂ) := by
    exact_mod_cast hρσ
  induction m with
  | zero =>
    simp [watsonP]
  | succ m ih =>
    -- ratio of consecutive summands
    have hfac1 : ((2 * (m + 1)).factorial : ℂ) =
        (2 * (m : ℂ) + 2) * ((2 * (m : ℂ) + 1) * ((2 * m).factorial : ℂ)) := by
      rw [show 2 * (m + 1) = (2 * m + 1) + 1 by ring, Nat.factorial_succ, Nat.factorial_succ]
      push_cast
      ring
    have hfac2 : (((m + 1).factorial : ℕ) : ℂ) = ((m : ℂ) + 1) * (m.factorial : ℂ) := by
      rw [Nat.factorial_succ]
      push_cast
      ring
    have hmf : (m.factorial : ℂ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero m
    have hm1 : ((m : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero m
    have hcm : (Complex.I * (2 * (m : ℂ) + 1) * (ρ : ℂ)) * mordellRate v ^ 2 =
        -((Real.pi * σ : ℝ) : ℂ) * (2 * (2 * (m : ℂ) + 1)) := by
      rw [mordellRate_sq]
      have e : (Complex.I * (2 * (m : ℂ) + 1) * (ρ : ℂ)) *
          (((2 * Real.pi * v : ℝ) : ℂ) ^ 2 * Complex.I) =
          Complex.I ^ 2 * ((2 * (m : ℂ) + 1) * (2 * (Real.pi : ℂ)) *
            ((ρ : ℂ) * (2 * (Real.pi : ℂ) * (v : ℂ) ^ 2))) := by
        push_cast; ring
      rw [e, hρc, Complex.I_sq]
      push_cast
      ring
    have hstep : (-((Real.pi * σ : ℝ) : ℂ)) ^ (m + 1) / (((m + 1).factorial : ℕ) : ℂ) *
        (((2 * (m + 1)).factorial : ℂ) / (mordellRate v) ^ (2 * (m + 1) + 1)) =
        ((-((Real.pi * σ : ℝ) : ℂ)) ^ m / (m.factorial : ℂ) *
          (((2 * m).factorial : ℂ) / (mordellRate v) ^ (2 * m + 1))) *
        (Complex.I * (2 * (m : ℂ) + 1) * (ρ : ℂ)) := by
      have hc' : Complex.I * (2 * (m : ℂ) + 1) * (ρ : ℂ) =
          -((Real.pi * σ : ℝ) : ℂ) * (2 * (2 * (m : ℂ) + 1)) / mordellRate v ^ 2 := by
        rw [eq_div_iff hr2]; exact hcm
      rw [hc', hfac1, hfac2, show 2 * (m + 1) + 1 = (2 * m + 1) + 2 by ring, pow_add, pow_succ]
      field_simp
      ring
    rw [hstep, ih, watsonP]
    ring

theorem watsonApprox_eq (σ v : ℝ) (hv : 0 < v) (hσ : 0 < σ) (N : ℕ) :
    watsonApprox σ v N =
      (mordellRate v)⁻¹ * ∑ m ∈ range N, watsonP (σ / (2 * Real.pi * v ^ 2)) m := by
  unfold watsonApprox
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun m _ => watson_term_eq σ v hv hσ m)

end ThreeTen
end DirichletDivisor
