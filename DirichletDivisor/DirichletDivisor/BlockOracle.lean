import DirichletDivisor.BlockLemma7
import DirichletDivisor.TableBuild

set_option linter.style.whitespace false

namespace DirichletDivisor

open Polynomial Finset Complex

/-- The exact block sum `∑_{k<K} W(a(B+k)) e(A (1 + ρ k/K)^{1/2})` (`ρ = K/B`, `A = 2√(N a B)`). -/
noncomputable def blockSum (c : ℂ) (γ δ s L a B A : ℝ) (Kn : ℕ) : ℂ :=
  ∑ k ∈ range Kn, Wc c γ δ s L (a * (B + k)) *
    Complex.exp (2 * Real.pi * Complex.I * ((A : ℂ) * (1 + (((Kn : ℝ) / B : ℝ) : ℂ) * ((k : ℂ) / Kn)) ^ (1 / 2 : ℂ)))

/-- **Block evaluation from the table**: for a polynomial `P'` of degree `≤ D` approximating
`blockF` within `ε` on `[0,1]`, the exact block sum differs from `∑_r P'_r T_r(K; q)` by at most
`K ε`.  (Paper (11) + (10).) -/
theorem blockSum_approx (c : ℂ) (γ δ s L a B A : ℝ) (Kn : ℕ) (hK : 0 < Kn) (q : ℕ → ℤ)
    (P' : ℂ[X]) (D : ℕ) (hD : P'.natDegree ≤ D) (ε : ℝ)
    (hP : ∀ x : ℝ, 0 ≤ x → x ≤ 1 →
      ‖blockF c γ δ s L a B (Kn : ℝ) (phaseV A ((Kn : ℝ) / B) q) (x : ℂ) - P'.eval (x : ℂ)‖ ≤ ε) :
    ‖blockSum c γ δ s L a B A Kn - ∑ r ∈ range (D + 1), P'.coeff r * momT Kn 4 r q‖
      ≤ Kn * ε := by
  have hKr : (Kn : ℝ) ≠ 0 := by exact_mod_cast hK.ne'
  have hKc : (Kn : ℂ) ≠ 0 := by exact_mod_cast hK.ne'
  -- table side as a sum over k
  have hT : ∑ r ∈ range (D + 1), P'.coeff r * momT Kn 4 r q
      = ∑ k ∈ range Kn, P'.eval (((k : ℂ) / Kn)) *
          eC (∑ j ∈ range (4 + 1), (q j : ℝ) * ((k : ℝ) / Kn) ^ j) := by
    have := block_poly_sum Kn 4 hK D P'.coeff q q (fun j => by simp)
    rw [← this]
    refine Finset.sum_congr rfl fun k _ => ?_
    congr 1
    rw [Polynomial.eval_eq_sum_range' (n := D + 1) (by omega)]
  rw [hT, blockSum, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc ∑ k ∈ range Kn, ‖_‖ ≤ ∑ k ∈ range Kn, ε := ?_
    _ = Kn * ε := by simp
  refine Finset.sum_le_sum fun k hk => ?_
  have hk1 : (k : ℝ) / Kn ≤ 1 := by
    rw [div_le_one (by positivity)]; exact_mod_cast (Finset.mem_range.1 hk).le
  have hk0 : 0 ≤ (k : ℝ) / Kn := by positivity
  have hpt := hP ((k : ℝ) / Kn) hk0 hk1
  have hid : Wc c γ δ s L (a * (B + k)) *
      Complex.exp (2 * Real.pi * Complex.I * ((A : ℂ) * (1 + (((Kn : ℝ) / B : ℝ) : ℂ) * ((k : ℂ) / Kn)) ^ (1 / 2 : ℂ)))
      = blockF c γ δ s L a B (Kn : ℝ) (phaseV A ((Kn : ℝ) / B) q) (((k : ℝ) / Kn : ℝ) : ℂ)
        * eC (∑ j ∈ range (4 + 1), (q j : ℝ) * ((k : ℝ) / Kn) ^ j) := by
    unfold blockF eC phaseV
    conv_rhs => rw [mul_assoc, ← Complex.exp_add]
    have e1 : (a : ℂ) * ((B : ℂ) + (Kn : ℝ) * (((k : ℝ) / Kn : ℝ) : ℂ)) = a * (B + k) := by
      push_cast; field_simp
    rw [e1]
    congr 2
    push_cast
    ring
  rw [hid, ← sub_mul]
  have hnorm : ‖eC (∑ j ∈ range (4 + 1), (q j : ℝ) * ((k : ℝ) / Kn) ^ j)‖ = 1 := by
    unfold eC
    have : (2 * Real.pi * ((∑ j ∈ range (4 + 1), (q j : ℝ) * ((k : ℝ) / Kn) ^ j : ℝ) : ℂ) * Complex.I)
        = (((2 * Real.pi * ∑ j ∈ range (4 + 1), (q j : ℝ) * ((k : ℝ) / Kn) ^ j : ℝ)) : ℂ) * Complex.I := by
      push_cast; ring
    rw [this, Complex.norm_exp_ofReal_mul_I]
  rw [norm_mul, hnorm, mul_one]
  have : ((k : ℂ) / Kn) = (((k : ℝ) / Kn : ℝ) : ℂ) := by push_cast; ring
  rw [this]
  exact hpt

end DirichletDivisor
