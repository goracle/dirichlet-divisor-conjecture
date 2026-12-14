module

public import DirichletDivisor.ThreeTen.FiniteChirp

set_option linter.style.whitespace false

@[expose] public section

/-!
# Saddle coefficients of the finite chain (WP-B4, equation (2.2))

`chainF G j 0 0 = G (2j) 0 / (2^j · j!)`.

Proof: `hadQ m f 0 = f 0 / (m+1)`, so evaluating the recursion `chainF G (n+1) k = nextF (chainF G n) k`
at `v = 0` gives `chainF G (n+1) k 0 = chainF G n (k+2) 0 / (k+2)`.  Unrolling,
`chainF G n k 0 = G (k+2n) 0 / ∏_{i<n} (k+2i+2)`, and at `k = 0` the product is `2^n n!`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Complex MeasureTheory Filter Topology

/-- `hadQ m f 0 = f 0 / (m+1)`. -/
theorem hadQ_at_zero (m : ℕ) (f : ℝ → ℂ) : hadQ m f 0 = f 0 / ((m : ℂ) + 1) := by
  unfold hadQ
  simp only [mul_zero]
  rw [intervalIntegral.integral_mul_const]
  have h : ∫ s in (0 : ℝ)..1, (s : ℂ) ^ m = 1 / ((m : ℂ) + 1) := by
    have h1 : ∫ s in (0 : ℝ)..1, (s : ℂ) ^ m = ((∫ s in (0 : ℝ)..1, s ^ m : ℝ) : ℂ) := by
      rw [← intervalIntegral.integral_ofReal]
      simp
    rw [h1, integral_pow]
    push_cast
    all_goals first
      | simp
      | norm_num
  rw [h]
  ring

/-- The denominators: `coefP 0 k = 1`, `coefP (n+1) k = (k+2) · coefP n (k+2)`. -/
noncomputable def coefP : ℕ → ℕ → ℂ
  | 0, _ => 1
  | n + 1, k => ((k : ℂ) + 2) * coefP n (2 + k)

theorem coefP_eq_prod (n : ℕ) :
    ∀ k : ℕ, coefP n k = ∏ i ∈ Finset.range n, ((k : ℂ) + 2 * (i : ℂ) + 2) := by
  induction n with
  | zero => intro k; simp [coefP]
  | succ n ih =>
    intro k
    have hprod : ∏ i ∈ Finset.range n, (((2 + k : ℕ) : ℂ) + 2 * (i : ℂ) + 2)
        = ∏ i ∈ Finset.range n, ((k : ℂ) + 2 * ((i + 1 : ℕ) : ℂ) + 2) :=
      Finset.prod_congr rfl (fun i _ => by push_cast; ring)
    rw [Finset.prod_range_succ']
    simp only [coefP]
    rw [ih (2 + k), hprod]
    push_cast
    ring

theorem coefP_zero (n : ℕ) : coefP n 0 = 2 ^ n * (n.factorial : ℂ) := by
  rw [coefP_eq_prod]
  have key : ∀ m : ℕ, ∏ i ∈ Finset.range m, (((0 : ℕ) : ℂ) + 2 * (i : ℂ) + 2)
      = 2 ^ m * (m.factorial : ℂ) := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      rw [Finset.prod_range_succ, ih, Nat.factorial_succ]
      push_cast
      ring
  exact key n

/-- Values at the saddle of the peeled towers. -/
theorem chainF_at_zero (G : ℕ → ℝ → ℂ) (n : ℕ) :
    ∀ k : ℕ, chainF G n k 0 = G (k + 2 * n) 0 / coefP n k := by
  induction n with
  | zero =>
    intro k
    simp [chainF, coefP]
  | succ n ih =>
    intro k
    show hadQ (1 + k) (chainF G n (2 + k)) 0 = _
    rw [hadQ_at_zero, ih (2 + k), show k + 2 * (n + 1) = 2 + k + 2 * n by omega]
    simp only [coefP]
    rw [div_div]
    congr 1
    push_cast
    ring

/-- **Equation (2.2).**  `g_j(0) = G^{(2j)}(0) / (2^j j!)`. -/
theorem chainF_coeff (G : ℕ → ℝ → ℂ) (n : ℕ) :
    chainF G n 0 0 = G (2 * n) 0 / (2 ^ n * (n.factorial : ℂ)) := by
  have h := chainF_at_zero G n 0
  rw [coefP_zero] at h
  simpa using h

end ThreeTen
end DirichletDivisor
