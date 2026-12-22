module

public import DirichletDivisor.FrequencyLocalized.QuadAiryPolyWeight

@[expose] public section

namespace DirichletDivisor
namespace ThreeTen

/-- **Taylor tail of the complex exponential.**  If `‖x‖ ≤ r` and `n + 1 ≥ 2 r`, then
`‖exp x - Σ_{m<n} x^m / m!‖ ≤ 2 r^n / n!`.  This is the cross-term elimination of Hiary's I2
branch (the factor `e(y x / (2(s+1)L))` with `|y/(2(s+1)L)| < 1`). -/
theorem cexp_taylor_tail (x : ℂ) (r : ℝ) (n : ℕ) (hx : ‖x‖ ≤ r) (hn : 2 * r ≤ (n : ℝ) + 1) :
    ‖Complex.exp x - ∑ m ∈ Finset.range n, x ^ m / (m.factorial : ℂ)‖ ≤
      2 * r ^ n / (n.factorial : ℝ) := by
  have h : ‖x‖ / ((n.succ : ℕ) : ℝ) ≤ 1 / 2 := by
    rw [div_le_iff₀ (by positivity)]
    push_cast
    linarith
  refine (Complex.exp_bound' h).trans ?_
  have hf : 0 < (n.factorial : ℝ) := by positivity
  have hp : ‖x‖ ^ n ≤ r ^ n := pow_le_pow_left₀ (norm_nonneg x) hx n
  rw [div_mul_eq_mul_div, mul_comm, mul_div_assoc]
  calc 2 * (‖x‖ ^ n / (n.factorial : ℝ)) ≤ 2 * (r ^ n / (n.factorial : ℝ)) := by
        gcongr
    _ = 2 * r ^ n / (n.factorial : ℝ) := by ring
