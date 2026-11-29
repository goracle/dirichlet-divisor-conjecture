import DirichletDivisor.Sladkey.Main

set_option linter.style.whitespace false

/-!
# Sladkey: the `n^(1/3)` form of the final statement

`sladkey_total_theta` is stated with `t` a positive real satisfying `(n : ℝ) = t ^ 3`.
Here we record that such a `t` is `n ^ (1/3)`, so `t * ln n` is `n^(1/3) * ln n`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem cbrt_eq_rpow (n : ℕ) (t : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3) :
    t = (n : ℝ) ^ ((1 : ℝ) / 3) := by
  rw [hn, ← Real.rpow_natCast, ← Real.rpow_mul ht.le]
  norm_num

/-- Any bound of the form `A * t * ln n ≤ S` is the same as `A * (n^(1/3) * ln n) ≤ S`. -/
theorem tlog_eq_rpow (n : ℕ) (t : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3) (A : ℝ) :
    A * t * Real.log n = A * ((n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n) := by
  rw [← cbrt_eq_rpow n t ht hn]
  ring

end Sladkey
end DirichletDivisor
