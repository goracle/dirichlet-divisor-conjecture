import DirichletDivisor.FrequencyLocalized.QuadOuterTermValue
import DirichletDivisor.FrequencyLocalized.AirySelSizes

/-!
# Sizes of the large-`β` lead parameters

`lbN0` (the number of Airy moment orders) and the derived accuracies of `lbParE` are
logarithmic in the polynomially bounded data.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem lbN0_le (B σ nmax ε1 : ℝ) (a e f : ℕ) (hσ : 0 < σ) (hε : 0 < ε1)
    (hn : |nmax| * |B| ≤ 2 ^ a) (hσe : 1 / σ ≤ 2 ^ e) (hεf : 1 / ε1 ≤ 2 ^ f) :
    lbN0 B σ nmax ε1 ≤ a + e + f + 1 := by
  unfold lbN0
  have hx : |nmax| * |B| / (σ * ε1) ≤ 2 ^ (a + e + f) := by
    have : |nmax| * |B| / (σ * ε1) = (|nmax| * |B|) * (1 / σ) * (1 / ε1) := by field_simp
    rw [this, pow_add, pow_add]
    have h0 : 0 ≤ |nmax| * |B| := by positivity
    have h1 : 0 ≤ 1 / σ := by positivity
    have h2 : 0 ≤ 1 / ε1 := by positivity
    exact mul_le_mul (mul_le_mul hn hσe h1 (by positivity)) hεf h2 (by positivity)
  have hc : (⌈|nmax| * |B| / (σ * ε1)⌉₊ + 1 : ℕ) ≤ 2 ^ (a + e + f + 1) := by
    have h1 : ⌈|nmax| * |B| / (σ * ε1)⌉₊ ≤ 2 ^ (a + e + f) := Nat.ceil_le.2 (by exact_mod_cast hx)
    have h2 : 1 ≤ 2 ^ (a + e + f) := Nat.one_le_two_pow
    calc _ ≤ 2 ^ (a + e + f) + 2 ^ (a + e + f) := by omega
      _ = 2 ^ (a + e + f + 1) := by ring
  exact Nat.clog_le_of_le_pow hc

end ThreeTen
end DirichletDivisor
