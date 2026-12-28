import DirichletDivisor.FrequencyLocalized.LbSizes
import DirichletDivisor.FrequencyLocalized.RaySizes

/-!
# Per-call operation count of the large-`β` lead `lb55Val` (stated model)

`lb55Val` = `lbVal` = `valA + valC + valE`: six `sweepVal`s and one Airy value `vG`.  A `sweepVal`
runs `sweepN` far windows `fawVal N`, each using `N` Airy values (`ov i`, `i < N`), `N` ray values
(`rm k`, `k < N`) and `O(N²)` arithmetic (the binomial double sum).  With `A` operations per Airy
call and `R` per ray call this gives `lb55Ops`.  The model is stated (like `airyBoundedSelOps`),
not formally tied to the value definitions (risk R5).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `N` moment orders, `ns` sweep pieces, `A` ops per Airy call, `R` ops per ray call. -/
def lb55Ops (N ns A R : ℕ) : ℕ := 6 * ns * (N * A + N * R + 40 * N * N) + A + 100

theorem lb55Ops_le (N ns A R S : ℕ) (hN : N ≤ S) (hns : ns ≤ S) (hA : A ≤ S) (hR : R ≤ S)
    (hS : 1 ≤ S) : lb55Ops N ns A R ≤ 600 * S ^ 4 := by
  unfold lb55Ops
  have h1 : N * A ≤ S ^ 2 := by nlinarith
  have h2 : N * R ≤ S ^ 2 := by nlinarith
  have h3 : 40 * N * N ≤ 40 * S ^ 2 := by nlinarith
  have h4 : 6 * ns * (N * A + N * R + 40 * N * N) ≤ 6 * S * (42 * S ^ 2) := by
    apply Nat.mul_le_mul (by omega) (by omega)
  have h5 : 1 ≤ S ^ 4 := Nat.one_le_pow _ _ hS
  have h6 : S ≤ S ^ 4 := by
    calc S = S ^ 1 := by ring
      _ ≤ S ^ 4 := Nat.pow_le_pow_right hS (by norm_num)
  have h7 : S ^ 3 ≤ S ^ 4 := Nat.pow_le_pow_right hS (by norm_num)
  nlinarith

end ThreeTen
end DirichletDivisor
