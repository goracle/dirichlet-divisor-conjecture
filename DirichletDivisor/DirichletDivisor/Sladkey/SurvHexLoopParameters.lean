import DirichletDivisor.Sladkey.SurvHexLoopRoots

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-!
# Canonicalize the auxiliary cube-root cutoff in the loop theorem

`fallback_run_bound` asks for a natural cutoff `Nn` satisfying

* `400 * m^3 < n` implies `m ≤ Nn`, and
* `400 * Nn^3 ≤ n`.

This file defines that cutoff as the predecessor of the least `k` with
`n < 400 * k^3`.  It also specializes the loop survival theorem to the
canonical choices `C = 10`, `F = floor(sqrt n)`, and `c = 1/10000`.
-/

private theorem exists_nat_cube_cut (n : ℕ) : ∃ k : ℕ, n < 400 * k ^ 3 := by
  refine ⟨n + 1, ?_⟩
  have hn0 : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg _
  have hn2 : (0 : ℝ) ≤ (n : ℝ) ^ 2 := sq_nonneg _
  have hn3 : (0 : ℝ) ≤ (n : ℝ) ^ 3 := by positivity
  have hN : (n : ℝ) < ((400 * (n + 1) ^ 3 : ℕ) : ℝ) := by
    push_cast
    nlinarith [hn0, hn2, hn3]
  exact_mod_cast hN

/-- The least natural `k` for which `n < 400*k^3`, minus one. -/
noncomputable def rootLoopNn (n : ℕ) : ℕ := by
  classical
  exact Nat.find (exists_nat_cube_cut n) - 1

private theorem rootLoopNn_find_pos (n : ℕ) :
    0 < Nat.find (exists_nat_cube_cut n) := by
  have hs := Nat.find_spec (exists_nat_cube_cut n)
  by_contra h
  have hz : Nat.find (exists_nat_cube_cut n) = 0 := by omega
  rw [hz] at hs
  norm_num at hs

theorem rootLoopNn_succ (n : ℕ) :
    rootLoopNn n + 1 = Nat.find (exists_nat_cube_cut n) := by
  unfold rootLoopNn
  exact Nat.sub_add_cancel (rootLoopNn_find_pos n)

/-- The canonical cutoff satisfies the cubic upper-bound condition. -/
theorem rootLoopNn_cube_le (n : ℕ) :
    400 * rootLoopNn n ^ 3 ≤ n := by
  have hlt : rootLoopNn n < Nat.find (exists_nat_cube_cut n) := by
    rw [← rootLoopNn_succ n]
    omega
  have hnot : ¬ n < 400 * rootLoopNn n ^ 3 := by
    unfold rootLoopNn
    exact Nat.find_min (exists_nat_cube_cut n) hlt
  omega

/-- Every `m` below the strict cubic threshold is at most the canonical cutoff. -/
theorem le_rootLoopNn_of_cube_lt (n m : ℕ)
    (hm : 400 * m ^ 3 < n) : m ≤ rootLoopNn n := by
  by_contra hmn
  have hKm : rootLoopNn n + 1 ≤ m := by omega
  have hKmR : (rootLoopNn n : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast hKm
  have hcubeR : ((rootLoopNn n : ℝ) + 1) ^ 3 ≤ (m : ℝ) ^ 3 := by
    have hsum : 0 ≤ (m : ℝ) ^ 2 + (m : ℝ) * ((rootLoopNn n : ℝ) + 1) +
        ((rootLoopNn n : ℝ) + 1) ^ 2 := by positivity
    have hprod := mul_nonneg (sub_nonneg.mpr hKmR) hsum
    nlinarith [hprod]
  have hcube : (rootLoopNn n + 1) ^ 3 ≤ m ^ 3 := by exact_mod_cast hcubeR
  have hmul : 400 * (rootLoopNn n + 1) ^ 3 ≤ 400 * m ^ 3 :=
    Nat.mul_le_mul_left 400 hcube
  have hspec : n < 400 * (rootLoopNn n + 1) ^ 3 := by
    rw [rootLoopNn_succ]
    exact Nat.find_spec (exists_nat_cube_cut n)
  have hcontr : n < 400 * m ^ 3 := hspec.trans_le hmul
  omega

/-- Package all three cutoff facts, including positivity when `n ≥ 400`. -/
theorem rootLoopNn_bounds (n : ℕ) (hn400 : 400 ≤ n) :
    1 ≤ rootLoopNn n ∧
      (∀ m : ℕ, 400 * m ^ 3 < n → m ≤ rootLoopNn n) ∧
      400 * rootLoopNn n ^ 3 ≤ n := by
  have hpos : 1 ≤ rootLoopNn n := by
    have hK : 1 < Nat.find (exists_nat_cube_cut n) := by
      have hspec := Nat.find_spec (exists_nat_cube_cut n)
      by_contra h
      have heq : Nat.find (exists_nat_cube_cut n) = 1 := by
        have hp := rootLoopNn_find_pos n
        omega
      rw [heq] at hspec
      norm_num at hspec
      omega
    rw [← rootLoopNn_succ n] at hK
    omega
  refine ⟨hpos, ?_, rootLoopNn_cube_le n⟩
  intro m hm
  exact le_rootLoopNn_of_cube_lt n m hm

/--
The concrete loop survival theorem with its auxiliary parameters fixed.

The only remaining scale data are those of the lower-bound construction
(`X`, `c₀`, and `κ₀`).  The root-loop cutoff, recursion constants, fuel, and
fallback cutoff `Nn` are all canonical and are constructed here.
-/
theorem sladkey_total_theta_root_surv_hex_loop_auto
    (n : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (X : ℕ) (hX256 : 256 ≤ X)
    (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hκ₀le : κ₀ ≤ 3 / 10)
    (hXt : c₀ * t ≤ (X : ℝ))
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ Finset.Icc 1 X,
          ((run n 10 (Nat.sqrt n)
            (mkRoot s (rootLoopW n s) (rootLoopH n s)
              (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) ∧
    (∑ s ∈ Finset.Icc 1 X,
        ((run n 10 (Nat.sqrt n)
          (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      2 * (1 + (10 : ℝ)) *
          ((1 / 2 : ℝ) * t * (1 + (Real.log (1 / 20000 : ℝ) + Real.log n / 3))) +
        (7 / 6 * (4.8 / ((1 / 10000 : ℝ) * Real.sqrt 7))) * t * Real.log n := by
  have hn1000000 : 1000000 ≤ n :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).2
  have hn3 : 3 ≤ n := by omega
  have hF1 : 1 ≤ Nat.sqrt n := Nat.sqrt_pos.mpr (by omega)
  have hN := rootLoopNn_bounds n (by omega)
  exact sladkey_total_theta_root_surv_hex_loop
    n 10 (Nat.sqrt n) rfl le_rfl hF1
    (rootLoopNn n) t (1 / 10000 : ℝ)
    hn hn3 ht (by norm_num) (by norm_num)
    hN.1 hN.2.1 hN.2.2
    X hX256 c₀ κ₀ hc₀ hκ₀ hκ₀le hXt hXt2 hXsmall

end Sladkey
end DirichletDivisor
