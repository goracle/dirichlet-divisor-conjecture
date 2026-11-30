import DirichletDivisor.Sladkey.RootBox

set_option linter.style.whitespace false

/-!
# Sladkey: survival forces `K` small on a right chain  (right_chain_strips Lemma 9)

Let `R` be a right child that survives its strips (`h_R ≥ C + 1`).  With `M = K_R = K + 2q`,
`σ = √(n/D)`, `r = √(M² − 1) = 2√(qD)`:

* `v₅ + c₂ ≤ M σ`                         (`right_s_le`, the tangent bound);
* `r σ = 2√(qn) < c₂ + 1`                 (offset invariant `4qn < (c₂+1)²`);

so `C < (M − r) σ = σ / (M + r)`, i.e. `C (M + r) ≤ σ`.  Squaring and multiplying by `M² − 1 = 4qD`,

`C² (M+r)² (M²−1) ≤ 4 q n`,   and for `M ≥ 10` (`r ≥ 0.99 M`) this gives `3.9 · C² · M⁴ ≤ 4 q n`.

(The note's `M < 1.02 (qn)^{1/4} / √C` is this inequality; it is kept in polynomial form, no `rpow`.)

* `K_small_real`  : the real inequality;
* `right_K_small` : at a right child of a branch node.
-/

namespace DirichletDivisor
namespace Sladkey

theorem K_small_real (q D n σ M c2 v5 C : ℝ) (hq : 0 ≤ q) (hD : 0 < D) (hσ : 0 < σ)
    (hn : n = D * σ ^ 2) (hM2 : M ^ 2 = 4 * q * D + 1) (hM : 10 ≤ M) (hc2 : 0 ≤ c2)
    (hoff : 4 * q * n < (c2 + 1) ^ 2) (hv : v5 + c2 ≤ M * σ) (hC : C + 1 ≤ v5) (hC0 : 0 ≤ C) :
    39 / 10 * C ^ 2 * M ^ 4 ≤ 4 * q * n := by
  have hM0 : 0 ≤ M := by linarith
  have hM100 : 100 ≤ M ^ 2 := by nlinarith
  have hM1 : 0 ≤ M ^ 2 - 1 := by linarith
  set r := Real.sqrt (M ^ 2 - 1) with hr
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = M ^ 2 - 1 := Real.sq_sqrt hM1
  have hsq4 : σ ^ 2 * (M ^ 2 - 1) = 4 * q * n := by
    rw [hn]; linear_combination σ ^ 2 * hM2
  have hrσ : r * σ < c2 + 1 := by
    by_contra hcon
    push_neg at hcon
    have h1 := pow_le_pow_left₀ (by linarith : (0 : ℝ) ≤ c2 + 1) hcon 2
    have e : (r * σ) ^ 2 = 4 * q * n := by
      rw [mul_pow, hr2]; linarith [hsq4]
    linarith [h1, e, hoff]
  have hCl : C < (M - r) * σ := by nlinarith [hv, hC, hrσ]
  have hMr : 0 < M + r := by linarith
  have e1 : (M - r) * σ * (M + r) = σ := by linear_combination (-σ) * hr2
  have hz : C * (M + r) ≤ σ := by
    have := mul_le_mul_of_nonneg_right hCl.le hMr.le
    linarith [e1]
  have hz0 : 0 ≤ C * (M + r) := by positivity
  have hsq := pow_le_pow_left₀ hz0 hz 2
  have hmain : (C * (M + r)) ^ 2 * (M ^ 2 - 1) ≤ 4 * q * n := by
    calc (C * (M + r)) ^ 2 * (M ^ 2 - 1) ≤ σ ^ 2 * (M ^ 2 - 1) :=
          mul_le_mul_of_nonneg_right hsq hM1
      _ = 4 * q * n := hsq4
  have hr99 : 99 / 100 * M ≤ r := by
    by_contra hcon
    push_neg at hcon
    nlinarith [mul_pos (sub_pos.2 hcon) (by linarith : 0 < 99 / 100 * M + r), hr2, hM100]
  have h1 : (199 / 100 * M) ^ 2 ≤ (M + r) ^ 2 :=
    pow_le_pow_left₀ (by positivity) (by linarith) 2
  have h2 : 99 / 100 * M ^ 2 ≤ M ^ 2 - 1 := by nlinarith [hM100]
  have h3 : (199 / 100 * M) ^ 2 * (99 / 100 * M ^ 2) ≤ (M + r) ^ 2 * (M ^ 2 - 1) :=
    mul_le_mul h1 h2 (by positivity) (by positivity)
  have h4 := mul_le_mul_of_nonneg_left h3 (sq_nonneg C)
  nlinarith [h4, hmain, mul_nonneg (sq_nonneg C) (pow_nonneg hM0 4)]

/-- **Lemma 9 at a right child.**  If `R = child2 u₇ v₅` of the post-strip node `N2` has
`v₅ ≥ C + 1` (`C ≤ 10`, `q n ≥ 10⁶`), then `3.9 · C² · K_R⁴ ≤ 4 q n`, `K_R = K + 2q`.
(For `K_R < 10` the claim is trivial from `q n ≥ 10⁶`.) -/
theorem right_K_small (n : ℕ) (hn : 0 < n) (N2 : Node) (hp : 0 < N2.F.p)
    (hoff : 4 * N2.F.q * n < (N2.c2 + 1) ^ 2) (u4 v5 : ℕ)
    (hu : u4 + N2.c1 = N2.u4Raw n) (hv : (v5 : ℤ) = N2.Vfloor n (u4 + 1))
    (hHq : (N2.F.q : ℤ) * (((u4 : ℤ) + (N2.c1 : ℤ)) + 1) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2)
    (C : ℕ) (hC : C + 1 ≤ v5) (hC10 : C ≤ 10) (hqn : 1000000 ≤ N2.F.q * n) :
    (39 / 10 : ℝ) * (C : ℝ) ^ 2 * ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) ^ 4 ≤
      4 * (N2.F.q : ℝ) * (n : ℝ) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hK2 : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.q : ℝ) + 1 := by
    exact_mod_cast N2.F.K_sq
  have hDe : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have hM2 : ((N2.F.K : ℝ) + 2 * (N2.F.q : ℝ)) ^ 2 = 4 * (N2.F.q : ℝ) * (N2.F.D : ℝ) + 1 := by
    rw [hDe]; linear_combination hK2
  have hsS := right_s_le n hn N2 hp u4 v5 hu hv hHq
  set σ : ℝ := Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) with hσdef
  have hσ : 0 < σ := Real.sqrt_pos.2 (div_pos hnR hDR)
  have hσ2 : σ ^ 2 = (n : ℝ) / (N2.F.D : ℝ) := Real.sq_sqrt (div_pos hnR hDR).le
  have hDne : (N2.F.D : ℝ) ≠ 0 := hDR.ne'
  have hn' : (n : ℝ) = (N2.F.D : ℝ) * σ ^ 2 := by rw [hσ2]; field_simp
  have hoffR : 4 * (N2.F.q : ℝ) * (n : ℝ) < ((N2.c2 : ℝ) + 1) ^ 2 := by exact_mod_cast hoff
  have hCR : (C : ℝ) + 1 ≤ (v5 : ℝ) := by exact_mod_cast hC
  by_cases hM : 10 ≤ N2.F.K + 2 * N2.F.q
  swap
  · have h9 : N2.F.K + 2 * N2.F.q ≤ 9 := by omega
    have h9R : (N2.F.K : ℝ) + 2 * (N2.F.q : ℝ) ≤ 9 := by exact_mod_cast h9
    have hM0 : (0 : ℝ) ≤ (N2.F.K : ℝ) + 2 * (N2.F.q : ℝ) := by positivity
    have h94 := pow_le_pow_left₀ hM0 h9R 4
    have hC10R : (C : ℝ) ≤ 10 := by exact_mod_cast hC10
    have hC0 : (0 : ℝ) ≤ C := Nat.cast_nonneg _
    have hC2 : (C : ℝ) ^ 2 ≤ 100 := by nlinarith
    have hqnR : (1000000 : ℝ) ≤ (N2.F.q : ℝ) * (n : ℝ) := by exact_mod_cast hqn
    have := mul_le_mul hC2 h94 (pow_nonneg hM0 4) (by norm_num)
    nlinarith
  have hMR : (10 : ℝ) ≤ (N2.F.K : ℝ) + 2 * (N2.F.q : ℝ) := by exact_mod_cast hM
  exact K_small_real (N2.F.q : ℝ) (N2.F.D : ℝ) (n : ℝ) σ _ (N2.c2 : ℝ) (v5 : ℝ) (C : ℝ)
    (Nat.cast_nonneg _) hDR hσ hn' hM2 hMR (Nat.cast_nonneg _) hoffR hsS hCR (Nat.cast_nonneg _)

end Sladkey
end DirichletDivisor
