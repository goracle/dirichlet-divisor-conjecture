import DirichletDivisor.Sladkey.EBound
import DirichletDivisor.Sladkey.RootEntry

set_option linter.style.whitespace false

/-!
# Sladkey: explicit bounds on `E⁻`, `E⁺`

With `σ = √(n/D)`, `a = K + 2p`, `T = aσ` and `d = T − u`:

* `Eof_gap_le`   : `E(u) ≤ 2D d² / (σ − a d)` whenever `a d < σ`, `u ≥ 0`, `u² ≥ 4pn`;
  (this is `E ≤ 2κθ² / (1 − κ a θ / D)`, since `σ = D/κ`);
* `Eof_le_of_abs`: if `|d| ≤ 1` and `a < σ`, then `E(u) ≤ 2D / (σ − a)`;
* `u4Raw_bounds` : `u₄raw ≤ T < u₄raw + 1`, i.e. `t₀ = ⌊T⌋`, `θ = T − t₀ ∈ [0,1)`;
* `Eminus_le`, `Eplus_le` : the bound at `t₀ = u₄raw` (left child, `E⁻`) and `t₅ = u₄raw + 1`
  (right child, `E⁺`) of a post-strip node with `u₄raw ≥ c₁ + 1`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem sigma_facts (F : Farey) (n : ℝ) (hp : 0 < F.p) (hn : 0 ≤ n) :
    (0 : ℝ) < F.D ∧ ((F.K : ℝ) + 2 * (F.p : ℝ)) ^ 2 = 4 * (F.p : ℝ) * (F.D : ℝ) + 1 ∧
      n = (F.D : ℝ) * Real.sqrt (n / (F.D : ℝ)) ^ 2 := by
  have hK2R : (F.K : ℝ) ^ 2 = 4 * (F.p : ℝ) * (F.q : ℝ) + 1 := by exact_mod_cast F.K_sq
  have hDR : (F.D : ℝ) = (F.p : ℝ) + (F.q : ℝ) + (F.K : ℝ) := by exact_mod_cast F.D_eq
  have hDpos : (0 : ℝ) < F.D := by
    have : 0 < F.D := lt_of_lt_of_le hp F.p_lt_D.le
    exact_mod_cast this
  refine ⟨hDpos, ?_, ?_⟩
  · rw [hDR]; linear_combination hK2R
  · rw [Real.sq_sqrt (by positivity)]; field_simp

/-- `E(u) ≤ 2D d² / (σ − a d)`, `d = T − u`. -/
theorem Eof_gap_le (F : Farey) (n u : ℝ) (hp : 0 < F.p) (hn : 0 < n) (hu0 : 0 ≤ u)
    (hdisc : 4 * (F.p : ℝ) * n ≤ u ^ 2)
    (hgap : ((F.K : ℝ) + 2 * (F.p : ℝ)) *
        (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u) < Real.sqrt (n / (F.D : ℝ))) :
    Eof F n u ≤ 2 * (F.D : ℝ) *
        (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u) ^ 2 /
      (Real.sqrt (n / (F.D : ℝ)) - ((F.K : ℝ) + 2 * (F.p : ℝ)) *
        (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u)) := by
  obtain ⟨hD, hT, hnσ⟩ := sigma_facts F n hp hn.le
  have hσpos : 0 < Real.sqrt (n / (F.D : ℝ)) := Real.sqrt_pos.mpr (by positivity)
  have hden : ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) * u - 4 * (F.p : ℝ) * n =
      Real.sqrt (n / (F.D : ℝ)) * (Real.sqrt (n / (F.D : ℝ)) - ((F.K : ℝ) + 2 * (F.p : ℝ)) *
        (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u)) := by
    linear_combination (Real.sqrt (n / (F.D : ℝ))) ^ 2 * hT + (-4 * (F.p : ℝ)) * hnσ
  have hsub : 0 < Real.sqrt (n / (F.D : ℝ)) - ((F.K : ℝ) + 2 * (F.p : ℝ)) *
        (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u) := by linarith
  have hpos : 4 * (F.p : ℝ) * n <
      (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ))) * u := by
    have := mul_pos hσpos hsub
    linarith [hden, this]
  refine (Eof_le_div F n u hp hn hu0 hdisc hpos).trans (le_of_eq ?_)
  rw [hden]
  rw [div_eq_div_iff (mul_pos hσpos (mul_pos hσpos hsub)).ne' hsub.ne']
  linear_combination (2 * (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u) ^ 2 *
    (Real.sqrt (n / (F.D : ℝ)) - ((F.K : ℝ) + 2 * (F.p : ℝ)) *
      (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u))) * hnσ

theorem frac_aux (D a σ d : ℝ) (hD : 0 ≤ D) (ha0 : 0 ≤ a) (hσa : a < σ) (hd1 : d ≤ 1)
    (hd2 : -1 ≤ d) : 2 * D * d ^ 2 / (σ - a * d) ≤ 2 * D / (σ - a) := by
  have hp1 : 0 < σ - a * d := by nlinarith [mul_le_mul_of_nonneg_left hd1 ha0]
  have hp2 : 0 < σ - a := by linarith
  have h2 : 0 ≤ σ + (σ - a) * d := by
    nlinarith [mul_nonneg (sub_nonneg.2 hσa.le) (by linarith : 0 ≤ d + 1)]
  rw [div_le_div_iff₀ hp1 hp2]
  nlinarith [mul_nonneg (mul_nonneg hD (sub_nonneg.2 hd1)) h2]

/-- `E(u) ≤ 2D / (σ − a)` when `|T − u| ≤ 1` and `a < σ`. -/
theorem Eof_le_of_abs (F : Farey) (n u : ℝ) (hp : 0 < F.p) (hn : 0 < n) (hu0 : 0 ≤ u)
    (hdisc : 4 * (F.p : ℝ) * n ≤ u ^ 2)
    (hd1 : ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u ≤ 1)
    (hd2 : -1 ≤ ((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u)
    (hσa : (F.K : ℝ) + 2 * (F.p : ℝ) < Real.sqrt (n / (F.D : ℝ))) :
    Eof F n u ≤ 2 * (F.D : ℝ) / (Real.sqrt (n / (F.D : ℝ)) - ((F.K : ℝ) + 2 * (F.p : ℝ))) := by
  obtain ⟨hD, _, _⟩ := sigma_facts F n hp hn.le
  have ha0 : (0 : ℝ) ≤ (F.K : ℝ) + 2 * (F.p : ℝ) := by positivity
  have hgap : ((F.K : ℝ) + 2 * (F.p : ℝ)) *
      (((F.K : ℝ) + 2 * (F.p : ℝ)) * Real.sqrt (n / (F.D : ℝ)) - u) <
        Real.sqrt (n / (F.D : ℝ)) := by
    nlinarith [mul_le_mul_of_nonneg_left hd1 ha0]
  exact (Eof_gap_le F n u hp hn hu0 hdisc hgap).trans
    (frac_aux _ _ _ _ hD.le ha0 hσa hd1 hd2)

/-- `u₄raw = ⌊T⌋`: `u₄raw ≤ T < u₄raw + 1` with `T = (K+2p)√(n/D)`. -/
theorem u4Raw_bounds (n : ℕ) (N2 : Node) (hD : 0 < N2.F.D) :
    ((N2.u4Raw n : ℕ) : ℝ) ≤ ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) ∧
    ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) <
      ((N2.u4Raw n : ℕ) : ℝ) + 1 := by
  have hb := sqrt_div_bounds ((N2.F.K + 2 * N2.F.p) ^ 2 * n) N2.F.D hD
  have hDR : (0 : ℝ) < N2.F.D := by exact_mod_cast hD
  have e : Real.sqrt ((((N2.F.K + 2 * N2.F.p) ^ 2 * n : ℕ) : ℝ) / (N2.F.D : ℝ)) =
      ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ)) * Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) := by
    push_cast
    rw [mul_div_assoc, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity)]
  rw [e] at hb
  unfold Node.u4Raw
  exact hb

/-- Bound for `E⁻` at `t₀ = u₄raw` (left child), `a < σ`, `u₄raw ≥ c₁ + 1`. -/
theorem Eminus_le (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (hu : N2.c1 + 1 ≤ N2.u4Raw n)
    (hσa : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    Eof N2.F (n : ℝ) ((N2.u4Raw n : ℕ) : ℝ) ≤
      2 * (N2.F.D : ℝ) / (Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) - ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ))) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hdN : 4 * N2.F.p * n < (N2.u4Raw n) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left hu 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ ((N2.u4Raw n : ℕ) : ℝ) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((N2.u4Raw n) ^ 2 : ℕ) : ℝ) := by exact_mod_cast hdN
    push_cast at this; linarith
  exact Eof_le_of_abs N2.F (n : ℝ) _ hp (by exact_mod_cast hn) (Nat.cast_nonneg _) hdR
    (by linarith) (by linarith) hσa

/-- Bound for `E⁺` at `t₅ = u₄raw + 1` (right child). -/
theorem Eplus_le (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p) (hn : 0 < n)
    (hu : N2.c1 + 1 ≤ N2.u4Raw n)
    (hσa : (N2.F.K : ℝ) + 2 * (N2.F.p : ℝ) < Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    Eof N2.F (n : ℝ) (((N2.u4Raw n : ℕ) : ℝ) + 1) ≤
      2 * (N2.F.D : ℝ) / (Real.sqrt ((n : ℝ) / (N2.F.D : ℝ)) - ((N2.F.K : ℝ) + 2 * (N2.F.p : ℝ))) := by
  have hD : 0 < N2.F.D := lt_of_lt_of_le hp N2.F.p_lt_D.le
  obtain ⟨b1, b2⟩ := u4Raw_bounds n N2 hD
  have hdN : 4 * N2.F.p * n < (N2.u4Raw n) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left hu 2)
  have hdR : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ (((N2.u4Raw n : ℕ) : ℝ) + 1) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((N2.u4Raw n) ^ 2 : ℕ) : ℝ) := by exact_mod_cast hdN
    push_cast at this
    nlinarith [Nat.cast_nonneg (α := ℝ) (N2.u4Raw n)]
  exact Eof_le_of_abs N2.F (n : ℝ) _ hp (by exact_mod_cast hn) (by positivity) hdR
    (by linarith) (by linarith) hσa

end Sladkey
end DirichletDivisor
