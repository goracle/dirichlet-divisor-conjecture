module

public import DirichletDivisor.ChebCoeff

@[expose] public section

set_option linter.style.whitespace false

/-!
# Chebyshev interpolation at Chebyshev nodes: discrete orthogonality

`cheb_cos_sum n m = ∑_{j<n} cos(m θ_j)`, `θ_j = (2j+1)π/(2n)`: it vanishes unless `2n ∣ m`, in which
case it is `n (-1)^{m/(2n)}`.  Used to show that the sampled coefficients `d_k` differ from the
Chebyshev coefficients only by aliases `c_m`, `m ≡ ±k (mod 2n)`.
-/

open Finset

namespace DirichletDivisor

/-- Chebyshev node angle `θ_j = (2j+1)π/(2n)`. -/
noncomputable def chebAngle (n j : ℕ) : ℝ := (2 * j + 1) * Real.pi / (2 * n)

/-- `∑_{j<n} cos(m θ_j)`. -/
noncomputable def chebCosSum (n : ℕ) (m : ℤ) : ℝ := ∑ j ∈ range n, Real.cos (m * chebAngle n j)

theorem chebCosSum_eq_zero (n : ℕ) (hn : 0 < n) (m : ℤ) (hm : ¬ (2 * (n : ℤ)) ∣ m) :
    chebCosSum n m = 0 := by
  set α : ℝ := m * Real.pi / (2 * n) with hα
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hsin : Real.sin α ≠ 0 := by
    intro h
    obtain ⟨k, hk⟩ := Real.sin_eq_zero_iff.mp h
    apply hm
    refine ⟨k, ?_⟩
    have h1 : (m : ℝ) * Real.pi / (2 * n) = k * Real.pi := hk.symm
    have h2 : (m : ℝ) = 2 * n * k := by
      field_simp at h1
      have := Real.pi_pos
      nlinarith [h1]
    exact_mod_cast h2
  have hterm : ∀ j : ℕ, 2 * Real.sin α * Real.cos (m * chebAngle n j) =
      Real.sin (2 * (j + 1) * α) - Real.sin (2 * j * α) := by
    intro j
    have e : (m : ℝ) * chebAngle n j = (2 * j + 1) * α := by
      unfold chebAngle; rw [hα]; field_simp
    rw [e]
    have h1 : 2 * ((j : ℝ) + 1) * α = (2 * j + 1) * α + α := by ring
    have h2 : 2 * (j : ℝ) * α = (2 * j + 1) * α - α := by ring
    rw [h1, h2, Real.sin_add, Real.sin_sub]
    ring
  have hsum : 2 * Real.sin α * chebCosSum n m = 0 := by
    unfold chebCosSum
    rw [Finset.mul_sum]
    simp_rw [hterm]
    have := Finset.sum_range_sub (fun j : ℕ => Real.sin (2 * j * α)) n
    have e : ∀ j : ℕ, Real.sin (2 * ((j : ℝ) + 1) * α) = Real.sin (2 * ((j + 1 : ℕ) : ℝ) * α) := by
      intro j; push_cast; rfl
    simp_rw [e]
    rw [this]
    have : 2 * (n : ℝ) * α = m * Real.pi := by rw [hα]; field_simp
    rw [this]
    simp [Real.sin_int_mul_pi]
  have h2 : (2 * Real.sin α) ≠ 0 := mul_ne_zero two_ne_zero hsin
  exact (mul_eq_zero.mp hsum).resolve_left h2

theorem chebCosSum_mul (n : ℕ) (hn : 0 < n) (q : ℤ) :
    chebCosSum n (2 * n * q) = n * (-1 : ℝ) ^ q := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  unfold chebCosSum
  have : ∀ j ∈ range n, Real.cos (((2 * n * q : ℤ) : ℝ) * chebAngle n j) = (-1 : ℝ) ^ q := by
    intro j _
    have e : ((2 * n * q : ℤ) : ℝ) * chebAngle n j = ((q * (2 * j + 1) : ℤ) : ℝ) * Real.pi := by
      unfold chebAngle; push_cast; field_simp
    rw [e, Real.cos_int_mul_pi]
    rcases Int.even_or_odd q with hq | hq
    · rw [Even.neg_one_zpow hq, Even.neg_one_zpow (hq.mul_right _)]
    · have ho : Odd (q * (2 * (j : ℤ) + 1)) := hq.mul (by exact ⟨j, by ring⟩)
      rw [Odd.neg_one_zpow hq, Odd.neg_one_zpow ho]
  rw [Finset.sum_congr rfl this]
  simp

/-! ### Sampled coefficients and their aliasing -/

/-- Chebyshev node `x_j = (1 + cos θ_j)/2 ∈ [0,1]`. -/
noncomputable def chebNode (n j : ℕ) : ℝ := (1 + Real.cos (chebAngle n j)) / 2

theorem chebNode_mem (n j : ℕ) : 0 ≤ chebNode n j ∧ chebNode n j ≤ 1 := by
  unfold chebNode
  constructor <;> nlinarith [Real.neg_one_le_cos (chebAngle n j), Real.cos_le_one (chebAngle n j)]

theorem cheb_T_node (n j : ℕ) (m : ℕ) :
    (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * ((chebNode n j : ℝ) : ℂ) - 1) =
      ((Real.cos (m * chebAngle n j) : ℝ) : ℂ) := by
  have h : 2 * ((chebNode n j : ℝ) : ℂ) - 1 = Complex.cos ((chebAngle n j : ℝ) : ℂ) := by
    unfold chebNode
    rw [← Complex.ofReal_cos]
    push_cast
    ring
  rw [h, Polynomial.Chebyshev.T_complex_cos]
  push_cast
  rfl

/-- Weight `γ_k` (`1` for `k = 0`, else `2`). -/
def chebGamma (k : ℕ) : ℝ := if k = 0 then 1 else 2

/-- Alias coefficient `ε(m,k) = γ_k/(2n) (S(m-k) + S(m+k))`. -/
noncomputable def chebEps (n m k : ℕ) : ℝ :=
  chebGamma k / (2 * n) * (chebCosSum n ((m : ℤ) - k) + chebCosSum n ((m : ℤ) + k))

theorem chebEps_sum (n m k : ℕ) (hn : 0 < n) :
    chebGamma k / n * ∑ j ∈ range n, Real.cos (m * chebAngle n j) * Real.cos (k * chebAngle n j) =
      chebEps n m k := by
  unfold chebEps chebCosSum
  have : ∀ j ∈ range n, Real.cos (m * chebAngle n j) * Real.cos (k * chebAngle n j) =
      (Real.cos (((m : ℤ) - k : ℤ) * chebAngle n j) + Real.cos (((m : ℤ) + k : ℤ) * chebAngle n j)) / 2 := by
    intro j _
    push_cast
    have h1 : ((m : ℝ) - k) * chebAngle n j = m * chebAngle n j - k * chebAngle n j := by ring
    have h2 : ((m : ℝ) + k) * chebAngle n j = m * chebAngle n j + k * chebAngle n j := by ring
    rw [h1, h2, Real.cos_sub, Real.cos_add]
    ring
  rw [Finset.sum_congr rfl this, ← Finset.sum_div, Finset.sum_add_distrib]
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  field_simp

theorem chebCosSum_abs_le (n : ℕ) (m : ℤ) : |chebCosSum n m| ≤ n := by
  unfold chebCosSum
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ j ∈ range n, |Real.cos (m * chebAngle n j)| ≤ ∑ j ∈ range n, (1 : ℝ) :=
        Finset.sum_le_sum fun j _ => Real.abs_cos_le_one _
    _ = n := by simp

theorem chebCosSum_zero (n : ℕ) (hn : 0 < n) : chebCosSum n 0 = n := by
  have := chebCosSum_mul n hn 0
  simpa using this

theorem chebGamma_le (k : ℕ) : chebGamma k ≤ 2 := by unfold chebGamma; split_ifs <;> norm_num
theorem chebGamma_pos (k : ℕ) : 0 < chebGamma k := by unfold chebGamma; split_ifs <;> norm_num

theorem abs_chebEps_le (n m k : ℕ) (hn : 0 < n) : |chebEps n m k| ≤ 2 := by
  unfold chebEps
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have h1 := chebCosSum_abs_le n ((m : ℤ) - k)
  have h2 := chebCosSum_abs_le n ((m : ℤ) + k)
  have h3 : |chebCosSum n ((m : ℤ) - k) + chebCosSum n ((m : ℤ) + k)| ≤ 2 * n :=
    (abs_add_le _ _).trans (by linarith)
  rw [abs_mul, abs_of_pos (by have := chebGamma_pos k; positivity)]
  calc chebGamma k / (2 * n) * |chebCosSum n ((m : ℤ) - k) + chebCosSum n ((m : ℤ) + k)|
      ≤ chebGamma k / (2 * n) * (2 * n) :=
        mul_le_mul_of_nonneg_left h3 (by have := chebGamma_pos k; positivity)
    _ = chebGamma k := by field_simp
    _ ≤ 2 := chebGamma_le k

theorem chebEps_ne_zero (n m k : ℕ) (hn : 0 < n) (h : chebEps n m k ≠ 0) :
    (2 * (n : ℤ) ∣ (m : ℤ) - k) ∨ (2 * (n : ℤ) ∣ (m : ℤ) + k) := by
  by_contra hcon
  push_neg at hcon
  apply h
  unfold chebEps
  rw [chebCosSum_eq_zero n hn _ hcon.1, chebCosSum_eq_zero n hn _ hcon.2]
  simp

theorem chebEps_diag (n k : ℕ) (hn : 0 < n) (hk : k < n) : chebEps n k k = 1 := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  unfold chebEps
  have h0 : chebCosSum n ((k : ℤ) - k) = n := by simpa using chebCosSum_zero n hn
  rw [h0]
  by_cases hk0 : k = 0
  · subst hk0
    simp only [chebGamma, if_true]
    have : chebCosSum n ((0 : ℕ) + (0 : ℕ) : ℤ) = n := by simpa using chebCosSum_zero n hn
    rw [this]; field_simp; norm_num
  · have hne : ¬ (2 * (n : ℤ) ∣ (k : ℤ) + k) := by
      intro hd
      obtain ⟨q, hq⟩ := hd
      have hkpos : 0 < k := Nat.pos_of_ne_zero hk0
      have hq1 : (0 : ℤ) < q := by
        by_contra hq0; push_neg at hq0; nlinarith
      have hq2 : (q : ℤ) < 1 := by
        by_contra hq0; push_neg at hq0
        have : (2 * (n : ℤ)) ≤ 2 * n * q := by nlinarith
        omega
      omega
    rw [chebCosSum_eq_zero n hn _ hne]
    simp only [chebGamma, hk0, if_false]
    field_simp
    norm_num

/-- Aliases only occur at `m ≥ 2n - k`. -/
theorem chebEps_alias_ge (n m k : ℕ) (hn : 0 < n) (hk : k < n) (hmk : m ≠ k)
    (h : chebEps n m k ≠ 0) : 2 * n ≤ m + k := by
  rcases chebEps_ne_zero n m k hn h with ⟨q, hq⟩ | ⟨q, hq⟩
  · have hq0 : q ≠ 0 := by
      rintro rfl
      apply hmk
      omega
    by_cases hqp : 0 < q
    · have : (2 * (n : ℤ)) ≤ 2 * n * q := by nlinarith
      omega
    · have hqn : q ≤ -1 := by omega
      have : 2 * (n : ℤ) * q ≤ -(2 * n) := by nlinarith
      omega
  · by_cases hqp : 0 < q
    · have : (2 * (n : ℤ)) ≤ 2 * n * q := by nlinarith
      omega
    · have : 2 * (n : ℤ) * q ≤ 0 := by nlinarith
      have hm : (m : ℤ) + k = 0 := by omega
      exfalso
      apply hmk
      omega

/-! ### The sampled coefficients -/

/-- Sampled Chebyshev coefficient `d_k = (γ_k/n) ∑_j f(x_j) cos(k θ_j)`. -/
noncomputable def chebSample (n : ℕ) (f : ℂ → ℂ) (k : ℕ) : ℂ :=
  ((chebGamma k / n : ℝ) : ℂ) * ∑ j ∈ range n, f ((chebNode n j : ℝ) : ℂ) *
    ((Real.cos (k * chebAngle n j) : ℝ) : ℂ)

theorem chebSample_partial (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (c : ℕ → ℂ) (M : ℝ) (k : ℕ)
    (happ : ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
      ‖f (x : ℂ) - ∑ m ∈ Finset.range (d + 1),
          c m * (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d)
    (d : ℕ) :
    ‖chebSample n f k - ∑ m ∈ range (d + 1), c m * ((chebEps n m k : ℝ) : ℂ)‖ ≤
      4 * M * (1 / 2 : ℝ) ^ d := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  set A : ℂ := ((chebGamma k / n : ℝ) : ℂ) with hA
  set r : ℕ → ℂ := fun j => f ((chebNode n j : ℝ) : ℂ) -
      ∑ m ∈ range (d + 1), c m * ((Real.cos (m * chebAngle n j) : ℝ) : ℂ) with hr
  have hr_le : ∀ j, ‖r j‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d := by
    intro j
    have := happ d (chebNode n j) (chebNode_mem n j).1 (chebNode_mem n j).2
    simp only [cheb_T_node] at this
    exact this
  have hM0 : 0 ≤ M := by
    have h0 := (norm_nonneg _).trans (hr_le 0)
    by_contra hneg
    push_neg at hneg
    have : 2 * M * (1 / 2 : ℝ) ^ d < 0 := by
      have : (0 : ℝ) < (1 / 2) ^ d := by positivity
      nlinarith
    linarith
  have hexp : ∀ m, c m * ((chebEps n m k : ℝ) : ℂ) =
      A * ∑ j ∈ range n,
        c m * ((Real.cos (m * chebAngle n j) : ℝ) : ℂ) * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ) := by
    intro m
    have h := chebEps_sum n m k hn
    have h' : ((chebEps n m k : ℝ) : ℂ) = A * ∑ j ∈ range n,
        ((Real.cos (m * chebAngle n j) : ℝ) : ℂ) * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ) := by
      rw [← h, hA]; push_cast; rfl
    rw [h']
    simp only [mul_assoc]
    rw [← Finset.mul_sum]
    ring
  have key : chebSample n f k - ∑ m ∈ range (d + 1), c m * ((chebEps n m k : ℝ) : ℂ) =
      A * ∑ j ∈ range n, r j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ) := by
    simp_rw [hexp]
    unfold chebSample
    rw [← Finset.mul_sum, ← mul_sub, Finset.sum_comm (s := range (d + 1)), ← hA,
      ← Finset.sum_sub_distrib]
    congr 1
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [hr, sub_mul, Finset.sum_mul]
  rw [key, norm_mul]
  have hAn : ‖A‖ = chebGamma k / n := by
    rw [hA, Complex.norm_real, Real.norm_of_nonneg (by have := chebGamma_pos k; positivity)]
  rw [hAn]
  calc chebGamma k / n * ‖∑ j ∈ range n, r j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ)‖
      ≤ chebGamma k / n * (n * (2 * M * (1 / 2 : ℝ) ^ d)) := by
        refine mul_le_mul_of_nonneg_left ?_ (by have := chebGamma_pos k; positivity)
        refine (norm_sum_le _ _).trans ?_
        calc ∑ j ∈ range n, ‖r j * ((Real.cos (k * chebAngle n j) : ℝ) : ℂ)‖
            ≤ ∑ j ∈ range n, 2 * M * (1 / 2 : ℝ) ^ d := by
              refine Finset.sum_le_sum fun j _ => ?_
              rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
              calc ‖r j‖ * |Real.cos (k * chebAngle n j)| ≤ ‖r j‖ * 1 :=
                    mul_le_mul_of_nonneg_left (Real.abs_cos_le_one _) (norm_nonneg _)
                _ ≤ _ := by rw [mul_one]; exact hr_le j
          _ = n * (2 * M * (1 / 2 : ℝ) ^ d) := by simp
    _ = chebGamma k * (2 * M * (1 / 2 : ℝ) ^ d) := by field_simp
    _ ≤ 2 * (2 * M * (1 / 2 : ℝ) ^ d) :=
        mul_le_mul_of_nonneg_right (chebGamma_le k) (by positivity)
    _ = 4 * M * (1 / 2 : ℝ) ^ d := by ring

theorem hasSum_tailIndicator (N : ℕ) :
    HasSum (fun m : ℕ => if N ≤ m then (1 / 2 : ℝ) ^ m else 0) (2 * (1 / 2 : ℝ) ^ N) := by
  rw [← hasSum_nat_add_iff' N]
  · have h1 : HasSum (fun i : ℕ => (1 / 2 : ℝ) ^ N * (1 / 2 : ℝ) ^ i) ((1 / 2 : ℝ) ^ N * 2) :=
      hasSum_geometric_two.mul_left _
    have h2 : ∀ i : ℕ, (if N ≤ i + N then (1 / 2 : ℝ) ^ (i + N) else 0) =
        (1 / 2 : ℝ) ^ N * (1 / 2 : ℝ) ^ i := by
      intro i
      rw [if_pos (by omega), pow_add]; ring
    simp_rw [h2]
    have h3 : ∑ i ∈ range N, (if N ≤ i then (1 / 2 : ℝ) ^ i else 0) = 0 :=
      Finset.sum_eq_zero fun i hi => if_neg (by have := Finset.mem_range.mp hi; omega)
    rw [h3, sub_zero]  
    convert h1 using 1; ring
  
theorem chebAlias_tail (n : ℕ) (hn : 0 < n) (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ m, ‖c m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ m) (k : ℕ) (hk : k < n) (d : ℕ) (hd : k ≤ d) :
    ‖∑ m ∈ range (d + 1), c m * ((chebEps n m k : ℝ) : ℂ) - c k‖ ≤
      8 * M * (1 / 2 : ℝ) ^ (2 * n - k) := by
  have hkm : k ∈ range (d + 1) := Finset.mem_range.mpr (by omega)
  rw [← Finset.add_sum_erase _ _ hkm, chebEps_diag n k hn hk]
  simp only [Complex.ofReal_one, mul_one, add_sub_cancel_left]
  set N := 2 * n - k with hN
  refine (norm_sum_le _ _).trans ?_
  have hterm : ∀ m ∈ (range (d + 1)).erase k,
      ‖c m * ((chebEps n m k : ℝ) : ℂ)‖ ≤ 4 * M * (if N ≤ m then (1 / 2 : ℝ) ^ m else 0) := by
    intro m hm
    have hmk : m ≠ k := (Finset.mem_erase.mp hm).1
    by_cases he : chebEps n m k = 0
    · rw [he]; simp
      split_ifs <;> positivity
    · have hge := chebEps_alias_ge n m k hn hk hmk he
      rw [if_pos (by omega), norm_mul, Complex.norm_real, Real.norm_eq_abs]
      calc ‖c m‖ * |chebEps n m k| ≤ (2 * M * (1 / 2 : ℝ) ^ m) * 2 :=
            mul_le_mul (hc m) (abs_chebEps_le n m k hn) (abs_nonneg _) (by positivity)
        _ = 4 * M * (1 / 2 : ℝ) ^ m := by ring
  refine (Finset.sum_le_sum hterm).trans ?_
  rw [← Finset.mul_sum]
  have hsub : ∑ m ∈ (range (d + 1)).erase k, (if N ≤ m then (1 / 2 : ℝ) ^ m else 0) ≤
      ∑ m ∈ range (d + 1), (if N ≤ m then (1 / 2 : ℝ) ^ m else 0) :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _)
      (fun m _ _ => by split_ifs <;> positivity)
  have hfull : ∑ m ∈ range (d + 1), (if N ≤ m then (1 / 2 : ℝ) ^ m else 0) ≤
      2 * (1 / 2 : ℝ) ^ N :=
    sum_le_hasSum _ (fun m _ => by split_ifs <;> positivity) (hasSum_tailIndicator N)
  calc 4 * M * ∑ m ∈ (range (d + 1)).erase k, (if N ≤ m then (1 / 2 : ℝ) ^ m else 0)
      ≤ 4 * M * (2 * (1 / 2 : ℝ) ^ N) :=
        mul_le_mul_of_nonneg_left (hsub.trans hfull) (by positivity)
    _ = 8 * M * (1 / 2 : ℝ) ^ N := by ring

theorem norm_cheb_T_le_one (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) (k : ℕ) :
    ‖(Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 1 := by
  have hc : Real.cos (Real.arccos (2 * x - 1)) = 2 * x - 1 :=
    Real.cos_arccos (by linarith) (by linarith)
  have h : 2 * (x : ℂ) - 1 = Complex.cos ((Real.arccos (2 * x - 1) : ℝ) : ℂ) := by
    rw [← Complex.ofReal_cos, hc]; push_cast; ring
  rw [h, Polynomial.Chebyshev.T_complex_cos]
  have : Complex.cos (((k : ℤ) : ℂ) * ((Real.arccos (2 * x - 1) : ℝ) : ℂ)) =
      ((Real.cos (k * Real.arccos (2 * x - 1)) : ℝ) : ℂ) := by push_cast; rfl
  rw [this, Complex.norm_real, Real.norm_eq_abs]
  exact Real.abs_cos_le_one _

theorem chebSample_sub_le (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ m, ‖c m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ m)
    (happ : ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
      ‖f (x : ℂ) - ∑ m ∈ Finset.range (d + 1),
          c m * (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d)
    (k : ℕ) (hk : k < n) :
    ‖chebSample n f k - c k‖ ≤ 8 * M * (1 / 2 : ℝ) ^ (2 * n - k) := by
  have hb : ∀ d, k ≤ d → ‖chebSample n f k - c k‖ ≤
      4 * M * (1 / 2 : ℝ) ^ d + 8 * M * (1 / 2 : ℝ) ^ (2 * n - k) := by
    intro d hd
    have h1 := chebSample_partial n hn f c M k happ d
    have h2 := chebAlias_tail n hn c M hM hc k hk d hd
    calc ‖chebSample n f k - c k‖
        = ‖(chebSample n f k - ∑ m ∈ range (d + 1), c m * ((chebEps n m k : ℝ) : ℂ)) +
            (∑ m ∈ range (d + 1), c m * ((chebEps n m k : ℝ) : ℂ) - c k)‖ := by ring_nf
      _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 h2)
  have hlim : Filter.Tendsto (fun d : ℕ => 4 * M * (1 / 2 : ℝ) ^ d + 8 * M * (1 / 2 : ℝ) ^ (2 * n - k))
      Filter.atTop (nhds (4 * M * 0 + 8 * M * (1 / 2 : ℝ) ^ (2 * n - k))) :=
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)).const_mul (4 * M)).add_const _
  rw [mul_zero, zero_add] at hlim
  exact ge_of_tendsto hlim (Filter.eventually_atTop.mpr ⟨k, fun d hd => hb d hd⟩)

theorem head_geom (n : ℕ) :
    ∑ k ∈ range n, (1 / 2 : ℝ) ^ (2 * n - k) ≤ (1 / 2 : ℝ) ^ n := by
  have h1 : ∀ k ∈ range n, (1 / 2 : ℝ) ^ (2 * n - k) = (1 / 2 : ℝ) ^ n * (1 / 2 : ℝ) ^ (n - k) := by
    intro k hk
    have := Finset.mem_range.mp hk
    rw [← pow_add]; congr 1; omega
  rw [Finset.sum_congr rfl h1, ← Finset.mul_sum]
  have h2 : ∑ k ∈ range n, (1 / 2 : ℝ) ^ (n - k) ≤ 1 := by
    have hrefl := Finset.sum_range_reflect (fun j : ℕ => (1 / 2 : ℝ) ^ (j + 1)) n
    have : ∑ k ∈ range n, (1 / 2 : ℝ) ^ (n - k) =
        ∑ j ∈ range n, (1 / 2 : ℝ) ^ (n - 1 - j + 1) := by
      refine Finset.sum_congr rfl fun k hk => ?_
      have := Finset.mem_range.mp hk
      congr 1; omega
    rw [this, hrefl]
    have hs : HasSum (fun j : ℕ => (1 / 2 : ℝ) ^ (j + 1)) 1 := by
      have := hasSum_geometric_two.mul_left (1 / 2 : ℝ)
      convert this using 1
      · ext j; rw [pow_succ]; ring
      · norm_num
    exact sum_le_hasSum _ (fun j _ => by positivity) hs
  calc (1 / 2 : ℝ) ^ n * ∑ k ∈ range n, (1 / 2 : ℝ) ^ (n - k) ≤ (1 / 2 : ℝ) ^ n * 1 :=
        mul_le_mul_of_nonneg_left h2 (by positivity)
    _ = _ := mul_one _

/-- Chebyshev interpolation polynomial built from the sampled coefficients. -/
noncomputable def chebInterp (n : ℕ) (f : ℂ → ℂ) (x : ℂ) : ℂ :=
  ∑ k ∈ range n, chebSample n f k * (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * x - 1)

/-- **Interpolation error.** From values `f(x_j)` at the `n` Chebyshev nodes alone, the polynomial
`∑_{k<n} d_k T_k(2x-1)` approximates `f` on `[0,1]` within `12 M 2^{-n}`. -/
theorem chebInterp_error (n : ℕ) (hn : 0 < n) (f : ℂ → ℂ) (c : ℕ → ℂ) (M : ℝ) (hM : 0 ≤ M)
    (hc : ∀ m, ‖c m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ m)
    (happ : ∀ (d : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 →
      ‖f (x : ℂ) - ∑ m ∈ Finset.range (d + 1),
          c m * (Polynomial.Chebyshev.T ℂ (m : ℤ)).eval (2 * (x : ℂ) - 1)‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d)
    (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    ‖f (x : ℂ) - chebInterp n f (x : ℂ)‖ ≤ 12 * M * (1 / 2 : ℝ) ^ n := by
  set T : ℕ → ℂ := fun k => (Polynomial.Chebyshev.T ℂ (k : ℤ)).eval (2 * (x : ℂ) - 1) with hT
  have hT1 : ∀ k, ‖T k‖ ≤ 1 := fun k => norm_cheb_T_le_one x h0 h1 k
  have hb : ∀ d, n ≤ d → ‖f (x : ℂ) - chebInterp n f (x : ℂ)‖ ≤
      2 * M * (1 / 2 : ℝ) ^ d + 12 * M * (1 / 2 : ℝ) ^ n := by
    intro d hd
    have hsplit := Finset.sum_range_add_sum_Ico (fun k => c k * T k) (by omega : n ≤ d + 1)
    have e : f (x : ℂ) - chebInterp n f (x : ℂ) =
        (f (x : ℂ) - ∑ m ∈ range (d + 1), c m * T m) +
          ∑ k ∈ Finset.Ico n (d + 1), c k * T k +
          ∑ k ∈ range n, (c k - chebSample n f k) * T k := by
      unfold chebInterp
      rw [← hsplit]
      simp only [sub_mul, Finset.sum_sub_distrib]
      ring
    rw [e]
    have b1 : ‖f (x : ℂ) - ∑ m ∈ range (d + 1), c m * T m‖ ≤ 2 * M * (1 / 2 : ℝ) ^ d :=
      happ d x h0 h1
    have b2 : ‖∑ k ∈ Finset.Ico n (d + 1), c k * T k‖ ≤ 4 * M * (1 / 2 : ℝ) ^ n := by
      refine (norm_sum_le _ _).trans ?_
      have hI : ∑ k ∈ Finset.Ico n (d + 1), ‖c k * T k‖ ≤
          ∑ k ∈ range (d + 1), 2 * M * (if n ≤ k then (1 / 2 : ℝ) ^ k else 0) := by
        have : Finset.Ico n (d + 1) = (range (d + 1)).filter (fun k => n ≤ k) := by
          ext k; simp only [Finset.mem_Ico, Finset.mem_filter, Finset.mem_range]; omega
        rw [this, Finset.sum_filter]
        refine Finset.sum_le_sum fun k _ => ?_
        split_ifs with hk
        · rw [norm_mul]
          calc ‖c k‖ * ‖T k‖ ≤ (2 * M * (1 / 2 : ℝ) ^ k) * 1 :=
                mul_le_mul (hc k) (hT1 k) (norm_nonneg _) (by positivity)
            _ = _ := by ring
        · simp
      refine hI.trans ?_
      rw [← Finset.mul_sum]
      have hfull : ∑ m ∈ range (d + 1), (if n ≤ m then (1 / 2 : ℝ) ^ m else 0) ≤
          2 * (1 / 2 : ℝ) ^ n :=
        sum_le_hasSum _ (fun m _ => by split_ifs <;> positivity) (hasSum_tailIndicator n)
      calc 2 * M * ∑ m ∈ range (d + 1), (if n ≤ m then (1 / 2 : ℝ) ^ m else 0)
          ≤ 2 * M * (2 * (1 / 2 : ℝ) ^ n) := mul_le_mul_of_nonneg_left hfull (by positivity)
        _ = 4 * M * (1 / 2 : ℝ) ^ n := by ring
    have b3 : ‖∑ k ∈ range n, (c k - chebSample n f k) * T k‖ ≤ 8 * M * (1 / 2 : ℝ) ^ n := by
      refine (norm_sum_le _ _).trans ?_
      calc ∑ k ∈ range n, ‖(c k - chebSample n f k) * T k‖
          ≤ ∑ k ∈ range n, 8 * M * (1 / 2 : ℝ) ^ (2 * n - k) := by
            refine Finset.sum_le_sum fun k hk => ?_
            have hkn := Finset.mem_range.mp hk
            rw [norm_mul, norm_sub_rev]
            calc ‖chebSample n f k - c k‖ * ‖T k‖ ≤ (8 * M * (1 / 2 : ℝ) ^ (2 * n - k)) * 1 :=
                  mul_le_mul (chebSample_sub_le n hn f c M hM hc happ k hkn) (hT1 k)
                    (norm_nonneg _) (by positivity)
              _ = _ := by ring
        _ = 8 * M * ∑ k ∈ range n, (1 / 2 : ℝ) ^ (2 * n - k) := by rw [Finset.mul_sum]
        _ ≤ 8 * M * (1 / 2 : ℝ) ^ n := mul_le_mul_of_nonneg_left (head_geom n) (by positivity)
    calc _ ≤ ‖(f (x : ℂ) - ∑ m ∈ range (d + 1), c m * T m) +
            ∑ k ∈ Finset.Ico n (d + 1), c k * T k‖ +
          ‖∑ k ∈ range n, (c k - chebSample n f k) * T k‖ := norm_add_le _ _
      _ ≤ (‖f (x : ℂ) - ∑ m ∈ range (d + 1), c m * T m‖ +
            ‖∑ k ∈ Finset.Ico n (d + 1), c k * T k‖) +
          ‖∑ k ∈ range n, (c k - chebSample n f k) * T k‖ := by gcongr; exact norm_add_le _ _
      _ ≤ _ := by linarith
  have hlim : Filter.Tendsto (fun d : ℕ => 2 * M * (1 / 2 : ℝ) ^ d + 12 * M * (1 / 2 : ℝ) ^ n)
      Filter.atTop (nhds (2 * M * 0 + 12 * M * (1 / 2 : ℝ) ^ n)) :=
    ((tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)).const_mul (2 * M)).add_const _
  rw [mul_zero, zero_add] at hlim
  exact ge_of_tendsto hlim (Filter.eventually_atTop.mpr ⟨n, fun d hd => hb d hd⟩)

end DirichletDivisor
