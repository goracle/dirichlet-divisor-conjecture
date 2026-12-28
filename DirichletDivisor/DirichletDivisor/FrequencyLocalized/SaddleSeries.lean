import DirichletDivisor.FrequencyLocalized.SaddleAlg

/-!
# WP9(a): the binomial series of `(1 − t)^{3/2}` with explicit tail (Hiary (4.34)–(4.36))

`f_k(y_k)` is `(1/(864 c²α₂³))·((1−t)^{3/2} − 1 + 3t/2 − 3t²/8)` with `t = 24 c α₂ (αk − α₁)`.
Here the coefficients `choose (3/2) n` are bounded by `3/2` (they are the paper's `g_l`, `|g_l| ≤ 1`
for `l ≥ 2`) and the Taylor tail after degree `S` is bounded by `(3/2)|x|^{S+1}/(1−|x|)`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen


theorem choose32_succ (n : ℕ) :
    Ring.choose (3/2 : ℝ) (n + 1) = Ring.choose (3/2 : ℝ) n * ((3/2 : ℝ) - n) / (n + 1) := by
  have h := fun m : ℕ => Ring.descPochhammer_eq_factorial_smul_choose (3/2 : ℝ) m
  have hs : (descPochhammer ℤ (n + 1)).smeval (3/2 : ℝ) =
      (descPochhammer ℤ n).smeval (3/2 : ℝ) * ((3/2 : ℝ) - n) := by
    simp [descPochhammer_succ_right, Polynomial.smeval_mul, Polynomial.smeval_natCast]
  rw [h (n+1), h n, nsmul_eq_mul, nsmul_eq_mul] at hs
  rw [Nat.factorial_succ] at hs
  push_cast at hs
  have hf : (n.factorial : ℝ) ≠ 0 := by positivity
  have : ((n : ℝ) + 1) * (n.factorial * Ring.choose (3/2 : ℝ) (n + 1)) =
      n.factorial * Ring.choose (3/2 : ℝ) n * ((3/2 : ℝ) - n) := by linarith
  have h2 : ((n : ℝ) + 1) * Ring.choose (3/2 : ℝ) (n + 1) = Ring.choose (3/2 : ℝ) n * ((3/2 : ℝ) - n) :=
    mul_left_cancel₀ hf (by linarith)
  rw [eq_div_iff (by positivity)]; linarith

theorem choose32_abs_le (n : ℕ) : |Ring.choose (3/2 : ℝ) n| ≤ 3 / 2 := by
  induction n with
  | zero => simp [Ring.choose_zero_right]; norm_num
  | succ n ih =>
    rw [choose32_succ]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [Ring.choose_zero_right]; norm_num
    · rw [abs_div, abs_mul]
      have h1 : |((3/2 : ℝ) - n)| ≤ (n : ℝ) + 1 := by
        have : (1 : ℝ) ≤ n := by exact_mod_cast hn
        rw [abs_le]; constructor <;> linarith
      have h2 : |((n : ℝ) + 1)| = (n : ℝ) + 1 := abs_of_pos (by positivity)
      rw [h2, div_le_iff₀ (by positivity)]
      nlinarith [abs_nonneg (Ring.choose (3/2 : ℝ) n), abs_nonneg ((3/2 : ℝ) - n)]

theorem binom32_hasSum (x : ℝ) (hx : |x| < 1) :
    HasSum (fun n : ℕ => Ring.choose (3/2 : ℝ) n * x ^ n) ((1 + x) ^ (3/2 : ℝ)) := by
  have h := (Real.one_add_rpow_hasFPowerSeriesOnBall_zero (a := 3/2)).hasSum (y := x)
    (by simpa [Metric.mem_eball, edist_dist, Real.dist_eq, ENNReal.ofReal_lt_one] using hx)
  have e : ∀ n : ℕ, (binomialSeries ℝ (3/2 : ℝ)).coeff n = Ring.choose (3/2 : ℝ) n := by
    intro n
    have := binomialSeries_apply ℝ (3/2 : ℝ) (n := n) (fun _ => (1 : ℝ))
    simpa [FormalMultilinearSeries.apply_eq_prod_smul_coeff] using this
  simpa [binomialSeries_apply, List.ofFn_const, List.prod_replicate, mul_comm, zero_add, e] using h

/-- **Binomial Taylor tail.** `|(1+x)^{3/2} − Σ_{i≤S} choose(3/2,i) x^i| ≤ (3/2)|x|^{S+1}/(1−|x|)`. -/
theorem binom32_tail (x : ℝ) (hx : |x| < 1) (S : ℕ) :
    |(1 + x) ^ (3/2 : ℝ) - ∑ i ∈ range (S + 1), Ring.choose (3/2 : ℝ) i * x ^ i| ≤
      (3 / 2) * |x| ^ (S + 1) / (1 - |x|) := by
  have h := binom32_hasSum x hx
  have h2 := (hasSum_nat_add_iff' (S + 1)).2 h
  have hg : HasSum (fun n : ℕ => (3 / 2) * |x| ^ (S + 1) * |x| ^ n)
      ((3 / 2) * |x| ^ (S + 1) / (1 - |x|)) := by
    have := (hasSum_geometric_of_lt_one (abs_nonneg x) hx).mul_left ((3 / 2) * |x| ^ (S + 1))
    simpa [div_eq_mul_inv] using this
  have hb : ∀ n : ℕ, ‖Ring.choose (3/2 : ℝ) (n + (S + 1)) * x ^ (n + (S + 1))‖ ≤
      (3 / 2) * |x| ^ (S + 1) * |x| ^ n := by
    intro n
    rw [Real.norm_eq_abs, abs_mul, abs_pow, pow_add]
    have := choose32_abs_le (n + (S + 1))
    calc |Ring.choose (3/2 : ℝ) (n + (S + 1))| * (|x| ^ n * |x| ^ (S + 1))
        ≤ (3 / 2) * (|x| ^ n * |x| ^ (S + 1)) :=
          mul_le_mul_of_nonneg_right this (by positivity)
      _ = (3 / 2) * |x| ^ (S + 1) * |x| ^ n := by ring
  have := tsum_of_norm_bounded hg hb
  rw [h2.tsum_eq] at this
  simpa [Real.norm_eq_abs] using this

theorem choose32_zero : Ring.choose (3/2 : ℝ) 0 = 1 := by simp [Ring.choose_zero_right]
theorem choose32_one : Ring.choose (3/2 : ℝ) 1 = 3 / 2 := by
  rw [choose32_succ 0, choose32_zero]; norm_num
theorem choose32_two : Ring.choose (3/2 : ℝ) 2 = 3 / 8 := by
  rw [choose32_succ 1, choose32_one]; norm_num

/-- The affine map `k ↦ t = 24 c α₂ (α k − α₁)` as a polynomial. -/
noncomputable def saddleTPoly (c a2 α α1 : ℝ) : Polynomial ℝ :=
  Polynomial.C (-(24 * c * a2 * α1)) + Polynomial.C (24 * c * a2 * α) * Polynomial.X

/-- The polynomial in `k` of degree `≤ S` approximating `f_k(y_k)` (the paper's `Σ_{s≤S} d_s k^s`). -/
noncomputable def saddlePoly (c a2 α α1 : ℝ) (S : ℕ) : Polynomial ℝ :=
  Polynomial.C (864 * c ^ 2 * a2 ^ 3)⁻¹ * ∑ l ∈ Finset.Ico 3 (S + 1),
    Polynomial.C (Ring.choose (3/2 : ℝ) l) * (-(saddleTPoly c a2 α α1)) ^ l

theorem saddleTPoly_eval (c a2 α α1 k : ℝ) :
    (saddleTPoly c a2 α α1).eval k = 24 * c * a2 * (α * k - α1) := by
  unfold saddleTPoly; simp; ring

/-- **`f_k(y_k)` as a polynomial in `k` with explicit tail** (Hiary (4.34)–(4.36)). -/
theorem saddleF_poly_approx (c a2 α α1 k : ℝ) (S : ℕ) (hS : 2 ≤ S) (hc : c ≠ 0) (ha : a2 ≠ 0)
    (ht : |24 * c * a2 * (α * k - α1)| < 1) :
    |saddleF c a2 (α * k - α1) (saddleY c a2 (α * k - α1)) - (saddlePoly c a2 α α1 S).eval k| ≤
      (864 * c ^ 2 * |a2| ^ 3)⁻¹ * ((3 / 2) * |24 * c * a2 * (α * k - α1)| ^ (S + 1) /
        (1 - |24 * c * a2 * (α * k - α1)|)) := by
  set u := α * k - α1 with hu
  set t := 24 * c * a2 * u with htdef
  have h1 : 0 ≤ 1 - 24 * c * a2 * u := by
    have := abs_lt.1 ht; linarith [this.2]
  rw [saddleF_at_saddle c a2 u hc ha h1]
  have hneg : |(-t)| < 1 := by rwa [abs_neg]
  have htail := binom32_tail (-t) hneg S
  have hD : (0 : ℝ) < 864 * c ^ 2 * |a2| ^ 3 := by positivity
  have hrp : (1 + -t) ^ (3/2 : ℝ) = (1 - t) * Real.sqrt (1 - t) := by
    have h1t : 0 < 1 - t := by have := abs_lt.1 ht; linarith [this.2]
    rw [show (3/2 : ℝ) = 1 + 1/2 by norm_num, Real.rpow_add (by linarith), Real.rpow_one,
      ← Real.sqrt_eq_rpow]; ring_nf
  have hsplit := Finset.sum_range_add_sum_Ico (fun i => Ring.choose (3/2 : ℝ) i * (-t) ^ i)
    (show 3 ≤ S + 1 by omega)
  have h3 : ∑ i ∈ Finset.range 3, Ring.choose (3/2 : ℝ) i * (-t) ^ i = 1 - 3 / 2 * t + 3 / 8 * t ^ 2 := by
    simp [Finset.sum_range_succ, choose32_zero, choose32_one, choose32_two]; ring
  have hev : (saddlePoly c a2 α α1 S).eval k = (864 * c ^ 2 * a2 ^ 3)⁻¹ *
      ∑ l ∈ Finset.Ico 3 (S + 1), Ring.choose (3/2 : ℝ) l * (-t) ^ l := by
    unfold saddlePoly
    simp [Polynomial.eval_finsetSum, saddleTPoly_eval, htdef, hu]
  have e36 : 36 * c * a2 * u = 3 / 2 * t := by rw [htdef]; ring
  have e216 : 216 * c ^ 2 * a2 ^ 2 * u ^ 2 = 3 / 8 * t ^ 2 := by rw [htdef]; ring
  have hDne : (864 * c ^ 2 * a2 ^ 3) ≠ 0 := by positivity
  have hneg2 : (1 - 24 * c * a2 * u) * Real.sqrt (1 - 24 * c * a2 * u) - 1 + 36 * c * a2 * u -
      216 * c ^ 2 * a2 ^ 2 * u ^ 2 = ((1 - t) * Real.sqrt (1 - t) - (1 - 3 / 2 * t + 3 / 8 * t ^ 2)) := by
    rw [e36, e216, ← htdef]; ring
  have hmain : ((1 - 24 * c * a2 * u) * Real.sqrt (1 - 24 * c * a2 * u) - 1 + 36 * c * a2 * u -
      216 * c ^ 2 * a2 ^ 2 * u ^ 2) / (864 * c ^ 2 * a2 ^ 3) -
      (saddlePoly c a2 α α1 S).eval k =
      ((1 + -t) ^ (3/2 : ℝ) - ∑ i ∈ Finset.range (S + 1), Ring.choose (3/2 : ℝ) i * (-t) ^ i) /
        (864 * c ^ 2 * a2 ^ 3) := by
    rw [hev, hneg2, ← hrp]
    have : ∑ i ∈ Finset.range (S + 1), Ring.choose (3/2 : ℝ) i * (-t) ^ i =
        (1 - 3 / 2 * t + 3 / 8 * t ^ 2) + ∑ l ∈ Finset.Ico 3 (S + 1), Ring.choose (3/2 : ℝ) l * (-t) ^ l := by
      rw [← hsplit, h3]
    rw [this]; field_simp; ring
  have hDabs : |864 * c ^ 2 * a2 ^ 3| = 864 * c ^ 2 * |a2| ^ 3 := by
    rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 864), abs_of_nonneg (sq_nonneg c), abs_pow]
  rw [hmain, abs_div, hDabs, div_eq_inv_mul]
  rw [abs_neg] at htail
  exact mul_le_mul_of_nonneg_left htail (by positivity)


theorem lin_pow_coeff_abs (a b : ℝ) (l s : ℕ) (M : ℝ) (hM : 0 ≤ M) :
    |((C a * X + C b) ^ l).coeff s| * M ^ s ≤ (|a| * M + |b|) ^ l := by
  have hexp : (C a * X + C b) ^ l = ∑ m ∈ range (l + 1), C (a ^ m * b ^ (l - m) * (l.choose m : ℝ)) * X ^ m := by
    rw [(Commute.all (C a * X) (C b)).add_pow]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hn : ((l.choose m : ℕ) : ℝ[X]) = C (l.choose m : ℝ) := by simp
    rw [hn, mul_pow, ← C_pow, ← C_pow]
    simp only [map_mul]
    ring
  have hc : ((C a * X + C b) ^ l).coeff s = if s ≤ l then a ^ s * b ^ (l - s) * (l.choose s : ℝ) else 0 := by
    rw [hexp, Polynomial.finsetSum_coeff]
    simp only [coeff_C_mul_X_pow]
    rw [Finset.sum_ite_eq]
    simp [Finset.mem_range, Nat.lt_succ_iff]
  rw [hc]
  split_ifs with h
  · have : |a ^ s * b ^ (l - s) * (l.choose s : ℝ)| * M ^ s = (l.choose s : ℝ) * (|a| * M) ^ s * |b| ^ (l - s) := by
      rw [abs_mul, abs_mul, abs_pow, abs_pow, Nat.abs_cast]; ring
    rw [this]
    have := (add_pow (|a| * M) |b| l)
    rw [this]
    have hsub : (l.choose s : ℝ) * (|a| * M) ^ s * |b| ^ (l - s) ≤
        ∑ m ∈ range (l + 1), (|a| * M) ^ m * |b| ^ (l - m) * (l.choose m : ℝ) :=
      le_trans (le_of_eq (by ring))
        (Finset.single_le_sum (f := fun m => (|a| * M) ^ m * |b| ^ (l - m) * (l.choose m : ℝ))
          (fun m _ => by positivity) (Finset.mem_range.2 (Nat.lt_succ_of_le h)))
    exact hsub
  · simp; positivity

theorem lin_pow_coeff_zero (a b : ℝ) (l s : ℕ) (h : l < s) :
    ((Polynomial.C a * Polynomial.X + Polynomial.C b) ^ l).coeff s = 0 := by
  apply Polynomial.coeff_eq_zero_of_natDegree_lt
  have h1 : (Polynomial.C a * Polynomial.X + Polynomial.C b).natDegree ≤ 1 := by
    refine (Polynomial.natDegree_add_le _ _).trans ?_
    simp only [max_le_iff]
    exact ⟨(Polynomial.natDegree_C_mul_le _ _).trans (by simp), by simp⟩
  have h2 := Polynomial.natDegree_pow_le (p := Polynomial.C a * Polynomial.X + Polynomial.C b) (n := l)
  nlinarith

theorem abs_sum_ite_bound (f g : ℕ → ℝ) (S s : ℕ) (K : ℝ) (hK : 0 ≤ K)
    (h : ∀ l ∈ Finset.Ico 3 (S + 1), |f l| * K ≤ if s ≤ l then g l else 0) :
    |∑ l ∈ Finset.Ico 3 (S + 1), f l| * K ≤ ∑ l ∈ Finset.Ico (max s 3) (S + 1), g l := by
  calc |∑ l ∈ Finset.Ico 3 (S + 1), f l| * K ≤ (∑ l ∈ Finset.Ico 3 (S + 1), |f l|) * K :=
        mul_le_mul_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) hK
    _ = ∑ l ∈ Finset.Ico 3 (S + 1), |f l| * K := Finset.sum_mul _ _ _
    _ ≤ ∑ l ∈ Finset.Ico 3 (S + 1), (if s ≤ l then g l else 0) := Finset.sum_le_sum h
    _ = ∑ l ∈ Finset.Ico (max s 3) (S + 1), g l := by
        rw [← Finset.sum_filter]
        refine Finset.sum_congr ?_ fun _ _ => rfl
        ext l; simp only [Finset.mem_filter, Finset.mem_Ico]; omega

/-- **Coefficient bound** for the saddle polynomial (Hiary (4.36)): with
`r = 24 c |α₂| (|α| M + |α₁|)`, `|d_s| M^s ≤ (864 c² |α₂|³)⁻¹ Σ_{l=max(s,3)}^{S} (3/2) r^l`. -/
theorem saddlePoly_coeff_bound (c a2 α α1 M : ℝ) (S s : ℕ) (hM : 0 ≤ M) :
    |(saddlePoly c a2 α α1 S).coeff s| * M ^ s ≤
      (864 * c ^ 2 * |a2| ^ 3)⁻¹ * ∑ l ∈ Finset.Ico (max s 3) (S + 1),
        (3 / 2) * (24 * |c| * |a2| * (|α| * M + |α1|)) ^ l := by
  have hneg : ∀ l : ℕ, (-(saddleTPoly c a2 α α1)) ^ l =
      (Polynomial.C (-(24 * c * a2 * α)) * Polynomial.X + Polynomial.C (24 * c * a2 * α1)) ^ l := by
    intro l
    have : -(saddleTPoly c a2 α α1) =
        Polynomial.C (-(24 * c * a2 * α)) * Polynomial.X + Polynomial.C (24 * c * a2 * α1) := by
      unfold saddleTPoly; simp only [map_neg]; ring
    rw [this]
  have hco : (saddlePoly c a2 α α1 S).coeff s = (864 * c ^ 2 * a2 ^ 3)⁻¹ *
      ∑ l ∈ Finset.Ico 3 (S + 1), Ring.choose (3/2 : ℝ) l *
        ((Polynomial.C (-(24 * c * a2 * α)) * Polynomial.X + Polynomial.C (24 * c * a2 * α1)) ^ l).coeff s := by
    unfold saddlePoly
    rw [Polynomial.coeff_C_mul, Polynomial.finsetSum_coeff]
    simp only [hneg, Polynomial.coeff_C_mul]
  have hDabs : |(864 * c ^ 2 * a2 ^ 3)⁻¹| = (864 * c ^ 2 * |a2| ^ 3)⁻¹ := by
    rw [abs_inv, abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 864), abs_of_nonneg (sq_nonneg c),
      abs_pow]
  have hr : |(-(24 * c * a2 * α))| * M + |24 * c * a2 * α1| = 24 * |c| * |a2| * (|α| * M + |α1|) := by
    rw [abs_neg]; simp only [abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 24)]; ring
  rw [hco, abs_mul, hDabs, mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have hterm : ∀ l ∈ Finset.Ico 3 (S + 1),
      |Ring.choose (3/2 : ℝ) l *
        ((Polynomial.C (-(24 * c * a2 * α)) * Polynomial.X + Polynomial.C (24 * c * a2 * α1)) ^ l).coeff s| * M ^ s ≤
      if s ≤ l then (3 / 2) * (24 * |c| * |a2| * (|α| * M + |α1|)) ^ l else 0 := by
    intro l _
    split_ifs with hsl
    · rw [abs_mul, mul_assoc]
      have h1 := lin_pow_coeff_abs (-(24 * c * a2 * α)) (24 * c * a2 * α1) l s M hM
      rw [hr] at h1
      exact mul_le_mul (choose32_abs_le l) h1 (by positivity) (by norm_num)
    · rw [lin_pow_coeff_zero _ _ l s (by omega)]; simp
  exact abs_sum_ite_bound _ _ S s _ (by positivity) hterm

/-- **Geometric form of (4.36)**: if `r ≤ ρ < 1` with `r = 24 |c α₂| (|α| M + |α₁|)`, then for
`s ≥ 3`, `|d_s| M^s ≤ (864 c² |α₂|³)⁻¹ · (3/2) ρ^s / (1 − ρ)`. -/
theorem saddlePoly_coeff_geom (c a2 α α1 M ρ : ℝ) (S s : ℕ) (hM : 0 ≤ M) (hs : 3 ≤ s)
    (hρ : 24 * |c| * |a2| * (|α| * M + |α1|) ≤ ρ) (hρ1 : ρ < 1) :
    |(saddlePoly c a2 α α1 S).coeff s| * M ^ s ≤
      (864 * c ^ 2 * |a2| ^ 3)⁻¹ * ((3 / 2) * ρ ^ s / (1 - ρ)) := by
  refine (saddlePoly_coeff_bound c a2 α α1 M S s hM).trans ?_
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  have hr0 : 0 ≤ 24 * |c| * |a2| * (|α| * M + |α1|) := by positivity
  have hρ0 : 0 ≤ ρ := hr0.trans hρ
  have hmax : max s 3 = s := max_eq_left hs
  rw [hmax]
  calc ∑ l ∈ Finset.Ico s (S + 1), (3 / 2) * (24 * |c| * |a2| * (|α| * M + |α1|)) ^ l
      ≤ ∑ l ∈ Finset.Ico s (S + 1), (3 / 2) * ρ ^ l :=
        Finset.sum_le_sum fun l _ => mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hr0 hρ l) (by norm_num)
    _ = (3 / 2) * ∑ l ∈ Finset.Ico s (S + 1), ρ ^ l := by rw [Finset.mul_sum]
    _ ≤ (3 / 2) * (ρ ^ s / (1 - ρ)) :=
        mul_le_mul_of_nonneg_left (geom_sum_Ico_le_of_lt_one hρ0 hρ1) (by norm_num)
    _ = (3 / 2) * ρ ^ s / (1 - ρ) := by ring

end ThreeTen
end DirichletDivisor
