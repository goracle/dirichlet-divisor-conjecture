module

public import DirichletDivisor.FrequencyLocalized.CubicNearPieces

@[expose] public section

set_option linter.style.whitespace false

/-!
# Near partition with Taylor degree `T` (polylog near evaluator)

`near_partition_eval_error_canonical` is already general in the Taylor degree `T`; the degree-`1`
instance `lemma53_near_explicit` forces `N ≳ 1/η` pieces.  With `T ≈ log(1/η)` the piece count is
`⌈π|t|(z-w)⌉ + 1`, independent of `η`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem two_pow_pred_le_factorial (n : ℕ) : 2 ^ (n - 1) ≤ n.factorial := by
  induction n with
  | zero => simp
  | succ k ih =>
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · simp
    · rw [Nat.factorial_succ]
      calc 2 ^ (k + 1 - 1) = 2 * 2 ^ (k - 1) := by
            rw [show k + 1 - 1 = (k - 1) + 1 by omega, pow_succ]; ring
        _ ≤ (k + 1) * k.factorial := by
            apply Nat.mul_le_mul (by omega) ih

/-- The Taylor-sum weight `∑_{r<T} (2π|t|)^r (1+R)^r / r!`, bounded by `exp(2π|t|(1+R))`. -/
theorem taylor_weight_le (t R : ℝ) (hR : 0 ≤ R) (T : ℕ) :
    ∑ r ∈ range T, (2 * Real.pi * |t|) ^ r * (1 + R) ^ r / (r.factorial : ℝ) ≤
      Real.exp (2 * Real.pi * |t| * (1 + R)) := by
  have h := Real.sum_le_exp_of_nonneg (x := 2 * Real.pi * |t| * (1 + R)) (by positivity) T
  refine le_trans (le_of_eq ?_) h
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [← mul_pow]

/-- **Per-piece near budget, degree `T`.** -/
theorem nearBudget_le_T (K s D e l T : ℕ) (ρ W a b t x₀ w z h R : ℝ) (k₀ : ℂ)
    (qz₁ qz₂ qw₁ qw₂ : ℤ) (hR0 : 0 ≤ R) (hx₀ : |x₀| ≤ R) (hh : 0 ≤ h) (hwz : z - w = 2 * h)
    (hTay : 2 * Real.pi * |t| * h ≤ 1) (η₂ : ℝ) (hη₂ : 0 ≤ η₂)
    (hzf : ∀ i < T, zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ ≤ η₂) :
    nearBudget K s D e l T ρ W a b t x₀ w z h R k₀ qz₁ qz₂ qw₁ qw₂ ≤
      ((s + 1 : ℕ) : ℝ) * R ^ l * (2 / (T.factorial : ℝ)) * (2 * h) +
        η₂ * Real.exp (2 * Real.pi * |t| * (1 + R)) := by
  unfold nearBudget
  have hfac : (0 : ℝ) < (T.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos T
  have hp0 : 0 ≤ 2 * Real.pi * |t| * h := by positivity
  have hp : (2 * Real.pi * |t| * h) ^ T ≤ 1 := pow_le_one₀ hp0 hTay
  have e1 : ((s + 1 : ℕ) : ℝ) * R ^ l * (2 * (2 * Real.pi * |t| * h) ^ T / (T.factorial : ℝ)) *
      |z - w| ≤ ((s + 1 : ℕ) : ℝ) * R ^ l * (2 / (T.factorial : ℝ)) * (2 * h) := by
    rw [hwz, abs_of_nonneg (show (0 : ℝ) ≤ 2 * h by linarith)]
    have : 2 * (2 * Real.pi * |t| * h) ^ T / (T.factorial : ℝ) ≤ 2 / (T.factorial : ℝ) := by
      apply div_le_div_of_nonneg_right _ hfac.le
      linarith
    gcongr
  have e2 : ∑ r ∈ range T, ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
      ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
        zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ ≤
      η₂ * Real.exp (2 * Real.pi * |t| * (1 + R)) := by
    have hterm : ∀ r ∈ range T,
        ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ *
          ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
            zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ ≤
        η₂ * ((2 * Real.pi * |t|) ^ r * (1 + R) ^ r / (r.factorial : ℝ)) := by
      intro r hr
      have hr' := mem_range.1 hr
      have hn : ‖(2 * (Real.pi : ℂ) * Complex.I * (t : ℂ)) ^ r / (r.factorial : ℂ)‖ =
          (2 * Real.pi * |t|) ^ r / (r.factorial : ℝ) := by
        rw [norm_div, norm_pow, Complex.norm_natCast]
        congr 2
        simp [Complex.norm_mul, abs_of_pos Real.pi_pos]
      rw [hn]
      have hs : ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
          zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂ ≤
          η₂ * (1 + R) ^ r := by
        calc _ ≤ ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * R ^ (r - i) * η₂ := by
              refine Finset.sum_le_sum fun i hi => ?_
              have hi' := mem_range.1 hi
              have h1 := hzf i (by omega)
              have h2 : |x₀| ^ (r - i) ≤ R ^ (r - i) := pow_le_pow_left₀ (abs_nonneg _) hx₀ _
              have hc0 : (0 : ℝ) ≤ ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) := by positivity
              calc ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
                    zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂
                  ≤ ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) * η₂ := mul_le_mul_of_nonneg_left h1 hc0
                _ ≤ ((r.choose i : ℕ) : ℝ) * R ^ (r - i) * η₂ := by gcongr
          _ = η₂ * (1 + R) ^ r := by
              rw [add_pow 1 R r, Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [one_pow, one_mul]
              ring
      calc (2 * Real.pi * |t|) ^ r / (r.factorial : ℝ) *
            ∑ i ∈ range (r + 1), ((r.choose i : ℕ) : ℝ) * |x₀| ^ (r - i) *
              zfBound K s D e (l + i) ρ W a b w z k₀ qz₁ qz₂ qw₁ qw₂
          ≤ (2 * Real.pi * |t|) ^ r / (r.factorial : ℝ) * (η₂ * (1 + R) ^ r) :=
            mul_le_mul_of_nonneg_left hs (by positivity)
        _ = η₂ * ((2 * Real.pi * |t|) ^ r * (1 + R) ^ r / (r.factorial : ℝ)) := by ring
    calc _ ≤ ∑ r ∈ range T, η₂ * ((2 * Real.pi * |t|) ^ r * (1 + R) ^ r / (r.factorial : ℝ)) :=
          Finset.sum_le_sum hterm
      _ = η₂ * ∑ r ∈ range T, (2 * Real.pi * |t|) ^ r * (1 + R) ^ r / (r.factorial : ℝ) := by
          rw [Finset.mul_sum]
      _ ≤ η₂ * Real.exp (2 * Real.pi * |t| * (1 + R)) :=
          mul_le_mul_of_nonneg_left (taylor_weight_le t R hR0 T) hη₂
  linarith

/-- **Near partition, Taylor degree `T`.**  `N ≥ π|t|(z-w)` pieces (no `1/η` term); the Taylor
truncation is absorbed by `4(s+1)R^l(z-w) ≤ η T!` and the far budgets by `N η₂ e^{2π|t|(1+R)} ≤ η/2`. -/
theorem near_partition_pieces_T (s l T : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (m K D e : ℕ)
    (hm : (((s : ℝ) - 1) / ((s : ℝ) + 1)) ^ m ≤ 1 / 2) (hsK : s ≤ K) (hKpos : 0 < K)
    (hT1 : 1 ≤ T) (N : ℕ) (hN : 0 < N) (hNt : Real.pi * |t| * (z - w) ≤ N)
    (hTf : 4 * ((s + 1 : ℕ) : ℝ) * R ^ l * (z - w) ≤ η * (T.factorial : ℝ))
    (η₂ : ℝ) (hη₂ : 0 < η₂)
    (hηE : (N : ℝ) * (η₂ * Real.exp (2 * Real.pi * |t| * (1 + R))) ≤ η / 2)
    (hP : ∀ i ∈ range N, ∀ i' ∈ range T, ∀ j ∈ range (l + i' + 1),
      ExplicitParams s (l + i' - j + 1) (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ)
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        (η₂ / (1 + farWeightSum (l + i') (w + (i : ℝ) * ((z - w) / N))
          (w + ((i : ℝ) + 1) * ((z - w) / N)))) K D e m) :
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
          (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  classical
  have hR0 : 0 ≤ R := (abs_nonneg w).trans (hR w ⟨le_rfl, hwz⟩)
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  set d : ℝ := (z - w) / N with hd
  have hd0 : 0 ≤ d := div_nonneg (sub_nonneg.2 hwz) hNpos.le
  have hNd : (N : ℝ) * d = z - w := by rw [hd]; field_simp
  have hpd : Real.pi * |t| * d ≤ 1 := by
    have h5 : Real.pi * |t| * d * N ≤ N := by
      calc Real.pi * |t| * d * N = Real.pi * |t| * (N * d) := by ring
        _ = Real.pi * |t| * (z - w) := by rw [hNd]
        _ ≤ N := hNt
    nlinarith
  have hT : 2 * Real.pi * |t| * (d / 2) / ((T : ℝ) + 1) ≤ 1 / 2 := by
    have hT1' : (1 : ℝ) ≤ T := by exact_mod_cast hT1
    have h1 : 2 * Real.pi * |t| * (d / 2) ≤ 1 := by nlinarith
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  obtain ⟨hρ0, hρ1, hneg, -, -⟩ := neg_one_pole_data s hs1
  have hfam : ∀ i ∈ range N, ∀ i' ∈ range T,
      farBudget K s D e (l + i') (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (a + 2 * b) b (-1)
        (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤ η₂ := by
    intro i hi i' hi'
    exact far_budget_explicit s (l + i') _ 1 hρ0 hρ1 m hm zero_le_one (a + 2 * b) b (-1) _ _
      ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) (by exact_mod_cast hneg) η₂ hη₂ K D e (hP i hi i' hi')
  have hmain := near_partition_eval_error_canonical K s D e l T N hKpos hsK hs1 hN a b t w z R hwz hR
    (by simpa [hd] using hT)
    (fun i => ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋) (fun _ => ⌊b * (K : ℝ) ^ 2⌋)
    (fun i => ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋) (fun _ => ⌊b * (K : ℝ) ^ 2⌋)
  refine hmain.trans ?_
  have hterm : ∀ i ∈ range N,
      nearBudget K s D e l T (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 a b t
          (w + ((i : ℝ) + 1 / 2) * d) (w + (i : ℝ) * d) (w + ((i : ℝ) + 1) * d) (d / 2) R
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * d)) * (K : ℝ)⌋
          ⌊b * (K : ℝ) ^ 2⌋ ⌊(a + 2 * b - (w + (i : ℝ) * d)) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋ ≤
        ((s + 1 : ℕ) : ℝ) * R ^ l * (2 / (T.factorial : ℝ)) * (2 * (d / 2)) +
          η₂ * Real.exp (2 * Real.pi * |t| * (1 + R)) := by
    intro i hi
    have hi' := mem_range.1 hi
    have hx : w + ((i : ℝ) + 1 / 2) * d ∈ Set.Icc w z := by
      refine ⟨by nlinarith [Nat.cast_nonneg (α := ℝ) i], ?_⟩
      have : (i : ℝ) + 1 ≤ N := by exact_mod_cast hi'
      nlinarith
    refine nearBudget_le_T K s D e l T _ _ a b t _ _ _ _ R _ _ _ _ _ hR0 (hR _ hx) (by positivity) ?_ ?_
      η₂ hη₂.le ?_
    · ring
    · nlinarith
    · intro i' hi'
      rw [zfBound_eq_farBudget]
      exact hfam i hi i' (mem_range.2 hi')
  have hfac : (0 : ℝ) < (T.factorial : ℝ) := by exact_mod_cast Nat.factorial_pos T
  calc _ ≤ ∑ _i ∈ range N, (((s + 1 : ℕ) : ℝ) * R ^ l * (2 / (T.factorial : ℝ)) * (2 * (d / 2)) +
          η₂ * Real.exp (2 * Real.pi * |t| * (1 + R))) := Finset.sum_le_sum hterm
    _ = (N : ℝ) * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 / (T.factorial : ℝ)) * (2 * (d / 2))) +
          (N : ℝ) * (η₂ * Real.exp (2 * Real.pi * |t| * (1 + R))) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul, mul_add]
    _ ≤ η / 2 + η / 2 := by
        refine add_le_add ?_ hηE
        have e1 : (N : ℝ) * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 / (T.factorial : ℝ)) * (2 * (d / 2))) =
            2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (z - w)) / (T.factorial : ℝ) := by
          rw [← hNd]; field_simp
        rw [e1, div_le_iff₀ hfac]
        nlinarith
    _ = η := by ring

theorem farWeightSum_le_R (l : ℕ) (w' z' R : ℝ) (h1 : |w'| ≤ R) (h2 : |z'| ≤ R) :
    farWeightSum l w' z' ≤ ∑ j ∈ range (l + 1), ‖farCoeff l j‖ * (2 * R ^ j) := by
  unfold farWeightSum
  refine Finset.sum_le_sum fun j _ => ?_
  have p1 : |w'| ^ j ≤ R ^ j := pow_le_pow_left₀ (abs_nonneg _) h1 j
  have p2 : |z'| ^ j ≤ R ^ j := pow_le_pow_left₀ (abs_nonneg _) h2 j
  rw [mul_comm (2 : ℝ)]
  nlinarith [norm_nonneg (farCoeff l j)]

/-- Number of near pieces: independent of the accuracy. -/
noncomputable def nearNT (t w z : ℝ) : ℕ := ⌈Real.pi * |t| * (z - w)⌉₊ + 1

/-- Taylor degree: logarithmic in `1/η`. -/
noncomputable def nearTT (s l : ℕ) (R w z η : ℝ) : ℕ :=
  Nat.clog 2 ⌈4 * ((s + 1 : ℕ) : ℝ) * R ^ l * (z - w) / η⌉₊ + 1

/-- Worst-case far weight over all Taylor orders. -/
noncomputable def nearC0 (l T : ℕ) (R : ℝ) : ℝ :=
  1 + ∑ i' ∈ range T, ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j)

/-- The target accuracy of every pole evaluation. -/
noncomputable def nearEta3 (s l : ℕ) (R t w z η : ℝ) : ℝ :=
  (η / (2 * (nearNT t w z : ℝ) * Real.exp (2 * Real.pi * |t| * (1 + R)))) /
    nearC0 l (nearTT s l R w z η) R

theorem nearTT_factorial (s l : ℕ) (R w z η : ℝ) (hη : 0 < η) :
    4 * ((s + 1 : ℕ) : ℝ) * R ^ l * (z - w) ≤ η * ((nearTT s l R w z η).factorial : ℝ) := by
  set X : ℝ := 4 * ((s + 1 : ℕ) : ℝ) * R ^ l * (z - w) with hX
  have h1 : X / η ≤ ((⌈X / η⌉₊ : ℕ) : ℝ) := Nat.le_ceil _
  have h2 : ⌈X / η⌉₊ ≤ 2 ^ Nat.clog 2 ⌈X / η⌉₊ := Nat.le_pow_clog (by norm_num) _
  have h3 : 2 ^ Nat.clog 2 ⌈X / η⌉₊ ≤ (nearTT s l R w z η).factorial := by
    have := two_pow_pred_le_factorial (nearTT s l R w z η)
    have e : nearTT s l R w z η - 1 = Nat.clog 2 ⌈X / η⌉₊ := by rw [nearTT]; simp [hX]
    rw [e] at this
    exact this
  have h4 : (⌈X / η⌉₊ : ℝ) ≤ ((nearTT s l R w z η).factorial : ℝ) := by
    exact_mod_cast h2.trans h3
  rw [div_le_iff₀ hη] at h1
  nlinarith [h1, h4, hη]

theorem nearC0_pos (l T : ℕ) (R : ℝ) (hR : 0 ≤ R) : 1 ≤ nearC0 l T R := by
  unfold nearC0
  have : 0 ≤ ∑ i' ∈ range T, ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j) :=
    Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => by positivity
  linarith

/-- **Lemma 5.3 near evaluation, Taylor degree `T`.**  `N = ⌈π|t|(z-w)⌉ + 1`,
`T = clog₂⌈4(s+1)R^l(z-w)/η⌉ + 1`, and `(K, D, e)` the explicit sums of `explicitParams_exists`
at the top pole order `l + T` and target `nearEta3`. -/
theorem lemma53_near_explicit_T (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) :
    ∃ K D e : ℕ,
      K = s + 1 + ∑ j ∈ range (l + nearTT s l R w z η),
        (⌈3 * roundConst s (l + nearTT s l R w z η - 1 - j + 1) 1 /
          nearEta3 s l R t w z η⌉₊ + 1) ∧
      D = ∑ j ∈ range (l + nearTT s l R w z η), (s + 1) * Nat.clog 2
        ⌈1 / tailTarget s (l + nearTT s l R w z η - 1 - j + 1) 1 (nearEta3 s l R t w z η)⌉₊ ∧
      e = ∑ j ∈ range (l + nearTT s l R w z η), Nat.clog 2
        ⌈3 * polePolyL1 K D (l + nearTT s l R w z η - 1 - j + 1) (((-1 : ℝ)) : ℂ)
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) / nearEta3 s l R t w z η⌉₊ ∧
      0 < K ∧ s ≤ K ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        ∑ i ∈ range (nearNT t w z), nearEval K s D e l (nearTT s l R w z η) a b t
          (w + ((i : ℝ) + 1 / 2) * ((z - w) / nearNT t w z))
          (w + (i : ℝ) * ((z - w) / nearNT t w z)) (w + ((i : ℝ) + 1) * ((z - w) / nearNT t w z))
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
          ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / nearNT t w z))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
          ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / nearNT t w z))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖
        ≤ η := by
  obtain ⟨hρ0, hρ1, hneg, -, -⟩ := neg_one_pole_data s hs1
  have hm := pole_ratio_halving s hs1
  have hR0 : 0 ≤ R := (abs_nonneg w).trans (hR w ⟨le_rfl, hwz⟩)
  set N : ℕ := nearNT t w z with hN
  set T : ℕ := nearTT s l R w z η with hT
  have hNpos : (0 : ℝ) < N := by rw [hN, nearNT]; positivity
  have hN0 : 0 < N := by exact_mod_cast hNpos
  have hT1 : 1 ≤ T := by rw [hT, nearTT]; omega
  set u : ℝ := 2 * Real.pi * |t| * (1 + R) with hu
  have hexp : 0 < Real.exp u := Real.exp_pos u
  set η₂ : ℝ := η / (2 * (N : ℝ) * Real.exp u) with hη₂
  have hη₂0 : 0 < η₂ := by positivity
  set c0 : ℝ := nearC0 l T R with hc0
  have hc01 : 1 ≤ c0 := nearC0_pos l T R hR0
  have hη₃ : nearEta3 s l R t w z η = η₂ / c0 := rfl
  have hη₃0 : 0 < η₂ / c0 := by positivity
  obtain ⟨K, D, e, hsK, hKpos, hKf, hDf, hef, hP⟩ := explicitParams_exists s (l + T - 1)
    (((s : ℝ) - 1) / ((s : ℝ) + 1)) 1 (((-1 : ℝ)) : ℂ) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
    (η₂ / c0) (s + 1)
  have hlT : l + T - 1 + 1 = l + T := by omega
  refine ⟨K, D, e, ?_, ?_, ?_, hKpos, hsK, ?_⟩
  · rw [hKf, hlT, hη₃]
  · rw [hDf, hlT, hη₃]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [mul_assoc (tailTarget _ _ _ _), pole_gap_one s hs1, mul_one]
  · rw [hef, hlT, hη₃]
  have hdw : (N : ℝ) * ((z - w) / N) = z - w := by field_simp
  have hmem : ∀ i ∈ range N, ∀ c : ℝ, 0 ≤ c → c ≤ 1 →
      |w + (i + c) * ((z - w) / N)| ≤ R := by
    intro i hi c hc0' hc1
    have hi' := mem_range.1 hi
    have hd : 0 ≤ (z - w) / N := div_nonneg (sub_nonneg.2 hwz) hNpos.le
    have : (i : ℝ) + 1 ≤ N := by exact_mod_cast hi'
    refine hR _ ⟨by nlinarith [Nat.cast_nonneg (α := ℝ) i], ?_⟩
    nlinarith
  refine near_partition_pieces_T s l T hs1 a b t w z R hwz hR η hη (s + 1) K D e hm hsK hKpos
    hT1 N hN0 ?_ (nearTT_factorial s l R w z η hη) η₂ hη₂0 ?_ ?_
  · rw [hN, nearNT]
    have := Nat.le_ceil (Real.pi * |t| * (z - w))
    push_cast; linarith
  · rw [hη₂]; field_simp; linarith
  · intro i hi i' hi' j hj
    have hi'' := mem_range.1 hi'
    have hj' := mem_range.1 hj
    have hfw : farWeightSum (l + i') (w + (i : ℝ) * ((z - w) / N))
        (w + ((i : ℝ) + 1) * ((z - w) / N)) ≤ c0 - 1 := by
      refine (farWeightSum_le_R _ _ _ R ?_ ?_).trans ?_
      · simpa using hmem i hi 0 le_rfl zero_le_one
      · simpa [add_comm] using hmem i hi 1 zero_le_one le_rfl
      · rw [hc0, nearC0]
        have := Finset.single_le_sum
          (f := fun i' => ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j))
          (fun _ _ => Finset.sum_nonneg fun _ _ => by positivity) hi'
        simpa using this
    have hF0 : 0 ≤ farWeightSum (l + i') (w + (i : ℝ) * ((z - w) / N))
        (w + ((i : ℝ) + 1) * ((z - w) / N)) := Finset.sum_nonneg fun _ _ => by positivity
    have hpos : 0 < η₂ / (1 + farWeightSum (l + i') (w + (i : ℝ) * ((z - w) / N))
        (w + ((i : ℝ) + 1) * ((z - w) / N))) := by positivity
    have hP' := hP (l + T - 1 - (l + i') + j) (by
      rw [Finset.mem_range]; omega)
    have hidx : l + T - 1 - (l + T - 1 - (l + i') + j) + 1 = l + i' - j + 1 := by omega
    rw [hidx] at hP'
    refine ExplicitParams.mono hρ1 zero_le_one (by exact_mod_cast hneg) hη₃0 ?_ hP'
    apply div_le_div_of_nonneg_left hη₂0.le (by positivity)
    linarith

/-- The degree-`T` near-evaluator value (cf. `nearTotal`, which is `T = 1`). -/
noncomputable def nearTotalT (N T K s D e l : ℕ) (a b t w z : ℝ) : ℂ :=
  ∑ i ∈ Finset.range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
    (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
    ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
    ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
    ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋

theorem nearEta3_pos (s l : ℕ) (R t w z η : ℝ) (hR : 0 ≤ R) (hη : 0 < η) :
    0 < nearEta3 s l R t w z η := by
  unfold nearEta3
  have h1 := nearC0_pos l (nearTT s l R w z η) R hR
  have : (0 : ℝ) < (nearNT t w z : ℝ) := by unfold nearNT; positivity
  positivity

/-- **Lemma 5.3 near evaluation, degree `T`: accuracy, sizes and operation count.** -/
theorem lemma53_near_explicit_T_cost (s l : ℕ) (hs1 : 1 ≤ s) (a b t w z R : ℝ) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧
      (∀ η' : ℝ, η' = nearEta3 s l R t w z η →
        K ≤ s + 1 + (l + nearTT s l R w z η - 1 + 1) *
          (⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D ≤ (l + nearTT s l R w z η - 1 + 1) * ((s + 1) * Nat.clog 2
          ⌈1 + 3 * (1 + (s : ℝ) * ((l + nearTT s l R w z η - 1 : ℕ) + 1) *
            2 ^ (l + nearTT s l R w z η - 1)) / η'⌉₊) ∧
        e ≤ (l + nearTT s l R w z η - 1 + 1) * ((l + nearTT s l R w z η - 1 + 1) *
          Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ + Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps (nearNT t w z) (nearTT s l R w z η) (l + nearTT s l R w z η) D c ≤
          nearCostEnvelope (nearNT t w z + nearTT s l R w z η + (l + nearTT s l R w z η) +
            (l + nearTT s l R w z η - 1 + 1) * ((s + 1) * Nat.clog 2
              ⌈1 + 3 * (1 + (s : ℝ) * ((l + nearTT s l R w z η - 1 : ℕ) + 1) *
                2 ^ (l + nearTT s l R w z η - 1)) / η'⌉₊) + c)) ∧
      ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        nearTotalT (nearNT t w z) (nearTT s l R w z η) K s D e l a b t w z‖ ≤ η := by
  have hR0 : 0 ≤ R := (abs_nonneg w).trans (hR w ⟨le_rfl, hwz⟩)
  obtain ⟨K, D, e, hKf, hDf, hef, hKpos, hsK, hacc⟩ := lemma53_near_explicit_T s l hs1 a b t w z R
    hwz hR η hη
  refine ⟨K, D, e, hKpos, hsK, ?_, hacc⟩
  intro η' hη'
  have hpos : 0 < η' := by rw [hη']; exact nearEta3_pos s l R t w z η hR0 hη
  set T := nearTT s l R w z η with hT
  have hT1 : 1 ≤ T := by rw [hT, nearTT]; omega
  have hlT' : l + T - 1 + 1 = l + T := by omega
  have hKle : K ≤ s + 1 + (l + T - 1 + 1) *
      (⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η'⌉₊ + 1) := by
    have h := explicit_K_le s (l + T - 1) η' hpos
    rw [hlT'] at h ⊢
    rw [hKf, ← hη']
    exact h
  have hDle : D ≤ (l + T - 1 + 1) * ((s + 1) * Nat.clog 2
      ⌈1 + 3 * (1 + (s : ℝ) * ((l + T - 1 : ℕ) + 1) * 2 ^ (l + T - 1)) / η'⌉₊) := by
    have h := explicit_D_le s (l + T - 1) η' hpos
    rw [hlT'] at h ⊢
    rw [hDf, ← hη']
    refine le_trans (le_of_eq ?_) h
    refine Finset.sum_congr rfl fun j _ => ?_
    rfl
  have hele : e ≤ (l + T - 1 + 1) * ((l + T - 1 + 1) *
      Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ + Nat.clog 2 ⌈3 / η'⌉₊) := by
    have h := explicit_e_le s (l + T - 1) K D hs1 hKpos η' hpos
    rw [hlT'] at h ⊢
    rw [hef, ← hη']
    exact h
  refine ⟨hKle, hDle, hele, ?_⟩
  refine nearPartitionTOps_le_envelope _ _ _ _ _ _ ?_ ?_ ?_ ?_ ?_
  · omega
  · omega
  · omega
  · rw [hlT'] at hDle ⊢
    omega
  · omega

end ThreeTen
end DirichletDivisor
