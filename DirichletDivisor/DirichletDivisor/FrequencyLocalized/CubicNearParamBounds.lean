module

public import DirichletDivisor.FrequencyLocalized.CubicLemma53Explicit

@[expose] public section

set_option linter.style.whitespace false

/-!
# Size bounds for the near-range parameters `(K, D, e)`

`near_explicit_exists` produces `(K, D, e)` as maxima of the explicit requirements.  Here the
maxima are bounded by closed forms in a single quantity `Λ ≥ 1/nearEta`:

* `K ≤ s + nearKb s Λ`, `nearKb = ⌈3 C Λ⌉ + 1`, `C = 4π s (s + s²)`;
* `D ≤ nearDb = s · clog₂ ⌈3 (1 + s r_max 2^{r_max}) Λ⌉`, `r_max = l + T + 1`;
* `e ≤ nearEb = clog₂ ⌈3 ((D_b + 1)(2s + K_b)^{D_b})^{r_max} Λ⌉`.

With `Λ = 2N e^{26(l+1)} W_max / η` (`nearEta_inv_le`) these are `O(l + T + log(sN W_max/η))`
bits for `K` and `e = O(r_max D_b log K_b)`, i.e. polylogarithmic in the Hiary ranges.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem nearEta_pos (l : ℕ) (t w z R η : ℝ) (hη : 0 < η) (N k i : ℕ) (hN : 0 < N) :
    0 < nearEta l t w z R η N k i := by
  unfold nearEta
  have hW : 0 ≤ farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
      (w + ((k : ℝ) + 1) * ((z - w) / N)) := by
    unfold farWeightSum
    exact Finset.sum_nonneg (fun _ _ => mul_nonneg (norm_nonneg _)
      (add_nonneg (pow_nonneg (abs_nonneg _) _) (pow_nonneg (abs_nonneg _) _)))
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  exact div_pos (div_pos (div_pos hη (mul_pos two_pos hN'))
    (Real.exp_pos _)) (by linarith)

/-- `1/nearEta` in the near range. -/
theorem nearEta_inv_le (l : ℕ) (t w z R η : ℝ) (hη : 0 < η) (N k i : ℕ) (hN : 0 < N)
    (ht : |t| ≤ 2 * l + 2) (hR0 : 0 ≤ R) (hR1 : R ≤ 1) (Wmax : ℝ)
    (hW : 1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
      (w + ((k : ℝ) + 1) * ((z - w) / N)) ≤ Wmax) :
    1 / nearEta l t w z R η N k i ≤
      2 * N * Real.exp (26 * ((l : ℝ) + 1)) * Wmax / η := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hF0 : 0 ≤ 1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
      (w + ((k : ℝ) + 1) * ((z - w) / N)) := by
    have : 0 ≤ farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
        (w + ((k : ℝ) + 1) * ((z - w) / N)) := by
      unfold farWeightSum
      exact Finset.sum_nonneg (fun _ _ => mul_nonneg (norm_nonneg _)
        (add_nonneg (pow_nonneg (abs_nonneg _) _) (pow_nonneg (abs_nonneg _) _)))
    linarith
  have hF1 : 0 < 1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
      (w + ((k : ℝ) + 1) * ((z - w) / N)) := by
    have : 0 ≤ farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
        (w + ((k : ℝ) + 1) * ((z - w) / N)) := by
      unfold farWeightSum
      exact Finset.sum_nonneg (fun _ _ => mul_nonneg (norm_nonneg _)
        (add_nonneg (pow_nonneg (abs_nonneg _) _) (pow_nonneg (abs_nonneg _) _)))
    linarith
  have hE := near_range_exp l t R ht hR1 hR0
  have hEpos := Real.exp_pos (2 * Real.pi * |t| * (R + 1))
  have heq : 1 / nearEta l t w z R η N k i =
      2 * N * Real.exp (2 * Real.pi * |t| * (R + 1)) *
        (1 + farWeightSum (l + i) (w + (k : ℝ) * ((z - w) / N))
          (w + ((k : ℝ) + 1) * ((z - w) / N))) / η := by
    unfold nearEta
    field_simp
  rw [heq, div_eq_mul_inv, div_eq_mul_inv]
  refine mul_le_mul_of_nonneg_right ?_ (inv_nonneg.2 hη.le)
  exact mul_le_mul (mul_le_mul_of_nonneg_left hE (by positivity)) hW hF0 (by positivity)

theorem norm_neg_one_sub_k0 (s : ℕ) :
    ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ = ((s : ℝ) + 1) / 2 := by
  have h : (((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) =
      ((-(((s : ℝ) + 1) / 2) : ℝ) : ℂ) := by
    push_cast; ring
  rw [h, Complex.norm_real, Real.norm_eq_abs, abs_neg, abs_of_nonneg (by positivity)]

theorem norm_k0_le (s : ℕ) (hs1 : 1 ≤ s) : ‖((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ ≤ (s : ℝ) := by
  have h1 : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
  linarith

theorem polePolyL1_near_le (s K D r : ℕ) (hs1 : 1 ≤ s) :
    polePolyL1 K D r (((-1 : ℝ)) : ℂ) ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ≤
      (((D : ℝ) + 1) * ((K : ℝ) + s) ^ D) ^ r := by
  have h1 : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hk0 := norm_k0_le s hs1
  unfold polePolyL1
  rw [norm_neg_one_sub_k0]
  obtain ⟨κ, hκ0, hκs, hκ⟩ : ∃ κ : ℝ, 0 ≤ κ ∧ κ ≤ s ∧
      κ = ‖((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ :=
    ⟨_, norm_nonneg _, hk0, rfl⟩
  rw [← hκ]
  have hden : (1 : ℝ) ≤ ((s : ℝ) + 1) / 2 := by linarith
  have hKs : (1 : ℝ) ≤ (K : ℝ) + s := by
    have := (Nat.cast_nonneg K : (0 : ℝ) ≤ K); linarith
  refine pow_le_pow_left₀ (Finset.sum_nonneg fun j _ => by positivity) ?_ r
  refine (Finset.sum_le_sum (g := fun _ => ((K : ℝ) + s) ^ D) ?_).trans ?_
  · intro j hj
    have hjD : j ≤ D := Nat.lt_succ_iff.1 (Finset.mem_range.1 hj)
    have hnum : ((K : ℝ) + κ) ^ j ≤ ((K : ℝ) + s) ^ j :=
      pow_le_pow_left₀ (add_nonneg (Nat.cast_nonneg K) hκ0) (by linarith) j
    have hpowj : ((K : ℝ) + s) ^ j ≤ ((K : ℝ) + s) ^ D := pow_le_pow_right₀ hKs hjD
    have hdenpow : (1 : ℝ) ≤ (((s : ℝ) + 1) / 2) ^ (j + 1) := one_le_pow₀ hden
    calc ((K : ℝ) + κ) ^ j / (((s : ℝ) + 1) / 2) ^ (j + 1)
        ≤ ((K : ℝ) + κ) ^ j :=
          div_le_self (pow_nonneg (add_nonneg (Nat.cast_nonneg K) hκ0) _) hdenpow
      _ ≤ ((K : ℝ) + s) ^ D := hnum.trans hpowj
  · exact le_of_eq (by simp)

/-- Common parameters with explicit upper bounds. -/
theorem explicitParams_common_bound {ι : Type*} (G : Finset ι) (s : ℕ) (r : ι → ℕ)
    (ρ W : ι → ℝ) (τ k₀ : ι → ℂ) (η : ι → ℝ) (m : ι → ℕ) (K0 kb db eb : ℕ)
    (hk : ∀ i ∈ G, ⌈3 * roundConst s (r i) (W i) / η i⌉₊ + 1 ≤ kb)
    (hd : ∀ i ∈ G, m i * Nat.clog 2
      ⌈1 / (tailTarget s (r i) (W i) (η i) * (1 - ρ i) * ‖τ i - k₀ i‖)⌉₊ ≤ db)
    (he : ∀ i ∈ G, ∀ K ≤ K0 + kb, ∀ D ≤ db,
      Nat.clog 2 ⌈3 * polePolyL1 K D (r i) (τ i) (k₀ i) / η i⌉₊ ≤ eb) :
    ∃ K D e : ℕ, K0 ≤ K ∧ K ≤ K0 + kb ∧ D ≤ db ∧ e ≤ eb ∧
      ∀ i ∈ G, ExplicitParams s (r i) (ρ i) (W i) (τ i) (k₀ i) (η i) K D e (m i) := by
  classical
  let kr : ι → ℕ := fun i => ⌈3 * roundConst s (r i) (W i) / η i⌉₊ + 1
  let dr : ι → ℕ := fun i =>
    m i * Nat.clog 2 ⌈1 / (tailTarget s (r i) (W i) (η i) * (1 - ρ i) * ‖τ i - k₀ i‖)⌉₊
  have hK : K0 + G.sup kr ≤ K0 + kb := Nat.add_le_add_left (Finset.sup_le hk) _
  have hD : G.sup dr ≤ db := Finset.sup_le hd
  let er : ι → ℕ := fun i =>
    Nat.clog 2 ⌈3 * polePolyL1 (K0 + G.sup kr) (G.sup dr) (r i) (τ i) (k₀ i) / η i⌉₊
  refine ⟨K0 + G.sup kr, G.sup dr, G.sup er, Nat.le_add_right _ _, hK, hD,
    Finset.sup_le fun i hi => he i hi _ hK _ hD, fun i hi => ?_⟩
  unfold ExplicitParams
  exact ⟨Finset.le_sup (f := dr) hi,
    (Finset.le_sup (f := kr) hi).trans (Nat.le_add_left _ _), Finset.le_sup (f := er) hi⟩

/-- The size bounds. -/
noncomputable def nearQ (s rmax : ℕ) (Λ : ℝ) : ℕ :=
  ⌈3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ⌉₊

noncomputable def nearDb (s rmax : ℕ) (Λ : ℝ) : ℕ := s * Nat.clog 2 (nearQ s rmax Λ)

noncomputable def nearKb (s : ℕ) (Λ : ℝ) : ℕ := ⌈3 * roundConst s 0 1 * Λ⌉₊ + 1

noncomputable def nearEb (s rmax : ℕ) (Λ : ℝ) : ℕ :=
  Nat.clog 2 ⌈3 * ((((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
    ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ)) ^ rmax * Λ⌉₊

theorem roundConst_one (s r : ℕ) : roundConst s r 1 = roundConst s 0 1 := by
  simp [roundConst]

/-- **Near-range parameters with explicit size bounds.** -/
theorem near_explicit_exists_bounded (s l T : ℕ) (hs1 : 1 ≤ s) (hT23 : 23 ≤ T)
    (a b t w z R : ℝ) (hwz : w ≤ z) (hz : z - w ≤ 2) (ht : |t| ≤ 2 * l + 2)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (hR0 : 0 ≤ R) (hR1 : R ≤ 1)
    (η : ℝ) (hη : 0 < η) (hTη : 8 * ((s : ℝ) + 1) ≤ η * 2 ^ T)
    (N : ℕ) (hNdef : N = 4 * l + 4) (Λ : ℝ) (hΛ1 : 1 ≤ Λ)
    (hΛ : ∀ k < N, ∀ i < T, 1 / nearEta l t w z R η N k i ≤ Λ) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧ K ≤ s + nearKb s Λ ∧ D ≤ nearDb s (l + T + 1) Λ ∧
      e ≤ nearEb s (l + T + 1) Λ ∧
    ‖(∫ x in w..z, quadSumF (s + 1) a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
      ∑ i ∈ range N, nearEval K s D e l T a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
        (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
        ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
        ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
        ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋‖ ≤ η := by
  classical
  have hN0 : 0 < N := by omega
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  set rmax : ℕ := l + T + 1 with hrmax
  have hAbig : (1 : ℝ) ≤ 1 + (s : ℝ) * rmax * 2 ^ rmax := by
    have : (0 : ℝ) ≤ (s : ℝ) * rmax * 2 ^ rmax := by positivity
    linarith
  have hQpos : (0 : ℝ) < 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ := by positivity
  have hQ1 : (1 : ℝ) ≤ 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ := by nlinarith
  obtain ⟨K, D, e, hK0, hKb, hDb, heb, hall⟩ := explicitParams_common_bound
    (range N ×ˢ range T ×ˢ range (l + T + 1)) s
    (fun p : ℕ × ℕ × ℕ => (l + p.2.1) - p.2.2 + 1)
    (fun _ => ((s : ℝ) - 1) / ((s : ℝ) + 1)) (fun _ => (1 : ℝ))
    (fun _ => (((-1 : ℝ)) : ℂ)) (fun _ => ((((s : ℝ) - 1) / 2 : ℝ) : ℂ))
    (fun p => nearEta l t w z R η N p.1 p.2.1) (fun _ => s) s
    (nearKb s Λ) (nearDb s rmax Λ) (nearEb s rmax Λ)
    (by -- rounding requirement
      intro p hp
      simp only [Finset.mem_product, Finset.mem_range] at hp
      have hpos := nearEta_pos l t w z R η hη N p.1 p.2.1 hN0
      have hinv := hΛ p.1 hp.1 p.2.1 hp.2.1
      unfold nearKb
      rw [roundConst_one]
      have hC : 0 ≤ roundConst s 0 1 := by unfold roundConst; positivity
      have : 3 * roundConst s 0 1 / nearEta l t w z R η N p.1 p.2.1 ≤
          3 * roundConst s 0 1 * Λ := by
        rw [div_eq_mul_one_div]
        exact mul_le_mul_of_nonneg_left hinv (by positivity)
      exact Nat.add_le_add_right (Nat.ceil_mono this) 1)
    (by -- truncation requirement
      intro p hp
      simp only [Finset.mem_product, Finset.mem_range] at hp
      have hpos := nearEta_pos l t w z R η hη N p.1 p.2.1 hN0
      have hinv := hΛ p.1 hp.1 p.2.1 hp.2.1
      have hrle : (l + p.2.1) - p.2.2 + 1 ≤ rmax := by omega
      have hrleR : (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) ≤ (rmax : ℝ) := by exact_mod_cast hrle
      have hr1 : (l + p.2.1) - p.2.2 + 1 - 1 ≤ rmax := by omega
      have hA : 1 + (s : ℝ) * (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) *
          (1 + 1) ^ ((l + p.2.1) - p.2.2 + 1 - 1) ≤ 1 + (s : ℝ) * rmax * 2 ^ rmax := by
        have h2 : ((1 : ℝ) + 1) ^ ((l + p.2.1) - p.2.2 + 1 - 1) ≤ 2 ^ rmax := by
          norm_num
          exact pow_le_pow_right₀ (by norm_num) hr1
        have h3 : (s : ℝ) * (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) ≤ (s : ℝ) * rmax :=
          mul_le_mul_of_nonneg_left hrleR (by positivity)
        have h4 : (0 : ℝ) ≤ (1 + 1 : ℝ) ^ ((l + p.2.1) - p.2.2 + 1 - 1) := by positivity
        have h5 : (0 : ℝ) ≤ (s : ℝ) * rmax := by positivity
        nlinarith [mul_le_mul h3 h2 h4 h5]
      have hδpos := tailTarget_pos s ((l + p.2.1) - p.2.2 + 1) 1 _ zero_le_one hpos
      have hnorm : (1 - ((s : ℝ) - 1) / ((s : ℝ) + 1)) *
          ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖ = 1 := by
        rw [norm_neg_one_sub_k0]
        have : (s : ℝ) + 1 ≠ 0 := by positivity
        field_simp
        ring
      have hδ : 1 / (3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ) ≤
          tailTarget s ((l + p.2.1) - p.2.2 + 1) 1 (nearEta l t w z R η N p.1 p.2.1) := by
        unfold tailTarget
        refine le_min ((div_le_one hQpos).2 hQ1) ?_
        have hXpos : 0 < nearEta l t w z R η N p.1 p.2.1 /
            (3 * (1 + (s : ℝ) * (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) *
              (1 + 1) ^ ((l + p.2.1) - p.2.2 + 1 - 1))) := by
          have : (0 : ℝ) < 3 * (1 + (s : ℝ) * (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) *
              (1 + 1) ^ ((l + p.2.1) - p.2.2 + 1 - 1)) := by positivity
          exact div_pos hpos this
        refine (one_div_le hQpos hXpos).2 ?_
        rw [one_div_div, div_eq_mul_one_div]
        have h3 : 0 ≤ 3 * (1 + (s : ℝ) * (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) *
            (1 + 1) ^ ((l + p.2.1) - p.2.2 + 1 - 1)) := by positivity
        calc 3 * (1 + (s : ℝ) * (((l + p.2.1) - p.2.2 + 1 : ℕ) : ℝ) *
              (1 + 1) ^ ((l + p.2.1) - p.2.2 + 1 - 1)) *
              (1 / nearEta l t w z R η N p.1 p.2.1)
            ≤ 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ :=
          mul_le_mul (by linarith) hinv (by positivity) (by positivity)
      have hδ1 : 1 / tailTarget s ((l + p.2.1) - p.2.2 + 1) 1
          (nearEta l t w z R η N p.1 p.2.1) ≤
          3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ :=
        (one_div_le hδpos hQpos).2 hδ
      have hceil : ⌈1 / (tailTarget s ((l + p.2.1) - p.2.2 + 1) 1
          (nearEta l t w z R η N p.1 p.2.1) *
          (1 - ((s : ℝ) - 1) / ((s : ℝ) + 1)) *
          ‖(((-1 : ℝ)) : ℂ) - ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)‖)⌉₊ ≤ nearQ s rmax Λ := by
        rw [mul_assoc, hnorm, mul_one]
        exact Nat.ceil_mono hδ1
      exact Nat.mul_le_mul_left _ (Nat.clog_mono_right 2 hceil))
    (by -- precision requirement
      intro p hp K hK D hD
      simp only [Finset.mem_product, Finset.mem_range] at hp
      have hpos := nearEta_pos l t w z R η hη N p.1 p.2.1 hN0
      have hinv := hΛ p.1 hp.1 p.2.1 hp.2.1
      have hrle : (l + p.2.1) - p.2.2 + 1 ≤ rmax := by omega
      have hKR : (K : ℝ) + s ≤ (s : ℝ) + (nearKb s Λ : ℕ) + s := by
        have : (K : ℝ) ≤ (s : ℝ) + (nearKb s Λ : ℕ) := by exact_mod_cast hK
        linarith
      have hKs : (1 : ℝ) ≤ (K : ℝ) + s := by
        have := (Nat.cast_nonneg K : (0 : ℝ) ≤ K); linarith
      have hDR : (D : ℝ) + 1 ≤ ((nearDb s rmax Λ : ℕ) : ℝ) + 1 := by
        have : (D : ℝ) ≤ (nearDb s rmax Λ : ℕ) := by exact_mod_cast hD
        linarith
      have hBpow : ((K : ℝ) + s) ^ D ≤ ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ) :=
        (pow_le_pow_left₀ (by positivity) hKR D).trans
          (pow_le_pow_right₀ (by linarith) hD)
      have hB1 : (1 : ℝ) ≤ ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D := by
        have h1 : (1 : ℝ) ≤ (D : ℝ) + 1 := by
          have := (Nat.cast_nonneg D : (0 : ℝ) ≤ D); linarith
        have h2 : (1 : ℝ) ≤ ((K : ℝ) + s) ^ D := one_le_pow₀ hKs
        nlinarith
      have hBB : ((D : ℝ) + 1) * ((K : ℝ) + s) ^ D ≤
          (((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
            ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ) :=
        mul_le_mul hDR hBpow (by positivity) (by positivity)
      have hLle := polePolyL1_near_le s K D ((l + p.2.1) - p.2.2 + 1) hs1
      have hLle2 : polePolyL1 K D ((l + p.2.1) - p.2.2 + 1) (((-1 : ℝ)) : ℂ)
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) ≤
          ((((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
            ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ)) ^ rmax :=
        hLle.trans ((pow_le_pow_left₀ (by positivity) hBB _).trans
          (pow_le_pow_right₀ (hB1.trans hBB) hrle))
      have hdiv : 3 * polePolyL1 K D ((l + p.2.1) - p.2.2 + 1) (((-1 : ℝ)) : ℂ)
          ((((s : ℝ) - 1) / 2 : ℝ) : ℂ) / nearEta l t w z R η N p.1 p.2.1 ≤
          3 * ((((nearDb s rmax Λ : ℕ) : ℝ) + 1) *
            ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ (nearDb s rmax Λ)) ^ rmax * Λ := by
        rw [div_eq_mul_one_div]
        exact mul_le_mul (by linarith) hinv (by positivity) (by positivity)
      exact Nat.clog_mono_right 2 (Nat.ceil_mono hdiv))
  refine ⟨K, D, e, by omega, hK0, hKb, hDb, heb, ?_⟩
  refine near_explicit_range s l T hs1 hT23 a b t w z R hwz hz ht hR hR0 hR1 η hη hTη
    N K D e hNdef (by omega) hK0 ?_
  intro k hk i hi j hj
  have hmem : (k, i, j) ∈ range N ×ˢ range T ×ˢ range (l + T + 1) := by
    simp only [Finset.mem_product, Finset.mem_range] at hk hi hj ⊢
    omega
  exact hall (k, i, j) hmem

end ThreeTen
end DirichletDivisor
