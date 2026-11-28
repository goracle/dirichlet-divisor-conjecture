import DirichletDivisor.Instance

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): cost-instrumented programs for the diagonal and small-shell stages

Each stage is a structurally recursive loop returning `(value, ticks)`.  The oracle
`f : ℕ → ℝ` (the dual-term evaluation) costs `c` ticks per call, plus one tick of loop
overhead.  These definitions are the specification the Julia code mirrors line by line.
For each stage we prove
* **value**: it equals the sum appearing in `divisor_factorization`;
* **cost**: its ticks are bounded by the corresponding `*CostM` formula.
-/

theorem filter_sq_eq_Icc_sqrt (M : ℕ) :
    (Icc 1 M).filter (fun a => a * a ≤ M) = Icc 1 (Nat.sqrt M) := by
  ext a
  simp only [Finset.mem_filter, Finset.mem_Icc]
  constructor
  · rintro ⟨⟨h1, _⟩, h3⟩
    exact ⟨h1, Nat.le_sqrt.mpr h3⟩
  · rintro ⟨h1, h2⟩
    exact ⟨⟨h1, le_trans h2 (Nat.sqrt_le_self M)⟩, Nat.le_sqrt.mp h2⟩

/-! ## Diagonal stage: `∑_{a² ≤ M} f(a²)` -/

def diagLoop (f : ℕ → ℝ) (c : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | k + 1 => ((diagLoop f c k).1 + f ((k + 1) * (k + 1)), (diagLoop f c k).2 + (c + 1))

theorem diagLoop_val (f : ℕ → ℝ) (c K : ℕ) :
    (diagLoop f c K).1 = ∑ a ∈ Icc 1 K, f (a * a) := by
  induction K with
  | zero => simp [diagLoop]
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ← ih]
    simp [diagLoop]

theorem diagLoop_cost (f : ℕ → ℝ) (c K : ℕ) : (diagLoop f c K).2 = K * (c + 1) := by
  induction K with
  | zero => simp [diagLoop]
  | succ k ih =>
    show (diagLoop f c k).2 + (c + 1) = (k + 1) * (c + 1)
    rw [ih]
    ring

/-- Diagonal stage for cutoff `M`. -/
def diagStage (f : ℕ → ℝ) (c M : ℕ) : ℝ × ℕ := diagLoop f c (Nat.sqrt M)

theorem diagStage_val (f : ℕ → ℝ) (c M : ℕ) :
    (diagStage f c M).1 = ∑ a ∈ (Icc 1 M).filter (fun a => a * a ≤ M), f (a * a) := by
  unfold diagStage
  rw [filter_sq_eq_Icc_sqrt, diagLoop_val]

theorem diagStage_cost_le (f : ℕ → ℝ) (c M : ℕ) :
    ((diagStage f c M).2 : ℝ) ≤ Real.sqrt M * ((c : ℝ) + 1) := by
  unfold diagStage
  rw [diagLoop_cost]
  push_cast
  exact mul_le_mul_of_nonneg_right Real.nat_sqrt_le_real_sqrt (by positivity)

theorem diagStage_le_diagCostM (w : ℕ) (A N : ℝ) (hA : 0 ≤ A) (hN : 2 ≤ N)
    (f : ℕ → ℝ) (c : ℕ) (hc : (c : ℝ) + 1 ≤ Real.log N ^ w) :
    ((diagStage f c ⌊Mpar A N⌋₊).2 : ℝ) ≤ diagCostM w A N := by
  have hN0 : 0 < N := by linarith
  have hM0 : 0 ≤ Mpar A N := by
    rw [Mpar_eq A N hN0]
    exact mul_nonneg (Real.rpow_nonneg hN0.le _) (by linarith [Ppar_ge_one A N hA hN])
  have h := diagStage_cost_le f c ⌊Mpar A N⌋₊
  have hsq : Real.sqrt (⌊Mpar A N⌋₊ : ℝ) ≤ Real.sqrt (Mpar A N) :=
    Real.sqrt_le_sqrt (Nat.floor_le hM0)
  calc ((diagStage f c ⌊Mpar A N⌋₊).2 : ℝ)
      ≤ Real.sqrt (⌊Mpar A N⌋₊ : ℝ) * ((c : ℝ) + 1) := h
    _ ≤ Real.sqrt (Mpar A N) * Real.log N ^ w :=
        mul_le_mul hsq hc (by positivity) (Real.sqrt_nonneg _)
    _ = diagCostM w A N := by
        unfold diagCostM
        ring

/-! ## Small-shell stage: `∑_{a ≤ b, ab ≤ X₀} f(ab)` -/

/-- Inner row: `b = a, a+1, …, a+j-1`. -/
def rowLoop (f : ℕ → ℝ) (c a : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | j + 1 => ((rowLoop f c a j).1 + f (a * (a + j)), (rowLoop f c a j).2 + (c + 1))

theorem rowLoop_val (f : ℕ → ℝ) (c a j : ℕ) :
    (rowLoop f c a j).1 = ∑ i ∈ range j, f (a * (a + i)) := by
  induction j with
  | zero => simp [rowLoop]
  | succ j ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp [rowLoop]

theorem rowLoop_cost (f : ℕ → ℝ) (c a j : ℕ) : (rowLoop f c a j).2 = j * (c + 1) := by
  induction j with
  | zero => simp [rowLoop]
  | succ j ih =>
    show (rowLoop f c a j).2 + (c + 1) = (j + 1) * (c + 1)
    rw [ih]
    ring

/-- Outer loop over rows `a = 1..k`; row `a` has `X₀/a + 1 - a` entries. -/
def smallLoop (f : ℕ → ℝ) (c X0 : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | k + 1 =>
    ((smallLoop f c X0 k).1 + (rowLoop f c (k + 1) (X0 / (k + 1) + 1 - (k + 1))).1,
     (smallLoop f c X0 k).2 + (rowLoop f c (k + 1) (X0 / (k + 1) + 1 - (k + 1))).2 + 1)

theorem smallLoop_val (f : ℕ → ℝ) (c X0 K : ℕ) :
    (smallLoop f c X0 K).1 = ∑ a ∈ Icc 1 K, ∑ b ∈ Ico a (X0 / a + 1), f (a * b) := by
  induction K with
  | zero => simp [smallLoop]
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ← ih, Finset.sum_Ico_eq_sum_range]
    simp only [smallLoop, rowLoop_val]

theorem smallLoop_cost (f : ℕ → ℝ) (c X0 K : ℕ) :
    (smallLoop f c X0 K).2 = ∑ a ∈ Icc 1 K, ((X0 / a + 1 - a) * (c + 1) + 1) := by
  induction K with
  | zero => simp [smallLoop]
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ← ih]
    simp only [smallLoop, rowLoop_cost]
    ring

/-- Small-shell stage for cutoff `X₀`. -/
def smallStage (f : ℕ → ℝ) (c X0 : ℕ) : ℝ × ℕ := smallLoop f c X0 (Nat.sqrt X0)

theorem inner_eq (f : ℕ → ℝ) (X0 a : ℕ) (ha1 : 1 ≤ a) :
    ∑ b ∈ Ico a (X0 / a + 1), f (a * b)
      = ∑ b ∈ Icc 1 X0, (if a ≤ b ∧ a * b ≤ X0 then f (a * b) else 0) := by
  have ha : 0 < a := ha1
  rw [← Finset.sum_filter]
  refine Finset.sum_congr ?_ (fun _ _ => rfl)
  ext b
  simp only [Finset.mem_Ico, Finset.mem_filter, Finset.mem_Icc]
  constructor
  · rintro ⟨h1, h2⟩
    have h3 : b ≤ X0 / a := Nat.lt_succ_iff.mp h2
    have h4 : b * a ≤ X0 := (Nat.le_div_iff_mul_le ha).mp h3
    refine ⟨⟨by omega, ?_⟩, h1, ?_⟩
    · nlinarith
    · rw [mul_comm]
      exact h4
  · rintro ⟨⟨_, _⟩, hab, hab2⟩
    refine ⟨hab, Nat.lt_succ_of_le ((Nat.le_div_iff_mul_le ha).mpr ?_)⟩
    rw [mul_comm]
    exact hab2

theorem smallStage_val (f : ℕ → ℝ) (c X0 : ℕ) :
    (smallStage f c X0).1
      = ∑ p ∈ ((Icc 1 X0) ×ˢ (Icc 1 X0)).filter (fun p => p.1 ≤ p.2 ∧ p.1 * p.2 ≤ X0),
          f (p.1 * p.2) := by
  unfold smallStage
  rw [smallLoop_val, Finset.sum_filter, Finset.sum_product, ← filter_sq_eq_Icc_sqrt,
    Finset.sum_filter]
  refine Finset.sum_congr rfl fun a ha => ?_
  have ha1 : 1 ≤ a := (Finset.mem_Icc.mp ha).1
  by_cases hsq : a * a ≤ X0
  · rw [if_pos hsq]
    exact inner_eq f X0 a ha1
  · rw [if_neg hsq]
    symm
    refine Finset.sum_eq_zero fun b _ => if_neg ?_
    rintro ⟨hab, hab2⟩
    exact hsq (le_trans (Nat.mul_le_mul_left a hab) hab2)

theorem smallStage_cost_le (f : ℕ → ℝ) (c X0 : ℕ) (hX : 1 ≤ X0) :
    ((smallStage f c X0).2 : ℝ) ≤ ((c : ℝ) + 2) * ((X0 : ℝ) * (1 + Real.log X0)) := by
  unfold smallStage
  rw [smallLoop_cost, Nat.cast_sum]
  set K := Nat.sqrt X0 with hK
  have hK1 : 1 ≤ K := Nat.sqrt_pos.mpr hX
  have hKle : K ≤ X0 := Nat.sqrt_le_self X0
  have hX0pos : (0 : ℝ) < X0 := by exact_mod_cast hX
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK1
  have hlogle : Real.log K ≤ Real.log X0 :=
    Real.log_le_log hKpos (by exact_mod_cast hKle)
  have hlog0 : 0 ≤ Real.log X0 := Real.log_nonneg (by exact_mod_cast hX)
  have hharm : ∑ a ∈ Icc 1 K, ((a : ℝ))⁻¹ ≤ 1 + Real.log K := by
    have hH : ∑ a ∈ Icc 1 K, ((a : ℝ))⁻¹ = (harmonic K : ℝ) := by
      simp [harmonic_eq_sum_Icc]
    rw [hH]
    exact harmonic_le_one_add_log K
  have sub_le : ∀ q a : ℕ, 1 ≤ a → q + 1 - a ≤ q := fun q a ha => by omega
  have term : ∀ a ∈ Icc 1 K,
      ((((X0 / a + 1 - a) * (c + 1) + 1 : ℕ)) : ℝ) ≤ ((c : ℝ) + 1) * X0 * (a : ℝ)⁻¹ + 1 := by
    intro a ha
    have ha1 : 1 ≤ a := (Finset.mem_Icc.mp ha).1
    have h2 : ((X0 / a + 1 - a : ℕ) : ℝ) ≤ (X0 : ℝ) / a :=
      (Nat.cast_le.2 (sub_le _ _ ha1)).trans Nat.cast_div_le
    have h3 := mul_le_mul_of_nonneg_right h2 (by positivity : (0 : ℝ) ≤ (c : ℝ) + 1)
    have e : (X0 : ℝ) / a * ((c : ℝ) + 1) = ((c : ℝ) + 1) * X0 * (a : ℝ)⁻¹ := by ring
    have e2 : ((((X0 / a + 1 - a) * (c + 1) + 1 : ℕ)) : ℝ)
        = ((X0 / a + 1 - a : ℕ) : ℝ) * ((c : ℝ) + 1) + 1 := by
      simp only [Nat.cast_add, Nat.cast_mul, Nat.cast_one]
    rw [e2]
    linarith
  calc ∑ a ∈ Icc 1 K, ((((X0 / a + 1 - a) * (c + 1) + 1 : ℕ)) : ℝ)
      ≤ ∑ a ∈ Icc 1 K, (((c : ℝ) + 1) * X0 * (a : ℝ)⁻¹ + 1) := Finset.sum_le_sum term
    _ = ((c : ℝ) + 1) * X0 * ∑ a ∈ Icc 1 K, (a : ℝ)⁻¹ + K := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        simp
    _ ≤ ((c : ℝ) + 1) * X0 * (1 + Real.log K) + K := by
        have : 0 ≤ ((c : ℝ) + 1) * X0 := by positivity
        have := mul_le_mul_of_nonneg_left hharm this
        linarith
    _ ≤ ((c : ℝ) + 1) * X0 * (1 + Real.log X0) + X0 := by
        have h0 : 0 ≤ ((c : ℝ) + 1) * X0 := by positivity
        have := mul_le_mul_of_nonneg_left (by linarith : 1 + Real.log K ≤ 1 + Real.log X0) h0
        have hKX : (K : ℝ) ≤ X0 := by exact_mod_cast hKle
        linarith
    _ ≤ ((c : ℝ) + 2) * ((X0 : ℝ) * (1 + Real.log X0)) := by
        have hY : (X0 : ℝ) ≤ (X0 : ℝ) * (1 + Real.log X0) := by nlinarith
        nlinarith

theorem smallStage_le_smallCostM (w : ℕ) (N : ℝ) (hN : 2 ≤ N) (f : ℕ → ℝ) (c : ℕ)
    (hc : (c : ℝ) + 2 ≤ Real.log N ^ w) :
    ((smallStage f c ⌊N ^ (9 / 28 : ℝ)⌋₊).2 : ℝ) ≤ smallCostM w N := by
  have hN0 : 0 < N := by linarith
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by linarith)
  have h1 : (1 : ℝ) ≤ N ^ (9 / 28 : ℝ) := Real.one_le_rpow (by linarith) (by norm_num)
  have hX : 1 ≤ ⌊N ^ (9 / 28 : ℝ)⌋₊ := (Nat.one_le_floor_iff _).mpr h1
  have hX0le : ((⌊N ^ (9 / 28 : ℝ)⌋₊ : ℕ) : ℝ) ≤ N ^ (9 / 28 : ℝ) :=
    Nat.floor_le (Real.rpow_nonneg hN0.le _)
  have hX0pos : (0 : ℝ) < ((⌊N ^ (9 / 28 : ℝ)⌋₊ : ℕ) : ℝ) := by exact_mod_cast hX
  have hpowle : N ^ (9 / 28 : ℝ) ≤ N := by
    have := Real.rpow_le_rpow_of_exponent_le (by linarith : (1 : ℝ) ≤ N)
      (by norm_num : (9 / 28 : ℝ) ≤ 1)
    rwa [Real.rpow_one] at this
  have hlog : Real.log ((⌊N ^ (9 / 28 : ℝ)⌋₊ : ℕ) : ℝ) ≤ Real.log N :=
    Real.log_le_log hX0pos (hX0le.trans hpowle)
  have hlog0 : 0 ≤ Real.log ((⌊N ^ (9 / 28 : ℝ)⌋₊ : ℕ) : ℝ) :=
    Real.log_nonneg (by exact_mod_cast hX)
  have h := smallStage_cost_le f c _ hX
  refine h.trans ?_
  unfold smallCostM
  have hin : ((⌊N ^ (9 / 28 : ℝ)⌋₊ : ℕ) : ℝ) * (1 + Real.log ((⌊N ^ (9 / 28 : ℝ)⌋₊ : ℕ) : ℝ))
      ≤ N ^ (9 / 28 : ℝ) * (1 + Real.log N) :=
    mul_le_mul hX0le (by linarith) (by linarith) (Real.rpow_nonneg hN0.le _)
  exact mul_le_mul hc hin (by positivity) (by positivity)

end DirichletDivisor
