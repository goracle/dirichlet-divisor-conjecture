module

public import DirichletDivisor.FrequencyLocalized.QuadPhase1Tables
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Rescale
public import DirichletDivisor.FrequencyLocalized.CubicEndpointL53
public import DirichletDivisor.FrequencyLocalized.CubicNearPieces

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 endpoint moments as slope-one quadratic-sum moments

`l53G` of the level-`i` theta factor (shifted by `h`) equals a rescaled `l53Obj`, the object that
`lemma53_near_explicit_cost` evaluates.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

theorem weighted_rescale_ne (s l : ℕ) (a b α t u v : ℝ) (hα : α ≠ 0) :
    ∫ y in u..v, quadSumF s a b (α * y) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      ((α : ℂ) ^ (l + 1))⁻¹ *
        ∫ z in (α * u)..(α * v), quadSumF s a b z * (((z : ℂ)) ^ l * unitPhase ((t / α) * z)) := by
  have := intervalIntegral.integral_comp_mul_left
    (fun z : ℝ => quadSumF s a b z * (((z : ℂ)) ^ l * unitPhase ((t / α) * z)))
    (a := u) (b := v) (c := α) hα
  have e : ∀ y : ℝ, (t / α) * (α * y) = t * y := fun y => by field_simp
  simp only [e] at this
  have h2 : ∀ y : ℝ, quadSumF s a b (α * y) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      ((α : ℂ) ^ l)⁻¹ * (quadSumF s a b (α * y) * ((((α * y : ℝ) : ℂ)) ^ l * unitPhase (t * y))) := by
    intro y
    have : (α : ℂ) ≠ 0 := by exact_mod_cast hα
    push_cast
    rw [mul_pow]
    field_simp
  simp_rw [h2]
  rw [intervalIntegral.integral_const_mul, this, Complex.real_smul]
  have : (α : ℂ) ≠ 0 := by exact_mod_cast hα
  push_cast
  rw [pow_succ]
  field_simp

/-- The level-`i` shifted theta factor as a slope-`α` quadratic sum, `α = -αG/2^i`. -/
theorem phase1G_theta_shift_eq (n0 : ℕ) (a0 αG b0 h : ℝ) (i : ℕ) (y : ℝ) :
    phase1G (thetaG0 n0 a0 αG b0) i (y - h) =
      quadSumF n0 (a0 - αG / 2 ^ i * h) b0 ((-(αG / 2 ^ i)) * y) := by
  rw [phase1G_theta]
  unfold thetaSum quadSumF phase1State
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1
  ring

theorem l53G_theta_eq_obj (n0 : ℕ) (a0 αG b0 h : ℝ) (i l : ℕ) (hα : αG ≠ 0) (t w z : ℝ) :
    l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - h)) l t w z =
      (((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹ *
        l53Obj n0 l (a0 - αG / 2 ^ i * h) b0 (t / (-(αG / 2 ^ i)))
          ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z) := by
  have hne : (-(αG / 2 ^ i)) ≠ 0 := by
    have : (2 : ℝ) ^ i ≠ 0 := by positivity
    simpa [this] using hα
  unfold l53G l53Obj
  have : ∀ y : ℝ, phase1G (thetaG0 n0 a0 αG b0) i (y - h) * (((y : ℂ)) ^ l * unitPhase (t * y)) =
      quadSumF n0 (a0 - αG / 2 ^ i * h) b0 ((-(αG / 2 ^ i)) * y) *
        (((y : ℂ)) ^ l * unitPhase (t * y)) := fun y => by rw [phase1G_theta_shift_eq]
  simp_rw [this]
  exact weighted_rescale_ne _ _ _ _ _ _ _ _ hne

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- The near-evaluator value for `∫_w^z quadSumF (s+1) a b x · x^l e(t x)`, `N` pieces. -/
noncomputable def nearTotal (N K s D e l : ℕ) (a b t w z : ℝ) : ℂ :=
  ∑ i ∈ Finset.range N, nearEval K s D e l 1 a b t (w + ((i : ℝ) + 1 / 2) * ((z - w) / N))
    (w + (i : ℝ) * ((z - w) / N)) (w + ((i : ℝ) + 1) * ((z - w) / N))
    ((((s : ℝ) - 1) / 2 : ℝ) : ℂ)
    ⌊(a + 2 * b - (w + ((i : ℝ) + 1) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋
    ⌊(a + 2 * b - (w + (i : ℝ) * ((z - w) / N))) * (K : ℝ)⌋ ⌊b * (K : ℝ) ^ 2⌋

/-- **One Phase 1 table entry via the Lemma 5.3 near evaluator, with cost data.**  For the level-`i`
theta factor shifted by `h` (`αG > 0`, so the slope `-αG/2^i` is negative and the interval flips),
`l53G … l t w z` is within `η` of `-(α'^(l+1))⁻¹ · nearTotal …` on `[α' z, α' w]`, where the explicit
`N, K, D, e` obey the polylog bounds of `lemma53_near_explicit_cost` (at accuracy
`|α'|^(l+1) η`). -/
theorem phase1_table_entry (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : 0 < αG) (i l : ℕ)
    (t w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    let α' : ℝ := -(αG / 2 ^ i)
    let a : ℝ := a0 - αG / 2 ^ i * h
    let R : ℝ := |α'| * (|w| + |z|)
    ∃ N K D e : ℕ, N = ⌈Real.pi * |t / α'| * (α' * w - α' * z)⌉₊ +
      ⌈2 * (((n0 - 1 + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t / α'|) * (α' * w - α' * z) ^ 2) /
        (|α'| ^ (l + 1) * η)⌉₊ + 1 ∧ 0 < K ∧ (n0 - 1) ≤ K ∧
      (∀ η' : ℝ, η' = ((|α'| ^ (l + 1) * η) / (2 * N)) /
          (1 + ∑ i ∈ Finset.range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)) →
        K ≤ (n0 - 1) + 1 + (l + 1) * (⌈3 * (((n0 - 1 : ℕ) : ℝ) * (4 * Real.pi) *
          (((n0 - 1 : ℕ) : ℝ) + ((n0 - 1 : ℕ) : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D ≤ (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
          η'⌉₊) ∧
        e ≤ (l + 1) * ((l + 1) * Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + ((n0 - 1 : ℕ) : ℝ)) ^ D⌉₊ +
          Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps N 1 (l + 1) D c ≤ nearCostEnvelope (N + 1 + (l + 1) +
          (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
            η'⌉₊) + c)) ∧
      ‖l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - h)) l t w z -
        (-(((α' : ℂ) ^ (l + 1))⁻¹) * nearTotal N K (n0 - 1) D e l a b0 (t / α') (α' * z) (α' * w))‖
        ≤ η := by
  intro α' a R
  have h2 : (2 : ℝ) ^ i ≠ 0 := by positivity
  have hα' : α' ≠ 0 := by
    have : αG / 2 ^ i ≠ 0 := div_ne_zero hα.ne' h2
    simpa [α'] using this
  have hneg : α' < 0 := by
    have : 0 < αG / 2 ^ i := by positivity
    simp only [α']; linarith
  have hpow : 0 < |α'| ^ (l + 1) := by positivity
  have hwz' : α' * z ≤ α' * w := by nlinarith
  have hR : ∀ x ∈ Set.Icc (α' * z) (α' * w), |x| ≤ R := by
    intro x hx
    have h1 : |x| ≤ max |α' * z| |α' * w| := by
      rw [abs_le]; constructor
      · have := neg_abs_le (α' * z); have := le_max_left |α' * z| |α' * w|; linarith [hx.1]
      · have := le_abs_self (α' * w); have := le_max_right |α' * z| |α' * w|; linarith [hx.2]
    refine h1.trans ?_
    simp only [R, abs_mul]
    refine max_le ?_ ?_ <;> nlinarith [abs_nonneg α', abs_nonneg z, abs_nonneg w]
  obtain ⟨N, K, D, e, hN, hK, hsK, hcost, hacc⟩ :=
    lemma53_near_explicit_cost (n0 - 1) l (by omega) a b0 (t / α') (α' * z) (α' * w) R hwz' hR
      (|α'| ^ (l + 1) * η) (by positivity) c
  refine ⟨N, K, D, e, ?_, hK, hsK, ?_, ?_⟩
  · exact hN
  · exact hcost
  · rw [l53G_theta_eq_obj n0 a0 αG b0 h i l hα.ne' t w z]
    have hobj : l53Obj n0 l a b0 (t / α') (α' * w) (α' * z) =
        -∫ x in (α' * z)..(α' * w), quadSumF (n0 - 1 + 1) a b0 x *
          (((x : ℂ)) ^ l * unitPhase ((t / α') * x)) := by
      unfold l53Obj
      rw [intervalIntegral.integral_symm]
      have : n0 - 1 + 1 = n0 := by omega
      rw [this]
    have hnt : nearTotal N K (n0 - 1) D e l a b0 (t / α') (α' * z) (α' * w) = _ := rfl
    simp only [α'] at hobj ⊢
    rw [hobj]
    have hn : ‖(((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹‖ * (|α'| ^ (l + 1) * η) = η := by
      rw [norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs]
      have : |(-(αG / 2 ^ i) : ℝ)| = |α'| := rfl
      rw [this]; field_simp
    have key : ‖(∫ x in (α' * z)..(α' * w), quadSumF (n0 - 1 + 1) a b0 x *
          (((x : ℂ)) ^ l * unitPhase ((t / α') * x))) - nearTotal N K (n0 - 1) D e l a b0 (t / α')
          (α' * z) (α' * w)‖ ≤ |α'| ^ (l + 1) * η := hacc
    calc _ = ‖(((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹‖ * ‖(∫ x in (α' * z)..(α' * w),
          quadSumF (n0 - 1 + 1) a b0 x * (((x : ℂ)) ^ l * unitPhase ((t / α') * x))) -
          nearTotal N K (n0 - 1) D e l a b0 (t / α') (α' * z) (α' * w)‖ := by
          rw [← norm_mul, ← norm_neg]; congr 1; ring
      _ ≤ _ := by rw [← hn]; exact mul_le_mul_of_nonneg_left key (norm_nonneg _)

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- **Table entry for `αG < 0`** (the orientation of the decoupled cubic sum: `G₀(x) = F(a − x)`): slope
`α' = -αG/2^i > 0`, no flip; `l53G … l t w z` is within `η` of `(α'^(l+1))⁻¹ · nearTotal …` on `[α' w, α' z]`, where the explicit
`N, K, D, e` obey the polylog bounds of `lemma53_near_explicit_cost` (at accuracy
`|α'|^(l+1) η`). -/
theorem phase1_table_entry_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : αG < 0) (i l : ℕ)
    (t w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    let α' : ℝ := -(αG / 2 ^ i)
    let a : ℝ := a0 - αG / 2 ^ i * h
    let R : ℝ := |α'| * (|w| + |z|)
    ∃ N K D e : ℕ, N = ⌈Real.pi * |t / α'| * (α' * z - α' * w)⌉₊ +
      ⌈2 * (((n0 - 1 + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t / α'|) * (α' * z - α' * w) ^ 2) /
        (|α'| ^ (l + 1) * η)⌉₊ + 1 ∧ 0 < K ∧ (n0 - 1) ≤ K ∧
      (∀ η' : ℝ, η' = ((|α'| ^ (l + 1) * η) / (2 * N)) /
          (1 + ∑ i ∈ Finset.range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)) →
        K ≤ (n0 - 1) + 1 + (l + 1) * (⌈3 * (((n0 - 1 : ℕ) : ℝ) * (4 * Real.pi) *
          (((n0 - 1 : ℕ) : ℝ) + ((n0 - 1 : ℕ) : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D ≤ (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
          η'⌉₊) ∧
        e ≤ (l + 1) * ((l + 1) * Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + ((n0 - 1 : ℕ) : ℝ)) ^ D⌉₊ +
          Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps N 1 (l + 1) D c ≤ nearCostEnvelope (N + 1 + (l + 1) +
          (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
            η'⌉₊) + c)) ∧
      ‖l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - h)) l t w z -
        ((((α' : ℂ) ^ (l + 1))⁻¹) * nearTotal N K (n0 - 1) D e l a b0 (t / α') (α' * w) (α' * z))‖
        ≤ η := by
  intro α' a R
  have h2 : (2 : ℝ) ^ i ≠ 0 := by positivity
  have hα' : α' ≠ 0 := by
    have : αG / 2 ^ i ≠ 0 := div_ne_zero hα.ne h2
    simpa [α'] using this
  have hneg : 0 < α' := by
    have : αG / 2 ^ i < 0 := div_neg_of_neg_of_pos hα (by positivity)
    simp only [α']; linarith
  have hpow : 0 < |α'| ^ (l + 1) := by positivity
  have hwz' : α' * w ≤ α' * z := by nlinarith
  have hR : ∀ x ∈ Set.Icc (α' * w) (α' * z), |x| ≤ R := by
    intro x hx
    have h1 : |x| ≤ max |α' * z| |α' * w| := by
      rw [abs_le]; constructor
      · have := neg_abs_le (α' * w); have := le_max_right |α' * z| |α' * w|; linarith [hx.1]
      · have := le_abs_self (α' * z); have := le_max_left |α' * z| |α' * w|; linarith [hx.2]
    refine h1.trans ?_
    simp only [R, abs_mul]
    refine max_le ?_ ?_ <;> nlinarith [abs_nonneg α', abs_nonneg z, abs_nonneg w]
  obtain ⟨N, K, D, e, hN, hK, hsK, hcost, hacc⟩ :=
    lemma53_near_explicit_cost (n0 - 1) l (by omega) a b0 (t / α') (α' * w) (α' * z) R hwz' hR
      (|α'| ^ (l + 1) * η) (by positivity) c
  refine ⟨N, K, D, e, ?_, hK, hsK, ?_, ?_⟩
  · exact hN
  · exact hcost
  · rw [l53G_theta_eq_obj n0 a0 αG b0 h i l hα.ne t w z]
    have hobj : l53Obj n0 l a b0 (t / α') (α' * w) (α' * z) =
        ∫ x in (α' * w)..(α' * z), quadSumF (n0 - 1 + 1) a b0 x *
          (((x : ℂ)) ^ l * unitPhase ((t / α') * x)) := by
      unfold l53Obj
      have : n0 - 1 + 1 = n0 := by omega
      rw [this]
    have hnt : nearTotal N K (n0 - 1) D e l a b0 (t / α') (α' * z) (α' * w) = _ := rfl
    simp only [α'] at hobj ⊢
    rw [hobj]
    have hn : ‖(((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹‖ * (|α'| ^ (l + 1) * η) = η := by
      rw [norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs]
      have : |(-(αG / 2 ^ i) : ℝ)| = |α'| := rfl
      rw [this]; field_simp
    have key : ‖(∫ x in (α' * w)..(α' * z), quadSumF (n0 - 1 + 1) a b0 x *
          (((x : ℂ)) ^ l * unitPhase ((t / α') * x))) - nearTotal N K (n0 - 1) D e l a b0 (t / α')
          (α' * w) (α' * z)‖ ≤ |α'| ^ (l + 1) * η := hacc
    calc _ = ‖(((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹‖ * ‖(∫ x in (α' * w)..(α' * z),
          quadSumF (n0 - 1 + 1) a b0 x * (((x : ℂ)) ^ l * unitPhase ((t / α') * x))) -
          nearTotal N K (n0 - 1) D e l a b0 (t / α') (α' * w) (α' * z)‖ := by
          rw [← norm_mul]; congr 1; ring
      _ ≤ _ := by rw [← hn]; exact mul_le_mul_of_nonneg_left key (norm_nonneg _)

end ThreeTen
end DirichletDivisor

namespace DirichletDivisor
namespace ThreeTen

/-- A whole table family (one piece `[w,z]`, shift `h`, level `i`) as an explicit near-evaluator
function `T y l`, accurate to `η` at every `(y, l)`; the data `N K D e` are exposed per `(y, l)`. -/
theorem phase1_table_family (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : 0 < αG) (i : ℕ)
    (w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ (T : ℝ → ℕ → ℂ) (N K D e : ℝ → ℕ → ℕ),
      (∀ y l, 0 < K y l ∧ n0 - 1 ≤ K y l) ∧
      (∀ y l, T y l = -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * h) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * z) ((-(αG / 2 ^ i)) * w)) ∧
      (∀ y l, ∀ η' : ℝ, η' = ((|(-(αG / 2 ^ i))| ^ (l + 1) * η) / (2 * N y l)) /
          (1 + ∑ q ∈ Finset.range (l + 1), ‖farCoeff l q‖ * (2 * (|(-(αG / 2 ^ i))| * (|w| + |z|)) ^ q)) →
        K y l ≤ (n0 - 1) + 1 + (l + 1) * (⌈3 * (((n0 - 1 : ℕ) : ℝ) * (4 * Real.pi) *
          (((n0 - 1 : ℕ) : ℝ) + ((n0 - 1 : ℕ) : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D y l ≤ (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
          η'⌉₊) ∧
        e y l ≤ (l + 1) * ((l + 1) * Nat.clog 2 ⌈((D y l : ℝ) + 1) * ((K y l : ℝ) + ((n0 - 1 : ℕ) : ℝ)) ^ D y l⌉₊ +
          Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps (N y l) 1 (l + 1) (D y l) c ≤ nearCostEnvelope (N y l + 1 + (l + 1) +
          (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
            η'⌉₊) + c)) ∧
      ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - h)) l y w z - T y l‖ ≤ η := by
  have H := fun (y : ℝ) (l : ℕ) => phase1_table_entry n0 hn0 a0 αG b0 h hα i l y w z hwz η hη c
  simp only at H
  choose N K D e hN hK hsK hcost hacc using H
  exact ⟨fun y l => -((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * h) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * z) ((-(αG / 2 ^ i)) * w), N, K, D, e,
    fun y l => ⟨hK y l, hsK y l⟩, fun _ _ => rfl, fun y l => hcost y l, fun y l => hacc y l⟩

/-- A whole table family (one piece `[w,z]`, shift `h`, level `i`) as an explicit near-evaluator
function `T y l`, accurate to `η` at every `(y, l)`; the data `N K D e` are exposed per `(y, l)`. -/
theorem phase1_table_family_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : αG < 0) (i : ℕ)
    (w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ (T : ℝ → ℕ → ℂ) (N K D e : ℝ → ℕ → ℕ),
      (∀ y l, 0 < K y l ∧ n0 - 1 ≤ K y l) ∧
      (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * h) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z)) ∧
      (∀ y l, ∀ η' : ℝ, η' = ((|(-(αG / 2 ^ i))| ^ (l + 1) * η) / (2 * N y l)) /
          (1 + ∑ q ∈ Finset.range (l + 1), ‖farCoeff l q‖ * (2 * (|(-(αG / 2 ^ i))| * (|w| + |z|)) ^ q)) →
        K y l ≤ (n0 - 1) + 1 + (l + 1) * (⌈3 * (((n0 - 1 : ℕ) : ℝ) * (4 * Real.pi) *
          (((n0 - 1 : ℕ) : ℝ) + ((n0 - 1 : ℕ) : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D y l ≤ (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
          η'⌉₊) ∧
        e y l ≤ (l + 1) * ((l + 1) * Nat.clog 2 ⌈((D y l : ℝ) + 1) * ((K y l : ℝ) + ((n0 - 1 : ℕ) : ℝ)) ^ D y l⌉₊ +
          Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps (N y l) 1 (l + 1) (D y l) c ≤ nearCostEnvelope (N y l + 1 + (l + 1) +
          (l + 1) * ((n0 - 1 + 1) * Nat.clog 2 ⌈1 + 3 * (1 + ((n0 - 1 : ℕ) : ℝ) * (l + 1) * 2 ^ l) /
            η'⌉₊) + c)) ∧
      ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - h)) l y w z - T y l‖ ≤ η := by
  have H := fun (y : ℝ) (l : ℕ) => phase1_table_entry_neg n0 hn0 a0 αG b0 h hα i l y w z hwz η hη c
  simp only at H
  choose N K D e hN hK hsK hcost hacc using H
  exact ⟨fun y l => ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        nearTotal (N y l) (K y l) (n0 - 1) (D y l) (e y l) l (a0 - αG / 2 ^ i * h) b0
          (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z), N, K, D, e,
    fun y l => ⟨hK y l, hsK y l⟩, fun _ _ => rfl, fun y l => hcost y l, fun y l => hacc y l⟩

end ThreeTen
end DirichletDivisor
