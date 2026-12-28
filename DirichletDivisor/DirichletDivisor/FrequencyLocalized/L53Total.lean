module

public import DirichletDivisor.FrequencyLocalized.L53Tiling
public import DirichletDivisor.FrequencyLocalized.CubicFarPolylog
public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableForm
public import DirichletDivisor.FrequencyLocalized.CubicNearPiecesT

@[expose] public section

set_option linter.style.whitespace false

/-!
# Lemma 5.3 with a polylog leaf count (risk R8)

Leaf data `FarLeaf`/`NearLeaf`, their evaluator values and op counts, the per-leaf accuracy lemmas,
and `l53_total_eval`: for `n ≥ 2` the integral `∫_w^z quadSumF n a b x · x^l e(t x) dx` is within `η`
of the sum of the leaf values, where there are at most `7(⌊log₂ n⌋+1)` far leaves and at most one
near leaf.  Far leaves have `D ≤ farDb n (l+1) Λ`, near leaves obey the bounds of
`lemma53_near_explicit_cost`.  The op count of the leaf list is `l53Ops`.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

structure FarLeaf where
  p : ℕ
  n : ℕ
  K : ℕ
  D : ℕ
  e : ℕ

noncomputable def FarLeaf.value (a b t w z : ℝ) (l : ℕ) (f : FarLeaf) : ℂ :=
  unitPhase (a * (f.p : ℝ) + b * (f.p : ℝ) ^ 2) *
    farEval f.K f.n f.D f.e l (t - (f.p : ℝ)) w z ((((f.n : ℝ) - 1) / 2 : ℝ) : ℂ)
      ⌊((a + 2 * b * (f.p : ℝ)) - z) * (f.K : ℝ)⌋ ⌊b * (f.K : ℝ) ^ 2⌋
      ⌊((a + 2 * b * (f.p : ℝ)) - w) * (f.K : ℝ)⌋ ⌊b * (f.K : ℝ) ^ 2⌋

def FarLeaf.ops (l c : ℕ) (f : FarLeaf) : ℕ := farEvalOps (l + 1) f.D c

structure NearLeaf where
  p : ℕ
  n : ℕ
  N : ℕ
  T : ℕ
  K : ℕ
  D : ℕ
  e : ℕ

noncomputable def NearLeaf.value (a b t w z : ℝ) (l : ℕ) (f : NearLeaf) : ℂ :=
  unitPhase (a * (f.p : ℝ) + b * (f.p : ℝ) ^ 2) *
    nearTotalT f.N f.T f.K (f.n - 1) f.D f.e l (a + 2 * b * (f.p : ℝ)) b (t - (f.p : ℝ)) w z

def NearLeaf.ops (l c : ℕ) (f : NearLeaf) : ℕ := nearPartitionTOps f.N f.T (l + f.T) f.D c

/-- Total evaluator value of a leaf list. -/
noncomputable def l53Value (a b t w z : ℝ) (l : ℕ) (fl : List FarLeaf) (nl : Option NearLeaf) : ℂ :=
  (fl.map (FarLeaf.value a b t w z l)).sum + ((nl.map (NearLeaf.value a b t w z l)).getD 0)

/-- Total operation count of a leaf list. -/
def l53Ops (l c : ℕ) (fl : List FarLeaf) (nl : Option NearLeaf) : ℕ :=
  (fl.map (FarLeaf.ops l c)).sum + ((nl.map (NearLeaf.ops l c)).getD 0)

theorem far_leaf_exists (a b t w z : ℝ) (l p n : ℕ) (hn : 1 ≤ n)
    (hfar : 2 * (n : ℝ) ≤ |t - (p : ℝ)|) (η : ℝ) (hη : 0 < η) (hη1 : η ≤ 1) :
    ∃ K D e : ℕ, 0 < K ∧ n ≤ K ∧ D ≤ farDb n (l + 1) ((1 + farWeightSum l w z) / η) ∧
      ‖blockInt a b t w z l p n -
        FarLeaf.value a b t w z l ⟨p, n, K, D, e⟩‖ ≤ η := by
  have hF0 := farWeightSum_nonneg l w z
  have hΛ1 : 1 ≤ (1 + farWeightSum l w z) / η := by
    rw [le_div_iff₀ hη]; linarith
  obtain ⟨K, D, e, hK, hnK, -, hD, -, hacc⟩ := far_explicit_polylog n l hn
    (a + 2 * b * (p : ℝ)) b (t - (p : ℝ)) w z hfar η hη _ hΛ1 le_rfl
  refine ⟨K, D, e, hK, hnK, hD, ?_⟩
  unfold blockInt FarLeaf.value
  rw [← mul_sub, norm_mul, unitPhase_norm, one_mul]
  exact hacc

theorem near_leaf_exists (a b t w z R : ℝ) (l p s : ℕ) (hs1 : 1 ≤ s) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ K D e : ℕ, 0 < K ∧ s ≤ K ∧
      (∀ η' : ℝ, η' = nearEta3 s l R (t - (p : ℝ)) w z η →
        K ≤ s + 1 + (l + nearTT s l R w z η - 1 + 1) *
          (⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
        D ≤ (l + nearTT s l R w z η - 1 + 1) * ((s + 1) * Nat.clog 2
          ⌈1 + 3 * (1 + (s : ℝ) * ((l + nearTT s l R w z η - 1 : ℕ) + 1) *
            2 ^ (l + nearTT s l R w z η - 1)) / η'⌉₊) ∧
        e ≤ (l + nearTT s l R w z η - 1 + 1) * ((l + nearTT s l R w z η - 1 + 1) *
          Nat.clog 2 ⌈((D : ℝ) + 1) * ((K : ℝ) + s) ^ D⌉₊ + Nat.clog 2 ⌈3 / η'⌉₊) ∧
        nearPartitionTOps (nearNT (t - (p : ℝ)) w z) (nearTT s l R w z η)
            (l + nearTT s l R w z η) D c ≤
          nearCostEnvelope (nearNT (t - (p : ℝ)) w z + nearTT s l R w z η +
            (l + nearTT s l R w z η) +
            (l + nearTT s l R w z η - 1 + 1) * ((s + 1) * Nat.clog 2
              ⌈1 + 3 * (1 + (s : ℝ) * ((l + nearTT s l R w z η - 1 : ℕ) + 1) *
                2 ^ (l + nearTT s l R w z η - 1)) / η'⌉₊) + c)) ∧
      ‖blockInt a b t w z l p (s + 1) -
        NearLeaf.value a b t w z l ⟨p, s + 1, nearNT (t - (p : ℝ)) w z, nearTT s l R w z η,
          K, D, e⟩‖ ≤ η := by
  obtain ⟨K, D, e, hK, hsK, hb, hacc⟩ :=
    lemma53_near_explicit_T_cost s l hs1 (a + 2 * b * (p : ℝ)) b (t - (p : ℝ)) w z R hwz hR η hη c
  refine ⟨K, D, e, hK, hsK, hb, ?_⟩
  unfold blockInt NearLeaf.value
  simp only [Nat.add_sub_cancel]
  rw [← mul_sub, norm_mul, unitPhase_norm, one_mul]
  exact hacc

/-- Size data of a far leaf. -/
def FarLeafOK (w z : ℝ) (l : ℕ) (η : ℝ) (f : FarLeaf) : Prop :=
  1 ≤ f.n ∧ 0 < f.K ∧ f.n ≤ f.K ∧ f.D ≤ farDb f.n (l + 1) ((1 + farWeightSum l w z) / η)

theorem far_list_exists (a b t w z : ℝ) (l n0 : ℕ) (η : ℝ) (hη : 0 < η) (hη1 : η ≤ 1) :
    ∀ Lq : List (ℕ × ℕ),
      (∀ q ∈ Lq, 1 ≤ q.2 ∧ 2 * (q.2 : ℝ) ≤ |t - (q.1 : ℝ)| ∧ q.2 ≤ n0) →
      ∃ fl : List FarLeaf, fl.length = Lq.length ∧ (∀ f ∈ fl, FarLeafOK w z l η f) ∧
        (∀ f ∈ fl, f.n ≤ n0) ∧
        ‖(Lq.map fun q => blockInt a b t w z l q.1 q.2).sum - (fl.map (FarLeaf.value a b t w z l)).sum‖
          ≤ Lq.length * η := by
  intro Lq
  induction Lq with
  | nil => intro _; exact ⟨[], by simp, by simp, by simp, by simp⟩
  | cons q Lq ih =>
    intro hq
    obtain ⟨fl, hlen, hok, hn, hacc⟩ := ih (fun q' h => hq q' (List.mem_cons_of_mem _ h))
    obtain ⟨hq1, hq2, hq3⟩ := hq q (List.mem_cons_self ..)
    obtain ⟨K, D, e, hK, hnK, hD, herr⟩ := far_leaf_exists a b t w z l q.1 q.2 hq1 hq2 η hη hη1
    refine ⟨⟨q.1, q.2, K, D, e⟩ :: fl, by simp [hlen], ?_, ?_, ?_⟩
    · intro f hf
      rcases List.mem_cons.1 hf with rfl | hf
      · exact ⟨hq1, hK, hnK, hD⟩
      · exact hok f hf
    · intro f hf
      rcases List.mem_cons.1 hf with rfl | hf
      · exact hq3
      · exact hn f hf
    · simp only [List.map_cons, List.sum_cons, List.length_cons]
      have h1 : (blockInt a b t w z l q.1 q.2 +
          (Lq.map fun q => blockInt a b t w z l q.1 q.2).sum) -
          (FarLeaf.value a b t w z l ⟨q.1, q.2, K, D, e⟩ +
            (fl.map (FarLeaf.value a b t w z l)).sum) =
          (blockInt a b t w z l q.1 q.2 - FarLeaf.value a b t w z l ⟨q.1, q.2, K, D, e⟩) +
          ((Lq.map fun q => blockInt a b t w z l q.1 q.2).sum -
            (fl.map (FarLeaf.value a b t w z l)).sum) := by ring
      rw [h1]
      refine (norm_add_le _ _).trans ?_
      push_cast
      nlinarith

/-- Size data of a near leaf (the bounds of `lemma53_near_explicit_T_cost`). -/
def NearLeafOK (R η t w z : ℝ) (l c : ℕ) (f : NearLeaf) : Prop :=
  ∃ s : ℕ, f.n = s + 1 ∧ 1 ≤ s ∧
    f.N = nearNT (t - (f.p : ℝ)) w z ∧ f.T = nearTT s l R w z η ∧
    0 < f.K ∧ s ≤ f.K ∧
    (∀ η' : ℝ, η' = nearEta3 s l R (t - (f.p : ℝ)) w z η →
      f.K ≤ s + 1 + (l + f.T - 1 + 1) *
          (⌈3 * (s * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)) / η'⌉₊ + 1) ∧
      f.D ≤ (l + f.T - 1 + 1) * ((s + 1) * Nat.clog 2
          ⌈1 + 3 * (1 + (s : ℝ) * ((l + f.T - 1 : ℕ) + 1) * 2 ^ (l + f.T - 1)) / η'⌉₊) ∧
      f.e ≤ (l + f.T - 1 + 1) * ((l + f.T - 1 + 1) *
          Nat.clog 2 ⌈((f.D : ℝ) + 1) * ((f.K : ℝ) + s) ^ f.D⌉₊ + Nat.clog 2 ⌈3 / η'⌉₊) ∧
      nearPartitionTOps f.N f.T (l + f.T) f.D c ≤
        nearCostEnvelope (f.N + f.T + (l + f.T) +
          (l + f.T - 1 + 1) * ((s + 1) * Nat.clog 2
            ⌈1 + 3 * (1 + (s : ℝ) * ((l + f.T - 1 : ℕ) + 1) * 2 ^ (l + f.T - 1)) / η'⌉₊) + c))

/-- **Lemma 5.3 total evaluator, polylog leaf count.** -/
theorem l53_total_eval (a b t w z R : ℝ) (l n : ℕ) (hn : 2 ≤ n) (hwz : w ≤ z)
    (hR : ∀ x ∈ Set.Icc w z, |x| ≤ R) (η : ℝ) (hη : 0 < η) (hη1 : η ≤ 1) (c : ℕ) :
    ∃ (fl : List FarLeaf) (nl : Option NearLeaf),
      fl.length ≤ 7 * (Nat.log 2 n + 1) + 1 ∧
      (∀ f ∈ fl, FarLeafOK w z l (η / (7 * ((Nat.log 2 n : ℝ) + 1) + 1)) f ∧ f.n ≤ n) ∧
      (∀ f ∈ nl, NearLeafOK R (η / (7 * ((Nat.log 2 n : ℝ) + 1) + 1)) t w z l c f ∧ f.n ≤ 8 ∧
        |t - (f.p : ℝ)| < 16) ∧
      ‖(∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x))) -
        l53Value a b t w z l fl nl‖ ≤ η := by
  classical
  obtain ⟨Lf, mid, hlen, hfar, hmid, h8, hmn, hsum⟩ := l53_tiling a b t w z l n hn
  set m : ℕ := Nat.log 2 n + 1 with hm
  have hmR : ((m : ℕ) : ℝ) = (Nat.log 2 n : ℝ) + 1 := by rw [hm]; push_cast; ring
  have hden : (0 : ℝ) < 7 * ((Nat.log 2 n : ℝ) + 1) + 1 := by positivity
  set η0 : ℝ := η / (7 * ((Nat.log 2 n : ℝ) + 1) + 1) with hη0
  have hη0pos : 0 < η0 := div_pos hη hden
  have hη01 : η0 ≤ 1 := by
    rw [hη0, div_le_one hden]
    have : (0 : ℝ) ≤ Nat.log 2 n := Nat.cast_nonneg _
    nlinarith
  have hlenR : (Lf.length : ℝ) + 1 ≤ 7 * ((Nat.log 2 n : ℝ) + 1) + 1 := by
    have : (Lf.length : ℝ) ≤ 7 * (m : ℝ) := by exact_mod_cast hlen
    rw [hmR] at this; linarith
  have hηeq : η = η0 * (7 * ((Nat.log 2 n : ℝ) + 1) + 1) := by
    rw [hη0]; field_simp
  have key : (Lf.length : ℝ) * η0 ≤ η := by rw [hηeq]; nlinarith
  have key2 : ((Lf.length : ℝ) + 1) * η0 ≤ η := by rw [hηeq]; nlinarith
  have hfull : blockInt a b t w z l 0 n =
      ∫ x in w..z, quadSumF n a b x * (((x : ℂ)) ^ l * unitPhase (t * x)) := blockInt_zero a b t w z l n
  rw [← hfull, ← hsum]
  rcases hmid with h0 | hfm | hnear
  · -- empty middle block
    obtain ⟨fl, hl, hok, hn', hacc⟩ := far_list_exists a b t w z l n η0 hη0pos hη01 Lf hfar
    refine ⟨fl, none, by omega, fun f hf => ⟨hok f hf, hn' f hf⟩, by simp, ?_⟩
    have hb0 : blockInt a b t w z l mid.1 mid.2 = 0 := by rw [h0]; exact blockInt_len_zero ..
    simp only [l53Value, Option.map_none, Option.getD_none, add_zero, hb0]
    exact hacc.trans key
  · -- far middle block
    obtain ⟨fl, hl, hok, hn', hacc⟩ := far_list_exists a b t w z l n η0 hη0pos hη01 (Lf ++ [mid])
      (by
        intro q hq
        rcases List.mem_append.1 hq with h | h
        · exact hfar q h
        · have : q = mid := by simpa using h
          subst this
          exact ⟨hfm.1, hfm.2, hmn⟩)
    refine ⟨fl, none, by simp [hl]; omega, fun f hf => ⟨hok f hf, hn' f hf⟩, by simp, ?_⟩
    simp only [l53Value, Option.map_none, Option.getD_none, add_zero]
    have h1 : (Lf.map fun q => blockInt a b t w z l q.1 q.2).sum + blockInt a b t w z l mid.1 mid.2 =
        ((Lf ++ [mid]).map fun q => blockInt a b t w z l q.1 q.2).sum := by simp
    rw [h1]
    refine hacc.trans ?_
    simp only [List.length_append, List.length_singleton]
    push_cast
    exact key2
  · -- near middle block
    obtain ⟨hm2, hm8, hmlt⟩ := hnear
    obtain ⟨fl, hl, hok, hn', hacc⟩ := far_list_exists a b t w z l n η0 hη0pos hη01 Lf hfar
    obtain ⟨s, hs⟩ : ∃ s, mid.2 = s + 1 := ⟨mid.2 - 1, by omega⟩
    obtain ⟨K, D, e, hK, hsK, hb, herr⟩ := near_leaf_exists a b t w z R l mid.1 s (by omega) hwz hR
      η0 hη0pos c
    refine ⟨fl, some ⟨mid.1, s + 1, nearNT (t - (mid.1 : ℝ)) w z, nearTT s l R w z η0, K, D, e⟩, by omega, fun f hf => ⟨hok f hf, hn' f hf⟩, ?_, ?_⟩
    · intro f hf
      simp only [Option.mem_def, Option.some.injEq] at hf
      subst hf
      exact ⟨⟨s, rfl, by omega, rfl, rfl, hK, hsK, hb⟩, by simp only; omega, by
        simp only
        have : (mid.2 : ℝ) ≤ 8 := by exact_mod_cast h8
        linarith⟩
    · simp only [l53Value, Option.map_some, Option.getD_some]
      have hb' : blockInt a b t w z l mid.1 mid.2 = blockInt a b t w z l mid.1 (s + 1) := by rw [hs]
      rw [hb']
      have h1 : (Lf.map fun q => blockInt a b t w z l q.1 q.2).sum + blockInt a b t w z l mid.1 (s + 1) -
          ((fl.map (FarLeaf.value a b t w z l)).sum +
            NearLeaf.value a b t w z l ⟨mid.1, s + 1, nearNT (t - (mid.1 : ℝ)) w z, nearTT s l R w z η0, K, D, e⟩) =
          ((Lf.map fun q => blockInt a b t w z l q.1 q.2).sum - (fl.map (FarLeaf.value a b t w z l)).sum) +
          (blockInt a b t w z l mid.1 (s + 1) - NearLeaf.value a b t w z l ⟨mid.1, s + 1, nearNT (t - (mid.1 : ℝ)) w z, nearTT s l R w z η0, K, D, e⟩) := by
        ring
      rw [h1]
      refine (norm_add_le _ _).trans ?_
      have := hacc
      linarith [herr]

end ThreeTen
end DirichletDivisor
