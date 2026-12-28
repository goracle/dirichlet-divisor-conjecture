module

public import DirichletDivisor.FrequencyLocalized.L53Total

@[expose] public section

set_option linter.style.whitespace false

/-!
# Op count of the Lemma 5.3 total evaluator (risk R8)

`l53B` is an explicit size bound; `l53Ops_le` shows that the leaf list of `l53_total_eval` has
`l53Ops ≤ (7(⌊log₂ n⌋+1)+2) · nearCostEnvelope (l53B …)`.  Every ingredient of `l53B` is polylog in
`n`, `l`, `1/η`, `c`, `R`, `z - w` (`farDb` is logarithmic in `n·Λ`; `Nmax` is the near piece count
for `|t - p| < 16`).
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem farDb_mono (s s' rmax : ℕ) (Λ : ℝ) (h : s ≤ s') (hΛ : 0 ≤ Λ) :
    farDb s rmax Λ ≤ farDb s' rmax Λ := by
  unfold farDb nearQ
  apply Nat.clog_mono_right
  apply Nat.ceil_mono
  have : (s : ℝ) ≤ s' := by exact_mod_cast h
  gcongr

noncomputable def l53Nmax (R w z η0 : ℝ) (l : ℕ) : ℕ :=
  ⌈Real.pi * 16 * (z - w)⌉₊ + ⌈2 * (8 * R ^ l * (2 * Real.pi * 16) * (z - w) ^ 2) / η0⌉₊ + 1

noncomputable def l53Sum (R : ℝ) (l : ℕ) : ℝ := 1 + ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)

noncomputable def l53EtaMin (R w z η0 : ℝ) (l : ℕ) : ℝ :=
  (η0 / (2 * (l53Nmax R w z η0 l : ℕ))) / l53Sum R l

noncomputable def l53Dn (R w z η0 : ℝ) (l : ℕ) : ℕ :=
  (l + 1) * (8 * Nat.clog 2 ⌈1 + 3 * (1 + (7 : ℝ) * (l + 1) * 2 ^ l) / l53EtaMin R w z η0 l⌉₊)

noncomputable def l53B (R w z η0 : ℝ) (n l c : ℕ) : ℕ :=
  l53Nmax R w z η0 l + 1 + (l + 1) + l53Dn R w z η0 l + c +
    farDb n (l + 1) ((1 + farWeightSum l w z) / η0)

theorem far_ops_le (R w z η0 : ℝ) (n l c : ℕ) (f : FarLeaf) (hf : FarLeafOK w z l η0 f)
    (hfn : f.n ≤ n) (hΛ : 0 ≤ (1 + farWeightSum l w z) / η0) :
    f.ops l c ≤ nearCostEnvelope (l53B R w z η0 n l c) := by
  have hD : f.D ≤ farDb n (l + 1) ((1 + farWeightSum l w z) / η0) :=
    hf.2.2.2.trans (farDb_mono _ _ _ _ hfn hΛ)
  unfold FarLeaf.ops
  have h1 : farEvalOps (l + 1) f.D c ≤ nearPartitionTOps 1 1 (l + 1) f.D c := by
    unfold nearPartitionTOps; omega
  refine h1.trans (nearPartitionTOps_le_envelope _ _ _ _ _ _ ?_ ?_ ?_ ?_ ?_) <;>
    unfold l53B <;> omega

theorem near_ops_le (R t w z η0 : ℝ) (n l c : ℕ) (f : NearLeaf) (hR0 : 0 ≤ R) (hwz : w ≤ z)
    (hη0 : 0 < η0) (hf : NearLeafOK R η0 t w z l c f) (hfn : f.n ≤ 8) (hτ : |t - (f.p : ℝ)| < 16) :
    f.ops l c ≤ nearCostEnvelope (l53B R w z η0 n l c) := by
  obtain ⟨s, hs, hs1, hN, hK, hsK, hbd⟩ := hf
  have hs7 : s ≤ 7 := by omega
  have hs7R : ((s : ℕ) : ℝ) ≤ 7 := by exact_mod_cast hs7
  have hzw : 0 ≤ z - w := by linarith
  have hπ := Real.pi_pos
  have hτ0 := abs_nonneg (t - (f.p : ℝ))
  -- N ≤ Nmax
  have hNle : f.N ≤ l53Nmax R w z η0 l := by
    rw [hN]
    unfold l53Nmax
    have h1 : ⌈Real.pi * |t - (f.p : ℝ)| * (z - w)⌉₊ ≤ ⌈Real.pi * 16 * (z - w)⌉₊ := by
      apply Nat.ceil_mono; gcongr
    have h2 : ⌈2 * (((s + 1 : ℕ) : ℝ) * R ^ l * (2 * Real.pi * |t - (f.p : ℝ)|) * (z - w) ^ 2) / η0⌉₊ ≤
        ⌈2 * (8 * R ^ l * (2 * Real.pi * 16) * (z - w) ^ 2) / η0⌉₊ := by
      apply Nat.ceil_mono
      have : ((s + 1 : ℕ) : ℝ) ≤ 8 := by push_cast; linarith
      gcongr
    omega
  have hNpos : 0 < f.N := by rw [hN]; omega
  have hNmaxpos : 0 < l53Nmax R w z η0 l := by unfold l53Nmax; omega
  have hSum : 0 < l53Sum R l := by
    unfold l53Sum
    have : 0 ≤ ∑ i ∈ range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i) :=
      Finset.sum_nonneg fun i _ => by positivity
    linarith
  have hEmin : 0 < l53EtaMin R w z η0 l := by
    unfold l53EtaMin
    have : (0 : ℝ) < ((l53Nmax R w z η0 l : ℕ) : ℝ) := by exact_mod_cast hNmaxpos
    positivity
  set η' : ℝ := (η0 / (2 * f.N)) / (1 + ∑ i ∈ Finset.range (l + 1), ‖farCoeff l i‖ * (2 * R ^ i)) with hη'
  have hη'ge : l53EtaMin R w z η0 l ≤ η' := by
    unfold l53EtaMin
    rw [hη']
    change _ / l53Sum R l ≤ _ / l53Sum R l
    apply div_le_div_of_nonneg_right _ hSum.le
    have h1 : (0 : ℝ) < f.N := by exact_mod_cast hNpos
    have h2 : (f.N : ℝ) ≤ (l53Nmax R w z η0 l : ℕ) := by exact_mod_cast hNle
    exact div_le_div_of_nonneg_left hη0.le (by positivity) (by linarith)
  have hη'pos : 0 < η' := lt_of_lt_of_le hEmin hη'ge
  obtain ⟨-, -, -, hops⟩ := hbd η' rfl
  unfold NearLeaf.ops
  refine hops.trans (nearCostEnvelope_mono ?_)
  have hC : Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η'⌉₊ ≤
      Nat.clog 2 ⌈1 + 3 * (1 + (7 : ℝ) * (l + 1) * 2 ^ l) / l53EtaMin R w z η0 l⌉₊ := by
    apply Nat.clog_mono_right
    apply Nat.ceil_mono
    have h1 : (s : ℝ) * (l + 1) * 2 ^ l ≤ 7 * (l + 1) * 2 ^ l := by gcongr
    have h2 : 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η' ≤
        3 * (1 + (7 : ℝ) * (l + 1) * 2 ^ l) / l53EtaMin R w z η0 l := by
      apply div_le_div₀ (by positivity) (by linarith) hEmin hη'ge
    linarith
  unfold l53B l53Dn
  have h3 : (l + 1) * ((s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η'⌉₊) ≤
      (l + 1) * (8 * Nat.clog 2 ⌈1 + 3 * (1 + (7 : ℝ) * (l + 1) * 2 ^ l) / l53EtaMin R w z η0 l⌉₊) := by
    apply Nat.mul_le_mul_left
    calc (s + 1) * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η'⌉₊
        ≤ 8 * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * (l + 1) * 2 ^ l) / η'⌉₊ :=
          Nat.mul_le_mul_right _ (by omega)
      _ ≤ _ := Nat.mul_le_mul_left _ hC
  omega

theorem l53Ops_le (R t w z η0 : ℝ) (n l c : ℕ) (fl : List FarLeaf) (nl : Option NearLeaf)
    (hR0 : 0 ≤ R) (hwz : w ≤ z) (hη0 : 0 < η0)
    (hfl : ∀ f ∈ fl, FarLeafOK w z l η0 f ∧ f.n ≤ n)
    (hnl : ∀ f ∈ nl, NearLeafOK R η0 t w z l c f ∧ f.n ≤ 8 ∧ |t - (f.p : ℝ)| < 16)
    (hΛ : 0 ≤ (1 + farWeightSum l w z) / η0) :
    l53Ops l c fl nl ≤ (fl.length + 1) * nearCostEnvelope (l53B R w z η0 n l c) := by
  unfold l53Ops
  have h1 : (fl.map (FarLeaf.ops l c)).sum ≤ fl.length * nearCostEnvelope (l53B R w z η0 n l c) := by
    have := List.sum_le_card_nsmul (fl.map (FarLeaf.ops l c)) (nearCostEnvelope (l53B R w z η0 n l c)) (by
      intro x hx
      obtain ⟨f, hf, rfl⟩ := List.mem_map.1 hx
      exact far_ops_le R w z η0 n l c f (hfl f hf).1 (hfl f hf).2 hΛ)
    simpa using this
  have h2 : ((nl.map (NearLeaf.ops l c)).getD 0) ≤ nearCostEnvelope (l53B R w z η0 n l c) := by
    cases nl with
    | none => simp
    | some f =>
      simp only [Option.map_some, Option.getD_some]
      exact near_ops_le R t w z η0 n l c f hR0 hwz hη0 (hnl f rfl).1 (hnl f rfl).2.1 (hnl f rfl).2.2
  nlinarith

end ThreeTen
end DirichletDivisor
