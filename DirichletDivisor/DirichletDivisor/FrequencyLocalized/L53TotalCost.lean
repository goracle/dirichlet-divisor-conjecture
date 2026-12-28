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

/-- Piece-count bound for `|t - p| < 16`: independent of the accuracy. -/
noncomputable def l53Nb (w z : ℝ) : ℕ := ⌈Real.pi * 16 * (z - w)⌉₊ + 1

/-- Taylor-degree bound (`n ≤ 8`): logarithmic in `1/η0`. -/
noncomputable def l53Tb (R w z η0 : ℝ) (l : ℕ) : ℕ :=
  Nat.clog 2 ⌈4 * 8 * R ^ l * (z - w) / η0⌉₊ + 1

/-- Lower bound for the pole-evaluation target of every near leaf. -/
noncomputable def l53EtaMin (R w z η0 : ℝ) (l : ℕ) : ℝ :=
  (η0 / (2 * (l53Nb w z : ℝ) * Real.exp (2 * Real.pi * 16 * (1 + R)))) /
    nearC0 l (l53Tb R w z η0 l) R

noncomputable def l53Dn (R w z η0 : ℝ) (l : ℕ) : ℕ :=
  (l + l53Tb R w z η0 l) * (8 * Nat.clog 2
    ⌈1 + 3 * (1 + (7 : ℝ) * ((l + l53Tb R w z η0 l : ℕ) : ℝ) * 2 ^ (l + l53Tb R w z η0 l)) /
      l53EtaMin R w z η0 l⌉₊)

noncomputable def l53B (R w z η0 : ℝ) (n l c : ℕ) : ℕ :=
  l53Nb w z + l53Tb R w z η0 l + (l + l53Tb R w z η0 l) + l53Dn R w z η0 l + c +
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
    unfold l53B l53Nb l53Tb <;> omega

theorem nearC0_mono (l T T' : ℕ) (R : ℝ) (hR : 0 ≤ R) (h : T ≤ T') :
    nearC0 l T R ≤ nearC0 l T' R := by
  unfold nearC0
  have : ∑ i' ∈ range T, ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j) ≤
      ∑ i' ∈ range T', ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j) :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono h)
      (fun _ _ _ => Finset.sum_nonneg fun _ _ => by positivity)
  linarith

theorem near_ops_le (R t w z η0 : ℝ) (n l c : ℕ) (f : NearLeaf) (hR0 : 0 ≤ R) (hwz : w ≤ z)
    (hη0 : 0 < η0) (hf : NearLeafOK R η0 t w z l c f) (hfn : f.n ≤ 8) (hτ : |t - (f.p : ℝ)| < 16) :
    f.ops l c ≤ nearCostEnvelope (l53B R w z η0 n l c) := by
  obtain ⟨s, hs, hs1, hN, hT, hK, hsK, hbd⟩ := hf
  have hs7 : s ≤ 7 := by omega
  have hs7R : ((s : ℕ) : ℝ) ≤ 7 := by exact_mod_cast hs7
  have hs1R : ((s + 1 : ℕ) : ℝ) ≤ 8 := by push_cast; linarith
  have hzw : 0 ≤ z - w := by linarith
  have hπ := Real.pi_pos
  have hτ0 := abs_nonneg (t - (f.p : ℝ))
  have hNle : f.N ≤ l53Nb w z := by
    rw [hN, nearNT, l53Nb]
    have : ⌈Real.pi * |t - (f.p : ℝ)| * (z - w)⌉₊ ≤ ⌈Real.pi * 16 * (z - w)⌉₊ := by
      apply Nat.ceil_mono; gcongr
    omega
  have hTle : f.T ≤ l53Tb R w z η0 l := by
    rw [hT, nearTT, l53Tb]
    have : Nat.clog 2 ⌈4 * ((s + 1 : ℕ) : ℝ) * R ^ l * (z - w) / η0⌉₊ ≤
        Nat.clog 2 ⌈4 * 8 * R ^ l * (z - w) / η0⌉₊ := by
      apply Nat.clog_mono_right
      apply Nat.ceil_mono
      gcongr
    omega
  have hNpos : 0 < f.N := by rw [hN, nearNT]; omega
  have hNbpos : (0 : ℝ) < (l53Nb w z : ℝ) := by unfold l53Nb; positivity
  have hTpos : 1 ≤ f.T := by rw [hT, nearTT]; omega
  have hexp : Real.exp (2 * Real.pi * |t - (f.p : ℝ)| * (1 + R)) ≤
      Real.exp (2 * Real.pi * 16 * (1 + R)) := by
    apply Real.exp_le_exp.2
    have : |t - (f.p : ℝ)| ≤ 16 := hτ.le
    gcongr
  have hC0 := nearC0_mono l f.T (l53Tb R w z η0 l) R hR0 hTle
  have hC01 := nearC0_pos l f.T R hR0
  have hη'pos := nearEta3_pos s l R (t - (f.p : ℝ)) w z η0 hR0 hη0
  have hEmin : 0 < l53EtaMin R w z η0 l := by
    unfold l53EtaMin
    have := nearC0_pos l (l53Tb R w z η0 l) R hR0
    positivity
  have hη'ge : l53EtaMin R w z η0 l ≤ nearEta3 s l R (t - (f.p : ℝ)) w z η0 := by
    unfold l53EtaMin nearEta3
    rw [← hN, ← hT]
    have h1 : (0 : ℝ) < f.N := by exact_mod_cast hNpos
    have h2 : (f.N : ℝ) ≤ l53Nb w z := by exact_mod_cast hNle
    have h3 : (0 : ℝ) < Real.exp (2 * Real.pi * |t - (f.p : ℝ)| * (1 + R)) := Real.exp_pos _
    have h4 : 2 * (f.N : ℝ) * Real.exp (2 * Real.pi * |t - (f.p : ℝ)| * (1 + R)) ≤
        2 * (l53Nb w z : ℝ) * Real.exp (2 * Real.pi * 16 * (1 + R)) := by
      gcongr
    have h5 : η0 / (2 * (l53Nb w z : ℝ) * Real.exp (2 * Real.pi * 16 * (1 + R))) ≤
        η0 / (2 * (f.N : ℝ) * Real.exp (2 * Real.pi * |t - (f.p : ℝ)| * (1 + R))) :=
      div_le_div_of_nonneg_left hη0.le (by positivity) h4
    calc _ ≤ η0 / (2 * (f.N : ℝ) * Real.exp (2 * Real.pi * |t - (f.p : ℝ)| * (1 + R))) /
          nearC0 l (l53Tb R w z η0 l) R := by
          apply div_le_div_of_nonneg_right h5 (by linarith)
      _ ≤ _ := by
          apply div_le_div_of_nonneg_left (by positivity) (by linarith) hC0
  obtain ⟨-, -, -, hops⟩ := hbd _ rfl
  unfold NearLeaf.ops
  refine hops.trans (nearCostEnvelope_mono ?_)
  have hC : Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * ((l + f.T - 1 : ℕ) + 1) * 2 ^ (l + f.T - 1)) /
      nearEta3 s l R (t - (f.p : ℝ)) w z η0⌉₊ ≤
      Nat.clog 2 ⌈1 + 3 * (1 + (7 : ℝ) * ((l + l53Tb R w z η0 l : ℕ) : ℝ) *
        2 ^ (l + l53Tb R w z η0 l)) / l53EtaMin R w z η0 l⌉₊ := by
    apply Nat.clog_mono_right
    apply Nat.ceil_mono
    have h1 : (s : ℝ) * (((l + f.T - 1 : ℕ) : ℝ) + 1) * 2 ^ (l + f.T - 1) ≤
        7 * ((l + l53Tb R w z η0 l : ℕ) : ℝ) * 2 ^ (l + l53Tb R w z η0 l) := by
      have e1 : ((l + f.T - 1 : ℕ) : ℝ) + 1 ≤ ((l + l53Tb R w z η0 l : ℕ) : ℝ) := by
        have : l + f.T - 1 + 1 ≤ l + l53Tb R w z η0 l := by omega
        exact_mod_cast this
      have e2 : (2 : ℝ) ^ (l + f.T - 1) ≤ 2 ^ (l + l53Tb R w z η0 l) :=
        pow_le_pow_right₀ (by norm_num) (by omega)
      gcongr
    have h2 : 3 * (1 + (s : ℝ) * (((l + f.T - 1 : ℕ) : ℝ) + 1) * 2 ^ (l + f.T - 1)) /
        nearEta3 s l R (t - (f.p : ℝ)) w z η0 ≤
        3 * (1 + (7 : ℝ) * ((l + l53Tb R w z η0 l : ℕ) : ℝ) * 2 ^ (l + l53Tb R w z η0 l)) /
          l53EtaMin R w z η0 l := by
      apply div_le_div₀ (by positivity) (by linarith) hEmin hη'ge
    linarith
  unfold l53B l53Dn
  have h3 : (l + f.T - 1 + 1) * ((s + 1) * Nat.clog 2
      ⌈1 + 3 * (1 + (s : ℝ) * ((l + f.T - 1 : ℕ) + 1) * 2 ^ (l + f.T - 1)) /
        nearEta3 s l R (t - (f.p : ℝ)) w z η0⌉₊) ≤
      (l + l53Tb R w z η0 l) * (8 * Nat.clog 2
        ⌈1 + 3 * (1 + (7 : ℝ) * ((l + l53Tb R w z η0 l : ℕ) : ℝ) *
          2 ^ (l + l53Tb R w z η0 l)) / l53EtaMin R w z η0 l⌉₊) := by
    apply Nat.mul_le_mul (by omega)
    calc _ ≤ 8 * Nat.clog 2 ⌈1 + 3 * (1 + (s : ℝ) * ((l + f.T - 1 : ℕ) + 1) *
          2 ^ (l + f.T - 1)) / nearEta3 s l R (t - (f.p : ℝ)) w z η0⌉₊ :=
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
