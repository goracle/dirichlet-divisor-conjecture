import DirichletDivisor.FrequencyLocalized.ExpSumSchedule
import DirichletDivisor.FrequencyLocalized.CubicTableEvaluator

/-!
# WP9(b'): the degree-`S` table evaluator (accuracy), ordinary Hiary §4.4 table

Grid: the linear coefficient on `2^{-T}`, the coefficients of degrees `2..S` on `1/(8 S N^s)`,
`8 S N ≤ 2^T`.  Offsets then satisfy `|δ_s| N^s ≤ 1/(16 S)`, so `S π (1/(8S)) ≤ 1/2`.
-/

open Finset Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- Grid cell width of the degree-`s` coefficient. -/
noncomputable def gridW (N T S s : ℕ) : ℝ :=
  if s = 1 then 1 / ((2 ^ T : ℕ) : ℝ) else 1 / (8 * (S : ℝ) * (N : ℝ) ^ s)

/-- Integer numerators of the grid polynomial in degrees `≥ 2` over the common denominator. -/
def gridAS (N S : ℕ) (m : ℕ → ℤ) : ℕ → ℤ := fun i =>
  if 2 ≤ i ∧ i ≤ S then m i * (N : ℤ) ^ (S - i) else 0

/-- Common denominator `8 S N^S`. -/
def gridBS (N S : ℕ) : ℤ := 8 * (S : ℤ) * (N : ℤ) ^ S

/-- The offset `β_s − m_s w_s`. -/
noncomputable def gridDelta (N T S : ℕ) (β : ℕ → ℝ) (m : ℕ → ℤ) : ℕ → ℝ :=
  fun s => β s - (m s : ℝ) * gridW N T S s

theorem gridPhaseS_eval (N T S : ℕ) (hN : 1 ≤ N) (hS : 1 ≤ S) (β : ℕ → ℝ) (m : ℕ → ℤ) (k : ℕ) :
    ((Polynomial.C ((m 1 : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
        polyPhasePoly (gridAS N S m) S (gridBS N S)) +
      phasePoly S (gridDelta N T S β m)).eval (k : ℝ) =
      (phasePoly S β).eval (k : ℝ) := by
  have hN0 : (N : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have hS0 : (S : ℝ) ≠ 0 := by
    have : (1 : ℝ) ≤ S := by exact_mod_cast hS
    linarith
  have hT0 : ((2 ^ T : ℕ) : ℝ) ≠ 0 := by positivity
  rw [Polynomial.eval_add, Polynomial.eval_add, polyPhasePoly_eval, phasePoly_eval, phasePoly_eval]
  unfold polyPhaseReal polyPhaseNumer
  simp only [Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  -- the integer-grid sum over range (S+1) equals the sum over degrees 2..S
  have hgrid : ((∑ i ∈ Finset.range (S + 1), gridAS N S m i * (k : ℤ) ^ i : ℤ) : ℝ) / (gridBS N S : ℝ) =
      ∑ i ∈ Finset.Icc 2 S, (m i : ℝ) * gridW N T S i * (k : ℝ) ^ i := by
    push_cast
    rw [Finset.sum_div]
    have hsub : Finset.Icc 2 S ⊆ Finset.range (S + 1) := fun x hx => by
      rw [Finset.mem_Icc] at hx; rw [Finset.mem_range]; omega
    rw [← Finset.sum_subset hsub (fun x hx hx' => by
      have : ¬ (2 ≤ x ∧ x ≤ S) := fun h => hx' (Finset.mem_Icc.2 h)
      simp [gridAS, this])]
    refine Finset.sum_congr rfl fun i hi => ?_
    have hi' := Finset.mem_Icc.1 hi
    have hne : i ≠ 1 := by omega
    simp only [gridAS, gridBS, gridW, hne, if_false, hi'.1, hi'.2, and_self, if_true]
    have hSi : (N : ℝ) ^ S = (N : ℝ) ^ (S - i) * (N : ℝ) ^ i := by
      rw [← pow_add]; congr 1; omega
    push_cast
    rw [hSi]
    field_simp
  have hsplit : ∑ i ∈ Finset.Icc 1 S, (m i : ℝ) * gridW N T S i * (k : ℝ) ^ i =
      (m 1 : ℝ) * gridW N T S 1 * (k : ℝ) + ∑ i ∈ Finset.Icc 2 S, (m i : ℝ) * gridW N T S i * (k : ℝ) ^ i := by
    have : Finset.Icc 1 S = insert 1 (Finset.Icc 2 S) := by
      ext x; simp only [Finset.mem_Icc, Finset.mem_insert]; omega
    rw [this, Finset.sum_insert (by simp)]
    simp
  have hw1 : gridW N T S 1 = 1 / ((2 ^ T : ℕ) : ℝ) := by simp [gridW]
  have hdelta : ∑ i ∈ Finset.Icc 1 S, gridDelta N T S β m i * (k : ℝ) ^ i =
      ∑ i ∈ Finset.Icc 1 S, β i * (k : ℝ) ^ i -
        ∑ i ∈ Finset.Icc 1 S, (m i : ℝ) * gridW N T S i * (k : ℝ) ^ i := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold gridDelta; ring
  have hcast : ((m 1 : ℝ) / ((2 ^ T : ℕ) : ℝ)) * (k : ℝ) = (m 1 : ℝ) * gridW N T S 1 * (k : ℝ) := by
    rw [hw1]; ring
  rw [hgrid, hdelta, hcast, hsplit]
  ring

theorem gridW_pos (N T S s : ℕ) (hN : 1 ≤ N) (hS : 1 ≤ S) : 0 < gridW N T S s := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hS' : (0 : ℝ) < S := by exact_mod_cast hS
  unfold gridW; split_ifs <;> positivity

/-- **Degree-`S` table evaluator accuracy** (ordinary §4.4 table). For every target `τ` there are a
Taylor order `D` and precision threshold `q₀` such that for every `q ≥ q₀` and every `β` in the box
`|β_s| ≤ B_s` there is a grid index vector `m` (with the stated ranges) whose fixed-point query is
within `τ` of `Σ_{k<N} k^l e(Σ_s β_s k^s)`. -/
theorem polyTable_evaluator_accuracy (l N T S : ℕ) (hN : 1 ≤ N) (hS : 1 ≤ S)
    (hT : 8 * S * N ≤ 2 ^ T) (τ : ℝ) (hτ : 0 < τ) :
    ∃ D q₀ : ℕ, D = Nat.clog 2 ⌈4 * (N : ℝ) ^ (l + 1) / τ⌉₊ ∧ ∀ q : ℕ, q₀ ≤ q → ∀ (β B : ℕ → ℝ), (∀ s ∈ Finset.Icc 1 S, |β s| ≤ B s) →
      ∃ m : ℕ → ℤ, (∀ s ∈ Finset.Icc 1 S, |m s| ≤ ((⌈B s / gridW N T S s + 1 / 2⌉₊ : ℕ) : ℤ)) ∧
        ‖polyQueryApprox D S (gridDelta N T S β m)
            (fun r => gfxEv (q + 2) (fxEvalMX (fftMachinePairs T (q + 2) (twiddleWord q q T))
              (phaseInputFx q q (l + r) N (2 ^ T) (gridAS N S m) S (gridBS N S)))
                (-(m 1 : ZMod (2 ^ T)))) -
          polyExpSum N l (phasePoly S β)‖ ≤ τ := by
  have hNR : N ≤ 2 ^ T := le_trans (by nlinarith) hT
  obtain ⟨D, q₀, hDd, hsch⟩ := polyTable_precision_schedule l N T S hN hNR τ hτ
  refine ⟨D, q₀, hDd, fun q hq β B hβ => ?_⟩
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hS' : (1 : ℝ) ≤ S := by exact_mod_cast hS
  have hex : ∀ s : ℕ, ∃ m : ℤ, s ∈ Finset.Icc 1 S →
      |m| ≤ ((⌈B s / gridW N T S s + 1 / 2⌉₊ : ℕ) : ℤ) ∧ |β s - (m : ℝ) * gridW N T S s| ≤ gridW N T S s / 2 := by
    intro s
    by_cases hs : s ∈ Finset.Icc 1 S
    · obtain ⟨m, h1, h2⟩ := exists_grid_round (gridW N T S s) (B s) (β s) (gridW_pos N T S s hN hS) (hβ s hs)
      exact ⟨m, fun _ => ⟨h1, h2⟩⟩
    · exact ⟨0, fun h' => absurd h' hs⟩
  choose m hm using hex
  refine ⟨m, fun s hs => (hm s hs).1, ?_⟩
  have hb : (0 : ℤ) < gridBS N S := by
    unfold gridBS
    have : (0 : ℤ) < N := by exact_mod_cast hN
    have : (0 : ℤ) < S := by exact_mod_cast hS
    positivity
  have hδ : ∀ i ∈ Finset.Icc 1 S, |gridDelta N T S β m i| * (N : ℝ) ^ i ≤ (1 / (8 * (S : ℝ))) / 2 := by
    intro i hi
    have h1 := (hm i hi).2
    have hNi : (0 : ℝ) < (N : ℝ) ^ i := by positivity
    unfold gridDelta
    refine (mul_le_mul_of_nonneg_right h1 hNi.le).trans ?_
    unfold gridW
    split_ifs with h1i
    · subst h1i
      have hX0 : (0 : ℝ) < ((2 ^ T : ℕ) : ℝ) := by positivity
      have hTr : (8 : ℝ) * S * N ≤ ((2 ^ T : ℕ) : ℝ) := by exact_mod_cast hT
      rw [pow_one, show (1 / ((2 ^ T : ℕ) : ℝ)) / 2 * (N : ℝ) = (N : ℝ) / (2 * ((2 ^ T : ℕ) : ℝ)) by
        field_simp, show (1 / (8 * (S : ℝ))) / 2 = 1 / (16 * (S : ℝ)) by field_simp; ring,
        div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    · apply le_of_eq
      field_simp
  have hs : (S : ℝ) * Real.pi * (1 / (8 * (S : ℝ))) ≤ 1 / 2 := by
    have : (S : ℝ) * Real.pi * (1 / (8 * (S : ℝ))) = Real.pi / 8 := by field_simp
    rw [this]; nlinarith [Real.pi_lt_d2]
  have hmain := hsch q hq (gridAS N S m) S (gridBS N S) hb (m 1) (1 / (8 * (S : ℝ)))
    (gridDelta N T S β m) hs hδ
  have hpoly : polyExpSum N l
      ((Polynomial.C ((m 1 : ℝ) / ((2 ^ T : ℕ) : ℝ)) * Polynomial.X +
        polyPhasePoly (gridAS N S m) S (gridBS N S)) + phasePoly S (gridDelta N T S β m)) =
      polyExpSum N l (phasePoly S β) :=
    polyExpSum_congr_eval N l _ _ fun k _ => gridPhaseS_eval N T S hN hS β m k
  rw [← hpoly]
  exact hmain

end ThreeTen
end DirichletDivisor
