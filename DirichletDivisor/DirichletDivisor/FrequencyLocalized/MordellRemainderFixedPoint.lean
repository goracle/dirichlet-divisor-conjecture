module

public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointInputs
public import DirichletDivisor.FrequencyLocalized.MordellRemainderRecursive

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point weighted remainder sum for the low-mode Mordell evaluator

The recursive coefficient table is the numerator side of the Taylor remainder
\[
  R_J=(-1)^K\sum_{j<J} c_j\,j!\,r^{-(j+1)}.
\]
This module supplies the next composition layer: rounded coefficient/weight
products and an exact fixed-point sum.  It first proves a generic two-input
product ledger, then instantiates the coefficient input with the actual
integer Gaussian/cosh constructors and the persistent table.

The weight stream is deliberately an explicit input here.  Its concrete
construction from the fixed-point reciprocal of the Mordell rate is the next
arithmetic subproblem; the theorem records exactly the error and norm
contracts that construction must provide.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Fixed-point sum of rounded products of coefficient and weight words. -/
def mordellRapproxWeightedSumFx
    (p Jr : ℕ) (cHat wHat : ℕ → GFx) : GFx :=
  GFx.sumFx (fun j => GFx.mulR p (cHat j) (wHat j)) Jr

/-- Error of the weighted fixed-point sum from coefficient and weight word errors.

Each summand pays one rounded multiplication, coefficient perturbation times
the exact weight bound, and weight perturbation times the decoded coefficient
bound (including its coefficient-input error).  Addition of the summands is
exact in GFx. -/
theorem mordellRapproxWeightedSumFx_error
    (p Jr : ℕ) (cHat wHat : ℕ → GFx) (c w : ℕ → ℂ)
    (δc δw Bc Bw : ℝ)
    (hδc : 0 ≤ δc) (hδw : 0 ≤ δw)
    (hBc : 0 ≤ Bc) (hBw : 0 ≤ Bw)
    (hc : ∀ j, j < Jr →
      ‖GFx.val p (cHat j) - c j‖ ≤ δc)
    (hw : ∀ j, j < Jr →
      ‖GFx.val p (wHat j) - w j‖ ≤ δw)
    (hcnorm : ∀ j, j < Jr → ‖c j‖ ≤ Bc)
    (hwnorm : ∀ j, j < Jr → ‖w j‖ ≤ Bw) :
    ‖GFx.val p (mordellRapproxWeightedSumFx p Jr cHat wHat) -
        ∑ j ∈ Finset.range Jr, c j * w j‖ ≤
      (Jr : ℝ) *
        (1 / 2 ^ p + δc * Bw + (Bc + δc) * δw) := by
  have hterm : ∀ j ∈ Finset.range Jr,
      ‖GFx.val p (GFx.mulR p (cHat j) (wHat j)) - c j * w j‖ ≤
        1 / 2 ^ p + δc * Bw + (Bc + δc) * δw := by
    intro j hj
    have hjlt : j < Jr := Finset.mem_range.mp hj
    let ch : ℂ := GFx.val p (cHat j)
    let wh : ℂ := GFx.val p (wHat j)
    have hce : ‖ch - c j‖ ≤ δc := by
      simpa [ch] using hc j hjlt
    have hwe : ‖wh - w j‖ ≤ δw := by
      simpa [wh] using hw j hjlt
    have hcn : ‖c j‖ ≤ Bc := hcnorm j hjlt
    have hwn : ‖w j‖ ≤ Bw := hwnorm j hjlt
    have hchn : ‖ch‖ ≤ Bc + δc := by
      calc
        ‖ch‖ = ‖c j + (ch - c j)‖ := by congr 1; ring
        _ ≤ ‖c j‖ + ‖ch - c j‖ := norm_add_le _ _
        _ ≤ Bc + δc := add_le_add hcn hce
    have hprod :
        ‖ch * wh - c j * w j‖ ≤
          δc * Bw + (Bc + δc) * δw := by
      have hsplit : ch * wh - c j * w j =
          (ch - c j) * w j + ch * (wh - w j) := by ring
      rw [hsplit]
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [norm_mul]
        exact mul_le_mul hce hwn (norm_nonneg _) hδc
      · rw [norm_mul]
        exact mul_le_mul hchn hwe (norm_nonneg _)
          (add_nonneg hBc hδc)
    have hmul := GFx.mulR_error p (cHat j) (wHat j)
    have hmul' :
        ‖GFx.val p (GFx.mulR p (cHat j) (wHat j)) - ch * wh‖ ≤
          1 / 2 ^ p := by
      simpa [ch, wh] using hmul
    calc
      ‖GFx.val p (GFx.mulR p (cHat j) (wHat j)) - c j * w j‖
          ≤ ‖GFx.val p (GFx.mulR p (cHat j) (wHat j)) - ch * wh‖ +
              ‖ch * wh - c j * w j‖ :=
            norm_sub_le_norm_sub_add_norm_sub _ _ _
      _ ≤ 1 / 2 ^ p + (δc * Bw + (Bc + δc) * δw) :=
          add_le_add hmul' hprod
      _ = 1 / 2 ^ p + δc * Bw + (Bc + δc) * δw := by ring
  rw [mordellRapproxWeightedSumFx, GFx.val_sumFx, ← Finset.sum_sub_distrib]
  calc
    ‖∑ j ∈ Finset.range Jr,
        (GFx.val p (GFx.mulR p (cHat j) (wHat j)) - c j * w j)‖
        ≤ ∑ j ∈ Finset.range Jr,
            ‖GFx.val p (GFx.mulR p (cHat j) (wHat j)) - c j * w j‖ :=
          norm_sum_le _ _
    _ ≤ ∑ _j ∈ Finset.range Jr,
          (1 / 2 ^ p + δc * Bw + (Bc + δc) * δw) :=
        Finset.sum_le_sum (fun j hj => hterm j hj)
    _ = (Jr : ℝ) *
          (1 / 2 ^ p + δc * Bw + (Bc + δc) * δw) := by
        simp
        ring

/-- The concrete coefficient-table error budget at cutoff N and table stage Jr. -/
noncomputable def mordellCoefFxConcreteErrorBudget
    (σ : ℝ) (p P N Jr sn sd : ℕ) : ℝ :=
  mordellCoefFxErrorBudget p
    (mordellGaussCoefInputErrorBound p P N sn sd)
    (mordellGaussCoefInputErrorBound p P N sn sd)
    (mordellHCoefInputErrorBound p P N)
    (mordellHCoefFiniteNormBound N)
    (mordellCoefRecFiniteNormBound σ N) Jr

/-- Nonnegativity of the concrete coefficient-table error budget. -/
theorem mordellCoefFxConcreteErrorBudget_nonneg
    (σ : ℝ) (p P N Jr sn sd : ℕ) (hσ : 0 ≤ σ) :
    0 ≤ mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd := by
  let δg := mordellGaussCoefInputErrorBound p P N sn sd
  let δh := mordellHCoefInputErrorBound p P N
  let Bh := mordellHCoefFiniteNormBound N
  let Bc := mordellCoefRecFiniteNormBound σ N
  have hδg : 0 ≤ δg := by
    dsimp [δg, mordellGaussCoefInputErrorBound]
    exact add_nonneg (by positivity)
      (mul_nonneg
        (mul_nonneg (Nat.cast_nonneg N)
          (pow_nonneg
            (le_trans (by norm_num) (mordellGaussianPiApproxBound_ge_one P sn sd)) N))
        (mordellGaussianPiApproxError_nonneg P sn sd))
  have hδh : 0 ≤ δh := by
    dsimp [δh, mordellHCoefInputErrorBound]
    exact add_nonneg (by positivity)
      (mul_nonneg
        (mul_nonneg (Nat.cast_nonneg N)
          (pow_nonneg
            (le_trans (by norm_num) (mordellPiApproxBound_ge_one P)) N))
        (mordellPiApproxError_nonneg P))
  have hBh : 0 ≤ Bh := by
    dsimp [Bh, mordellHCoefFiniteNormBound]
    positivity
  have hBc : 0 ≤ Bc := by
    dsimp [Bc, mordellCoefRecFiniteNormBound]
    positivity
  exact mordellCoefFxErrorBudget_nonneg p δg δg δh Bh Bc
    hδg hδg hδh hBh hBc Jr

/-- Fixed-point sum using the actual integer Gaussian/cosh input streams and
the persistent coefficient table at the requested Taylor cutoff. -/
noncomputable def mordellRapproxConcreteSumFx
    (p P Jr sn sd : ℕ) (wHat : ℕ → GFx) : GFx :=
  mordellRapproxWeightedSumFx p Jr
    (fun j => mordellCoefFxTable p
      (mordellGaussCoefInputFx p P sn sd)
      (mordellHCoefInputFx p P) Jr j)
    wHat

/-- Error of the concrete weighted remainder sum.  The coefficient-side
hypotheses are discharged by the integer input constructors and the
finite-cutoff persistent-table theorem; only the weight stream remains an
explicit implementation input. -/
theorem mordellRapproxConcreteSumFx_error
    (σ : ℝ) (p P N Jr sn sd : ℕ) (hsd : 0 < sd)
    (hσ : σ = (sn : ℝ) / sd) (hJr : Jr ≤ N)
    (wHat : ℕ → GFx) (w : ℕ → ℂ) (δw Bw : ℝ)
    (hδw : 0 ≤ δw) (hBw : 0 ≤ Bw)
    (hw : ∀ j, j < Jr →
      ‖GFx.val p (wHat j) - w j‖ ≤ δw)
    (hwnorm : ∀ j, j < Jr → ‖w j‖ ≤ Bw) :
    ‖GFx.val p
        (mordellRapproxConcreteSumFx p P Jr sn sd wHat) -
        ∑ j ∈ Finset.range Jr, mordellCoefRec σ j * w j‖ ≤
      (Jr : ℝ) *
        (1 / 2 ^ p +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd * Bw +
          (mordellCoefRecFiniteNormBound σ N +
            mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) * δw) := by
  let δg := mordellGaussCoefInputErrorBound p P N sn sd
  let δh := mordellHCoefInputErrorBound p P N
  let Bh := mordellHCoefFiniteNormBound N
  let Bc := mordellCoefRecFiniteNormBound σ N
  let δc := mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd
  have hσ0 : 0 ≤ σ := by
    rw [hσ]
    positivity
  have hδc : 0 ≤ δc := by
    exact mordellCoefFxConcreteErrorBudget_nonneg σ p P N Jr sn sd hσ0
  have hBc : 0 ≤ Bc := by
    dsimp [Bc, mordellCoefRecFiniteNormBound]
    positivity
  have htable := mordellCoefFxTable_error_concrete σ p P N sn sd hsd hσ
  have hcoeff : ∀ j, j < Jr →
      ‖GFx.val p
          (mordellCoefFxTable p
            (mordellGaussCoefInputFx p P sn sd)
            (mordellHCoefInputFx p P) Jr j) -
        mordellCoefRec σ j‖ ≤ δc := by
    intro j hj
    have h := htable Jr hJr j (by omega)
    simpa [δc, mordellCoefFxConcreteErrorBudget,
      δg, δh, Bh, Bc] using h
  have hcnorm : ∀ j, j < Jr → ‖mordellCoefRec σ j‖ ≤ Bc := by
    intro j hj
    exact mordellCoefRec_norm_le_finite σ hσ0 N j (by omega)
  simpa [mordellRapproxConcreteSumFx, δc, Bc,
    mordellCoefFxConcreteErrorBudget] using
    (mordellRapproxWeightedSumFx_error p Jr
      (fun j => mordellCoefFxTable p
        (mordellGaussCoefInputFx p P sn sd)
        (mordellHCoefInputFx p P) Jr j)
      wHat (mordellCoefRec σ) w
      δc δw Bc Bw hδc hδw hBc hBw
      hcoeff hw hcnorm hwnorm)

/-- The exact factorial/rate weight used by the recursive Taylor remainder. -/
noncomputable def mordellRapproxWeight (u : ℝ) (K j : ℕ) : ℂ :=
  ((j.factorial : ℂ) / (mordellRate (u + K)) ^ (j + 1))

/-- The actual recursive Taylor remainder, evaluated with the concrete
coefficient table and a supplied fixed-point factorial/rate weight stream.
The sign (-1)^K is exact and is applied after decoding the fixed-point sum. -/
theorem mordellRapproxRecursiveConcrete_error
    (σ u : ℝ) (p P N Jr sn sd K : ℕ) (hsd : 0 < sd)
    (hσ : σ = (sn : ℝ) / sd) (hJr : Jr ≤ N)
    (wHat : ℕ → GFx) (δw Bw : ℝ)
    (hδw : 0 ≤ δw) (hBw : 0 ≤ Bw)
    (hw : ∀ j, j < Jr →
      ‖GFx.val p (wHat j) - mordellRapproxWeight u K j‖ ≤ δw)
    (hwnorm : ∀ j, j < Jr → ‖mordellRapproxWeight u K j‖ ≤ Bw) :
    ‖(-1 : ℂ) ^ K *
        GFx.val p
          (mordellRapproxConcreteSumFx p P Jr sn sd wHat) -
        RapproxRecursive σ u K Jr‖ ≤
      (Jr : ℝ) *
        (1 / 2 ^ p +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd * Bw +
          (mordellCoefRecFiniteNormBound σ N +
            mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) * δw) := by
  have hsum := mordellRapproxConcreteSumFx_error
    σ p P N Jr sn sd hsd hσ hJr
    wHat (mordellRapproxWeight u K) δw Bw
    hδw hBw hw hwnorm
  have hR :
      RapproxRecursive σ u K Jr =
        (-1 : ℂ) ^ K *
          ∑ j ∈ Finset.range Jr,
            mordellCoefRec σ j * mordellRapproxWeight u K j := by
    simp [RapproxRecursive, mordellRapproxWeight]
  rw [hR]
  calc
    ‖(-1 : ℂ) ^ K *
        GFx.val p (mordellRapproxConcreteSumFx p P Jr sn sd wHat) -
        (-1 : ℂ) ^ K *
          ∑ j ∈ Finset.range Jr,
            mordellCoefRec σ j * mordellRapproxWeight u K j‖
        =
      ‖(-1 : ℂ) ^ K‖ *
        ‖GFx.val p (mordellRapproxConcreteSumFx p P Jr sn sd wHat) -
          ∑ j ∈ Finset.range Jr,
            mordellCoefRec σ j * mordellRapproxWeight u K j‖ := by
          rw [← mul_sub, norm_mul]
    _ = ‖GFx.val p (mordellRapproxConcreteSumFx p P Jr sn sd wHat) -
          ∑ j ∈ Finset.range Jr,
            mordellCoefRec σ j * mordellRapproxWeight u K j‖ := by
          simp
    _ ≤ _ := hsum

end ThreeTen
end DirichletDivisor
