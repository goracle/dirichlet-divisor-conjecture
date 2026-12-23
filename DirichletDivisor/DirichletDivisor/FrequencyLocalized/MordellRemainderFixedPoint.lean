module

public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointInputs
public import DirichletDivisor.FrequencyLocalized.MordellRemainderRecursive
public import DirichletDivisor.FrequencyLocalized.FixedPointWatsonInputs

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

The weighted-sum theorem retains a generic stream contract, and this
module also constructs each factorial/rate word from the rational
reciprocal-rate program. Repeated rounded products build the reciprocal
power, the factorial is encoded exactly, and a per-index error bound is
proved. Finite sums of those per-index envelopes give uniform error and norm
bounds over the truncation range, discharging the stream contract in the
fully concrete theorem for the recursive Taylor remainder.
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


/-! ### Concrete factorial / reciprocal-rate words -/

/-- The exact fixed-point word for one. -/
def mordellGFxOne (p : ℕ) : GFx := ⟨(2 : ℤ) ^ p, 0⟩

theorem mordellGFxOne_val (p : ℕ) :
    GFx.val p (mordellGFxOne p) = 1 := by
  apply Complex.ext
  · simp [GFx.val, mordellGFxOne]
  · simp [GFx.val, mordellGFxOne]

/-- Repeated rounded multiplication of a fixed-point approximation to a number. -/
def mordellRateInvPowFx (p : ℕ) (a : GFx) : ℕ → GFx
  | 0 => mordellGFxOne p
  | n + 1 => GFx.mulR p (mordellRateInvPowFx p a n) a

/-- Error ledger for the repeated-product word.  If the input word approximates
r with error δ and ‖r‖≤R, then each new rounded multiplication costs 2^{-p}.
The envelope M=max(1,R+δ) controls both the exact and decoded factors. -/
theorem mordellRateInvPowFx_error
    (p : ℕ) (a : GFx) (r : ℂ) (δ R : ℝ)
    (hδ : 0 ≤ δ)
    (ha : ‖GFx.val p a - r‖ ≤ δ)
    (hr : ‖r‖ ≤ R) :
    ∀ n : ℕ,
      ‖GFx.val p (mordellRateInvPowFx p a n) - r ^ n‖ ≤
        (n : ℝ) * (δ + 1 / 2 ^ p) *
          (max 1 (R + δ)) ^ n := by
  let M : ℝ := max 1 (R + δ)
  have hM1 : 1 ≤ M := by
    dsimp [M]
    exact le_max_left _ _
  have hMR : R + δ ≤ M := by
    dsimp [M]
    exact le_max_right _ _
  have hM0 : 0 ≤ M := le_trans (by norm_num) hM1
  have hε : 0 ≤ (1 / 2 ^ p : ℝ) := by positivity
  have hone : GFx.val p (mordellRateInvPowFx p a 0) = 1 := by
    exact mordellGFxOne_val p
  intro n
  induction n with
  | zero =>
      rw [hone]
      simp
  | succ n ih =>
      change
        ‖GFx.val p (GFx.mulR p (mordellRateInvPowFx p a n) a) -
            r ^ (n + 1)‖ ≤
          ((n + 1 : ℕ) : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1)
      have hrpowSucc : r ^ (n + 1) = r ^ n * r := by rw [pow_succ]
      rw [hrpowSucc]
      let x : ℂ := GFx.val p (mordellRateInvPowFx p a n)
      let y : ℂ := GFx.val p a
      have hye : ‖y - r‖ ≤ δ := by
        simpa [y] using ha
      have hyn : ‖y‖ ≤ M := by
        calc
          ‖y‖ = ‖r + (y - r)‖ := by congr 1; ring
          _ ≤ ‖r‖ + ‖y - r‖ := norm_add_le _ _
          _ ≤ R + δ := add_le_add hr hye
          _ ≤ M := hMR
      have hrM : ‖r‖ ≤ M :=
        le_trans hr (le_trans (le_add_of_nonneg_right hδ) hMR)
      have hrpow : ‖r ^ n‖ ≤ M ^ n := by
        rw [norm_pow]
        exact pow_le_pow_left₀ (norm_nonneg _) hrM n
      have hih : ‖x - r ^ n‖ ≤
          (n : ℝ) * (δ + 1 / 2 ^ p) * M ^ n := by
        simpa [x, M] using ih
      have hsplit : x * y - r ^ n * r =
          (x - r ^ n) * y + r ^ n * (y - r) := by ring
      have hih0 : 0 ≤ (n : ℝ) * (δ + 1 / 2 ^ p) * M ^ n := by positivity
      have hMpow0 : 0 ≤ M ^ n := pow_nonneg hM0 n
      have hprod : ‖x * y - r ^ n * r‖ ≤
          (n : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1) +
            M ^ n * δ := by
        rw [hsplit]
        calc
          ‖(x - r ^ n) * y + r ^ n * (y - r)‖
              ≤ ‖(x - r ^ n) * y‖ + ‖r ^ n * (y - r)‖ :=
                norm_add_le _ _
          _ = ‖x - r ^ n‖ * ‖y‖ + ‖r ^ n‖ * ‖y - r‖ := by
                rw [norm_mul, norm_mul]
          _ ≤ ((n : ℝ) * (δ + 1 / 2 ^ p) * M ^ n) * M +
                M ^ n * δ := by
                exact add_le_add
                  (mul_le_mul hih hyn (norm_nonneg _) hih0)
                  (mul_le_mul hrpow hye (norm_nonneg _) hMpow0)
          _ = (n : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1) +
                M ^ n * δ := by
                rw [pow_succ]
                ring
      have hround := GFx.mulR_error p (mordellRateInvPowFx p a n) a
      have hround' :
          ‖GFx.val p (GFx.mulR p (mordellRateInvPowFx p a n) a) -
              x * y‖ ≤ 1 / 2 ^ p := by
        simpa [x, y] using hround
      have hpow1 : 1 ≤ M ^ (n + 1) := one_le_pow₀ hM1
      have hpowle : M ^ n ≤ M ^ (n + 1) := by
        rw [pow_succ]
        calc
          M ^ n = M ^ n * 1 := by ring
          _ ≤ M ^ n * M := mul_le_mul_of_nonneg_left hM1 (by positivity)
      have hextra :
          1 / 2 ^ p + M ^ n * δ ≤ (δ + 1 / 2 ^ p) * M ^ (n + 1) := by
        calc
          1 / 2 ^ p + M ^ n * δ
              ≤ (1 / 2 ^ p) * M ^ (n + 1) + δ * M ^ (n + 1) :=
                add_le_add
                  (le_mul_of_one_le_right hε hpow1)
                  (by rw [mul_comm δ]; exact mul_le_mul_of_nonneg_right hpowle hδ)
          _ = (δ + 1 / 2 ^ p) * M ^ (n + 1) := by ring
      calc
        ‖GFx.val p (GFx.mulR p (mordellRateInvPowFx p a n) a) -
            r ^ n * r‖
            ≤ ‖GFx.val p (GFx.mulR p (mordellRateInvPowFx p a n) a) -
                x * y‖ + ‖x * y - r ^ n * r‖ :=
              norm_sub_le_norm_sub_add_norm_sub _ _ _
        _ ≤ 1 / 2 ^ p +
              ((n : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1) +
                M ^ n * δ) := add_le_add hround' hprod
        _ = (n : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1) +
              (1 / 2 ^ p + M ^ n * δ) := by ring
        _ ≤ (n : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1) +
              (δ + 1 / 2 ^ p) * M ^ (n + 1) :=
              add_le_add le_rfl hextra
        _ = ((n + 1 : ℕ) : ℝ) * (δ + 1 / 2 ^ p) * M ^ (n + 1) := by
              push_cast
              ring

/-- An exact scale-p word for the factorial. -/
def mordellFactorialWord (p j : ℕ) : GFx :=
  ⟨(j.factorial : ℤ) * (2 : ℤ) ^ p, 0⟩

theorem mordellFactorialWord_val (p j : ℕ) :
    GFx.val p (mordellFactorialWord p j) = (j.factorial : ℂ) := by
  apply Complex.ext
  · simp [GFx.val, mordellFactorialWord]
  · simp [GFx.val, mordellFactorialWord]

/-- Multiply the (j+1)-st reciprocal-rate power by the exact factorial word. -/
def mordellFactorialRateWeightFx (p : ℕ) (rateInv : GFx) (j : ℕ) : GFx :=
  GFx.mulR p (mordellFactorialWord p j)
    (mordellRateInvPowFx p rateInv (j + 1))

/-- Error of the factorialized reciprocal-rate word, with the power-growth
factor kept explicit rather than hidden in an asymptotic constant. -/
theorem mordellFactorialRateWeightFx_error
    (p : ℕ) (rateInv : GFx) (j : ℕ) (r : ℂ) (δ R : ℝ)
    (hδ : 0 ≤ δ)
    (hrate : ‖GFx.val p rateInv - r‖ ≤ δ)
    (hrnorm : ‖r‖ ≤ R) :
    ‖GFx.val p (mordellFactorialRateWeightFx p rateInv j) -
        (j.factorial : ℂ) * r ^ (j + 1)‖ ≤
      1 / 2 ^ p + (j.factorial : ℝ) *
        ((j + 1 : ℝ) * (δ + 1 / 2 ^ p) *
          (max 1 (R + δ)) ^ (j + 1)) := by
  let f : GFx := mordellFactorialWord p j
  let w : GFx := mordellRateInvPowFx p rateInv (j + 1)
  have hpow := mordellRateInvPowFx_error p rateInv r δ R
    hδ hrate hrnorm (j + 1)
  have hround := GFx.mulR_error p f w
  have hround' :
      ‖GFx.val p (GFx.mulR p f w) -
          GFx.val p f * GFx.val p w‖ ≤ 1 / 2 ^ p := by
    simpa using hround
  have hfac : GFx.val p f = (j.factorial : ℂ) := by
    exact mordellFactorialWord_val p j
  have hroundFac :
      ‖GFx.val p (GFx.mulR p f w) -
          (j.factorial : ℂ) * GFx.val p w‖ ≤ 1 / 2 ^ p := by
    rw [← hfac]
    exact hround'
  have hsplit :
      GFx.val p (GFx.mulR p f w) -
          (j.factorial : ℂ) * r ^ (j + 1) =
        (GFx.val p (GFx.mulR p f w) - GFx.val p f * GFx.val p w) +
          GFx.val p f * (GFx.val p w - r ^ (j + 1)) := by
    rw [hfac]
    ring
  have hdef : mordellFactorialRateWeightFx p rateInv j = GFx.mulR p f w := rfl
  rw [hdef, hsplit]
  calc
    ‖(GFx.val p (GFx.mulR p f w) - GFx.val p f * GFx.val p w) +
        GFx.val p f * (GFx.val p w - r ^ (j + 1))‖
        ≤ ‖GFx.val p (GFx.mulR p f w) - GFx.val p f * GFx.val p w‖ +
            ‖GFx.val p f * (GFx.val p w - r ^ (j + 1))‖ := norm_add_le _ _
    _ ≤ 1 / 2 ^ p + (j.factorial : ℝ) *
          ((j + 1 : ℝ) * (δ + 1 / 2 ^ p) *
            (max 1 (R + δ)) ^ (j + 1)) := by
          rw [norm_mul, hfac]
          have hfactnorm : ‖(j.factorial : ℂ)‖ = (j.factorial : ℝ) := by simp
          rw [hfactnorm]
          have hpow' : ‖GFx.val p w - r ^ (j + 1)‖ ≤
              ((j : ℝ) + 1) * (δ + 1 / 2 ^ p) * max 1 (R + δ) ^ (j + 1) := by
            push_cast at hpow
            exact hpow
          exact add_le_add hroundFac
            (mul_le_mul_of_nonneg_left hpow' (by positivity))

/-- Convert the original quotient form of the remainder weight to a
factorial times a reciprocal-rate power. -/
theorem mordellRapproxWeight_eq_inv_pow (u : ℝ) (K j : ℕ) :
    mordellRapproxWeight u K j =
      (j.factorial : ℂ) * (mordellRate (u + K))⁻¹ ^ (j + 1) := by
  unfold mordellRapproxWeight
  rw [div_eq_mul_inv, inv_pow]

/-- Error promised by the rational fixed-point reciprocal-rate constructor,
propagated through the factorial and the (j+1)-st power. -/
noncomputable def mordellRateInvFxErrorBound
    (p P Q : ℕ) (v : ℝ) : ℝ :=
  2 * (1 / 2 ^ (p + 1) +
    (4 * (1 / 2 ^ Q) +
      3 / 2 * (20 * ((P : ℝ) + 1) / 2 ^ P)) / (24 * v))

/-- Uniform name for the per-index factorial/rate word error envelope. -/
noncomputable def mordellRapproxWeightFxErrorBound
    (p P Q j : ℕ) (v : ℝ) : ℝ :=
  1 / 2 ^ p + (j.factorial : ℝ) *
    ((j + 1 : ℝ) *
      (mordellRateInvFxErrorBound p P Q v + 1 / 2 ^ p) *
      (max 1 (1 / (6 * v) + mordellRateInvFxErrorBound p P Q v)) ^ (j + 1))

/-- Concrete integer program for the factorial/rate weight, with v represented
as the positive rational vn/vd. -/
def mordellRapproxWeightFxRat
    (p P Q : ℕ) (vn : ℤ) (vd j : ℕ) : GFx :=
  mordellFactorialRateWeightFx p (ratInvFx p P Q vn vd) j

/-- The rational input constructor now supplies the complete weight word and
its explicit error bound against the analytic remainder weight.  The only
parameters are the rational representation v=vn/vd and P≥10. -/
theorem mordellRapproxWeightFxRat_error
    (p P Q K : ℕ) (vn : ℤ) (vd : ℕ) (u : ℝ)
    (hP : 10 ≤ P) (hvn : 0 < vn) (hvd : 0 < vd)
    (hv : u + K = (vn : ℝ) / vd) (j : ℕ) :
    ‖GFx.val p (mordellRapproxWeightFxRat p P Q vn vd j) -
        mordellRapproxWeight u K j‖ ≤
      mordellRapproxWeightFxErrorBound p P Q j (u + K) := by
  let v : ℝ := u + K
  let δ : ℝ := mordellRateInvFxErrorBound p P Q v
  let R : ℝ := 1 / (6 * v)
  have hvpos : 0 < v := by
    dsimp [v]
    rw [hv]
    positivity
  have hδ : 0 ≤ δ := by
    dsimp [δ, mordellRateInvFxErrorBound]
    positivity
  have hrate := ratInvFx_error p P Q hP vn vd hvn hvd v (by
    first
      | (dsimp [v]; done)
      | (dsimp [v]; exact hv))
  have hnorm := norm_rate_inv_le v hvpos
  have hweight :
      mordellRapproxWeight u K j =
        (j.factorial : ℂ) * (mordellRate v)⁻¹ ^ (j + 1) := by
    rw [mordellRapproxWeight_eq_inv_pow]
    all_goals simp [v]
  have hbound := mordellFactorialRateWeightFx_error
    p (ratInvFx p P Q vn vd) j (mordellRate v)⁻¹ δ R
    hδ (by
      simpa [δ, mordellRateInvFxErrorBound] using hrate) (by
      simpa [R] using hnorm)
  rw [mordellRapproxWeightFxRat, hweight]
  simpa [mordellRapproxWeightFxErrorBound, δ, R, v,
    mordellRateInvFxErrorBound] using hbound



/-! ### Uniform finite-cutoff bounds and the fully concrete remainder -/

/-- The per-index reciprocal-rate weight error, summed over the actual finite
Taylor range.  This sum is a deliberately simple uniform envelope: it avoids
an additional factorial-monotonicity argument and is directly computable. -/
noncomputable def mordellRapproxWeightFxRatErrorSum
    (p P Q Jr : ℕ) (u : ℝ) (K : ℕ) : ℝ :=
  ∑ j ∈ Finset.range Jr,
    mordellRapproxWeightFxErrorBound p P Q j (u + K)

/-- Exact norm envelope for one analytic factorial/rate weight, using
the bound ‖rate⁻¹‖ ≤ 1/(6v). -/
noncomputable def mordellRapproxWeightNormBound (u : ℝ) (K j : ℕ) : ℝ :=
  (j.factorial : ℝ) * (1 / (6 * (u + K))) ^ (j + 1)

/-- Uniform norm envelope summed over the finite Taylor range. -/
noncomputable def mordellRapproxWeightFxRatNormSum
    (Jr : ℕ) (u : ℝ) (K : ℕ) : ℝ :=
  ∑ j ∈ Finset.range Jr, mordellRapproxWeightNormBound u K j

theorem mordellRapproxWeightFxErrorBound_nonneg
    (p P Q j : ℕ) (v : ℝ) (hv : 0 < v) :
    0 ≤ mordellRapproxWeightFxErrorBound p P Q j v := by
  unfold mordellRapproxWeightFxErrorBound mordellRateInvFxErrorBound
  positivity

theorem mordellRapproxWeightNormBound_nonneg
    (u : ℝ) (K j : ℕ) (hv : 0 < u + K) :
    0 ≤ mordellRapproxWeightNormBound u K j := by
  unfold mordellRapproxWeightNormBound
  positivity

theorem mordellRapproxWeight_norm_le
    (u : ℝ) (K j : ℕ) (hv : 0 < u + K) :
    ‖mordellRapproxWeight u K j‖ ≤ mordellRapproxWeightNormBound u K j := by
  rw [mordellRapproxWeight_eq_inv_pow, norm_mul, norm_pow]
  have hfact : ‖(j.factorial : ℂ)‖ = (j.factorial : ℝ) := by simp
  rw [hfact]
  unfold mordellRapproxWeightNormBound
  exact mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _)
      (norm_rate_inv_le (u + K) hv) (j + 1))
    (by positivity)

theorem mordellRapproxWeightFxRatErrorSum_nonneg
    (p P Q Jr : ℕ) (u : ℝ) (K : ℕ) (hv : 0 < u + K) :
    0 ≤ mordellRapproxWeightFxRatErrorSum p P Q Jr u K := by
  unfold mordellRapproxWeightFxRatErrorSum
  apply Finset.sum_nonneg
  intro j hj
  exact mordellRapproxWeightFxErrorBound_nonneg p P Q j (u + K) hv

theorem mordellRapproxWeightFxRatNormSum_nonneg
    (Jr : ℕ) (u : ℝ) (K : ℕ) (hv : 0 < u + K) :
    0 ≤ mordellRapproxWeightFxRatNormSum Jr u K := by
  unfold mordellRapproxWeightFxRatNormSum
  apply Finset.sum_nonneg
  intro j hj
  exact mordellRapproxWeightNormBound_nonneg u K j hv

/-- Every actual rational reciprocal-rate weight word in the truncation has
the same explicit error bound, with no residual per-index hypothesis. -/
theorem mordellRapproxWeightFxRat_error_uniform
    (p P Q Jr : ℕ) (vn : ℤ) (vd : ℕ) (u : ℝ) (K : ℕ)
    (hP : 10 ≤ P) (hvn : 0 < vn) (hvd : 0 < vd)
    (hv : u + K = (vn : ℝ) / vd) :
    ∀ j, j < Jr →
      ‖GFx.val p (mordellRapproxWeightFxRat p P Q vn vd j) -
          mordellRapproxWeight u K j‖ ≤
        mordellRapproxWeightFxRatErrorSum p P Q Jr u K := by
  have hvpos : 0 < u + K := by rw [hv]; positivity
  intro j hj
  have hsingle :
      mordellRapproxWeightFxErrorBound p P Q j (u + K) ≤
        mordellRapproxWeightFxRatErrorSum p P Q Jr u K := by
    unfold mordellRapproxWeightFxRatErrorSum
    exact Finset.single_le_sum
      (fun i hi =>
        mordellRapproxWeightFxErrorBound_nonneg p P Q i (u + K) hvpos)
      (Finset.mem_range.mpr hj)
  exact (mordellRapproxWeightFxRat_error
    p P Q K vn vd u hP hvn hvd hv j).trans hsingle

/-- Every exact analytic weight in the truncation is bounded by the
corresponding finite norm envelope. -/
theorem mordellRapproxWeight_norm_le_uniform
    (Jr : ℕ) (u : ℝ) (K : ℕ) (hv : 0 < u + K) :
    ∀ j, j < Jr →
      ‖mordellRapproxWeight u K j‖ ≤
        mordellRapproxWeightFxRatNormSum Jr u K := by
  intro j hj
  have hsingle :
      mordellRapproxWeightNormBound u K j ≤
        mordellRapproxWeightFxRatNormSum Jr u K := by
    unfold mordellRapproxWeightFxRatNormSum
    exact Finset.single_le_sum
      (fun i hi => mordellRapproxWeightNormBound_nonneg u K i hv)
      (Finset.mem_range.mpr hj)
  exact (mordellRapproxWeight_norm_le u K j hv).trans hsingle

/-- Fully concrete finite Taylor-remainder evaluation.
The weight stream is instantiated by the integer reciprocal-rate program,
and its uniform error/norm contracts are discharged by finite sums over
range Jr. No abstract weight-stream assumptions remain. -/
theorem mordellRapproxRecursiveConcrete_error_rat
    (σ u : ℝ) (p P Q N Jr sn sd K : ℕ) (vn : ℤ) (vd : ℕ)
    (hsd : 0 < sd) (hσ : σ = (sn : ℝ) / sd) (hJr : Jr ≤ N)
    (hP : 10 ≤ P) (hvn : 0 < vn) (hvd : 0 < vd)
    (hv : u + K = (vn : ℝ) / vd) :
    ‖(-1 : ℂ) ^ K *
        GFx.val p
          (mordellRapproxConcreteSumFx p P Jr sn sd
            (fun j => mordellRapproxWeightFxRat p P Q vn vd j)) -
        RapproxRecursive σ u K Jr‖ ≤
      (Jr : ℝ) *
        (1 / 2 ^ p +
          mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd *
            mordellRapproxWeightFxRatNormSum Jr u K +
          (mordellCoefRecFiniteNormBound σ N +
            mordellCoefFxConcreteErrorBudget σ p P N Jr sn sd) *
            mordellRapproxWeightFxRatErrorSum p P Q Jr u K) := by
  have hvpos : 0 < u + K := by rw [hv]; positivity
  let δw := mordellRapproxWeightFxRatErrorSum p P Q Jr u K
  let Bw := mordellRapproxWeightFxRatNormSum Jr u K
  have hδw : 0 ≤ δw := by
    exact mordellRapproxWeightFxRatErrorSum_nonneg p P Q Jr u K hvpos
  have hBw : 0 ≤ Bw := by
    exact mordellRapproxWeightFxRatNormSum_nonneg Jr u K hvpos
  have hw :
      ∀ j, j < Jr →
        ‖GFx.val p (mordellRapproxWeightFxRat p P Q vn vd j) -
            mordellRapproxWeight u K j‖ ≤ δw := by
    intro j hj
    exact mordellRapproxWeightFxRat_error_uniform
      p P Q Jr vn vd u K hP hvn hvd hv j hj
  have hwnorm :
      ∀ j, j < Jr →
        ‖mordellRapproxWeight u K j‖ ≤ Bw := by
    intro j hj
    exact mordellRapproxWeight_norm_le_uniform Jr u K hvpos j hj
  have hsum := mordellRapproxRecursiveConcrete_error
    σ u p P N Jr sn sd K hsd hσ hJr
    (fun j => mordellRapproxWeightFxRat p P Q vn vd j)
    δw Bw hδw hBw hw hwnorm
  simpa [δw, Bw] using hsum

end ThreeTen
end DirichletDivisor
