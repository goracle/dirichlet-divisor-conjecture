module

public import DirichletDivisor.FrequencyLocalized.MordellCoefFixedPointStep

@[expose] public section

set_option linter.style.whitespace false

/-!
# Persistent fixed-point table for the low-band Mordell coefficients

The preceding module implements and estimates one convolution update.  This module iterates that
update into a persistent triangular table: stage n stores every fixed-point coefficient through
index n, leaves old entries unchanged, and appends the newly computed coefficient.

It also closes the numerical induction.  Uniform input bounds for the Gaussian and cosh
coefficients, a uniform bound on the exact recursive coefficients, and an initial c₀ estimate
produce an explicit recursively defined error budget for every stored table entry.  This is the
first complete GFx coefficient-table layer; the actual constructors for the h/g input words and
the final Rapprox weighted-sum ledger remain separate tasks.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- The persistent GFx coefficient table at stage n.  The first coordinate is the stage and
the second is the coefficient index.  At stage n, indices through n contain the generated
coefficients; later indices are zero. -/
def mordellCoefFxTable (p : ℕ) (gHat hHat : ℕ → GFx) : ℕ → ℕ → GFx
  | 0, k => if k = 0 then gHat 0 else ⟨0, 0⟩
  | n + 1, k =>
      if k ≤ n then
        mordellCoefFxTable p gHat hHat n k
      else if k = n + 1 then
        mordellCoefRecStepFx p n (gHat (n + 1)) hHat
          (mordellCoefFxTable p gHat hHat n)
      else ⟨0, 0⟩

/-- The initial coefficient word is the supplied approximation to g₀. -/
theorem mordellCoefFxTable_zero (p : ℕ) (gHat hHat : ℕ → GFx) :
    mordellCoefFxTable p gHat hHat 0 0 = gHat 0 := by
  simp [mordellCoefFxTable]

/-- Extending the table never changes an already-computed coefficient. -/
theorem mordellCoefFxTable_succ_of_le
    (p : ℕ) (gHat hHat : ℕ → GFx) (n k : ℕ) (hk : k ≤ n) :
    mordellCoefFxTable p gHat hHat (n + 1) k =
      mordellCoefFxTable p gHat hHat n k := by
  simp [mordellCoefFxTable, hk]

/-- The new diagonal entry is exactly one execution of the fixed-point convolution step,
using the previous table as its coefficient lookup function. -/
theorem mordellCoefFxTable_succ_head
    (p : ℕ) (gHat hHat : ℕ → GFx) (n : ℕ) :
    mordellCoefFxTable p gHat hHat (n + 1) (n + 1) =
      mordellCoefRecStepFx p n (gHat (n + 1)) hHat
        (mordellCoefFxTable p gHat hHat n) := by
  simp [mordellCoefFxTable]

/-- The accumulated uniform error budget.  Each stage retains the previous budget and adds
the error for one more convolution update.  Retaining the old budget makes it monotone in n,
which lets the same bound cover every entry already stored in the table. -/
noncomputable def mordellCoefFxErrorBudget
    (p : ℕ) (δ₀ δg δh Bh Bc : ℝ) : ℕ → ℝ
  | 0 => δ₀
  | n + 1 =>
      mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n + δg +
        (n + 1 : ℝ) *
          (1 / 2 ^ p + δh * Bc +
            (Bh + δh) * mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n)

/-- Every error budget is nonnegative under nonnegative input budgets and coefficient bounds. -/
theorem mordellCoefFxErrorBudget_nonneg
    (p : ℕ) (δ₀ δg δh Bh Bc : ℝ)
    (hδ₀ : 0 ≤ δ₀) (hδg : 0 ≤ δg) (hδh : 0 ≤ δh)
    (hBh : 0 ≤ Bh) (hBc : 0 ≤ Bc) :
    ∀ n, 0 ≤ mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n := by
  intro n
  induction n with
  | zero =>
      simpa [mordellCoefFxErrorBudget] using hδ₀
  | succ n ih =>
      simp only [mordellCoefFxErrorBudget]
      positivity

/-- The accumulated budget is monotone with the table stage. -/
theorem mordellCoefFxErrorBudget_mono
    (p : ℕ) (δ₀ δg δh Bh Bc : ℝ)
    (hδ₀ : 0 ≤ δ₀) (hδg : 0 ≤ δg) (hδh : 0 ≤ δh)
    (hBh : 0 ≤ Bh) (hBc : 0 ≤ Bc) (n : ℕ) :
    mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n ≤
      mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc (n + 1) := by
  have hEn := mordellCoefFxErrorBudget_nonneg
    p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc n
  have hinc :
      0 ≤ δg + (n + 1 : ℝ) *
        (1 / 2 ^ p + δh * Bc +
          (Bh + δh) * mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n) := by
    positivity
  simp only [mordellCoefFxErrorBudget]
  linarith

/-- Uniform error propagation for the entire persistent fixed-point coefficient table.

Assumptions on gHat/hHat are uniform over the generated indices.  The exact cosh coefficients
and recursive Mordell coefficients are bounded by Bh and Bc respectively.  Starting from the
c₀ approximation δ₀, every coefficient stored at stage n is then within the explicit budget
mordellCoefFxErrorBudget(n).  The proof uses the one-step rounded-convolution estimate and the
fact that the table preserves all earlier entries. -/
theorem mordellCoefFxTable_error
    (σ : ℝ) (p : ℕ) (gHat hHat : ℕ → GFx)
    (δ₀ δg δh Bh Bc : ℝ)
    (hδ₀ : 0 ≤ δ₀) (hδg : 0 ≤ δg) (hδh : 0 ≤ δh)
    (hBh : 0 ≤ Bh) (hBc : 0 ≤ Bc)
    (hinit :
      ‖GFx.val p (gHat 0) - mordellCoefRec σ 0‖ ≤ δ₀)
    (hg : ∀ n,
      ‖GFx.val p (gHat (n + 1)) - mordellGaussCoef σ (n + 1)‖ ≤ δg)
    (hh : ∀ i,
      ‖GFx.val p (hHat (i + 1)) - mordellHcoef (i + 1)‖ ≤ δh)
    (hhnorm : ∀ i, ‖mordellHcoef (i + 1)‖ ≤ Bh)
    (hcnorm : ∀ k, ‖mordellCoefRec σ k‖ ≤ Bc) :
    ∀ n k, k ≤ n →
      ‖GFx.val p (mordellCoefFxTable p gHat hHat n k) -
        mordellCoefRec σ k‖ ≤
          mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n := by
  intro n
  induction n with
  | zero =>
      intro k hk
      have hk0 : k = 0 := by omega
      subst k
      have h0 : mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc 0 = δ₀ := by
        simp [mordellCoefFxErrorBudget]
      rw [h0]
      simpa [mordellCoefFxTable] using hinit
  | succ n ih =>
      intro k hk
      by_cases hkle : k ≤ n
      · rw [mordellCoefFxTable_succ_of_le p gHat hHat n k hkle]
        exact (ih k hkle).trans
          (mordellCoefFxErrorBudget_mono
            p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc n)
      · have hkeq : k = n + 1 := by omega
        subst k
        rw [mordellCoefFxTable_succ_head]
        have hstep :=
          mordellCoefRecStepFx_error_for_mordell σ p n
            (gHat (n + 1)) hHat (mordellCoefFxTable p gHat hHat n)
            δg δh (mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n)
            Bh Bc hδh hBh
            (hg n)
            (fun i hi => hh i)
            (fun i hi => ih (n - i) (by omega))
            (fun i hi => hhnorm i)
            (fun i hi => hcnorm (n - i))
        have hEn := mordellCoefFxErrorBudget_nonneg
          p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc n
        calc
          ‖GFx.val p
              (mordellCoefRecStepFx p n (gHat (n + 1)) hHat
                (mordellCoefFxTable p gHat hHat n)) -
              mordellCoefRec σ (n + 1)‖
              ≤ δg + (n + 1 : ℝ) *
                (1 / 2 ^ p + δh * Bc +
                  (Bh + δh) * mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n) := hstep
          _ ≤ mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n + δg +
                (n + 1 : ℝ) *
                  (1 / 2 ^ p + δh * Bc +
                    (Bh + δh) * mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n) := by
            linarith
          _ = mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc (n + 1) := by
            rfl


/-- Finite-cutoff error propagation for the persistent coefficient table.

Unlike mordellCoefFxTable_error, this version requires the input and analytic
coefficient bounds only through index N.  This is the form used by the actual
truncated low-mode evaluator: no uniform-in-all-indices bound is needed. -/
theorem mordellCoefFxTable_error_finite
    (σ : ℝ) (p N : ℕ) (gHat hHat : ℕ → GFx)
    (δ₀ δg δh Bh Bc : ℝ)
    (hδ₀ : 0 ≤ δ₀) (hδg : 0 ≤ δg) (hδh : 0 ≤ δh)
    (hBh : 0 ≤ Bh) (hBc : 0 ≤ Bc)
    (hinit :
      ‖GFx.val p (gHat 0) - mordellCoefRec σ 0‖ ≤ δ₀)
    (hg : ∀ n, n < N →
      ‖GFx.val p (gHat (n + 1)) - mordellGaussCoef σ (n + 1)‖ ≤ δg)
    (hh : ∀ i, i < N →
      ‖GFx.val p (hHat (i + 1)) - mordellHcoef (i + 1)‖ ≤ δh)
    (hhnorm : ∀ i, i < N → ‖mordellHcoef (i + 1)‖ ≤ Bh)
    (hcnorm : ∀ k, k ≤ N → ‖mordellCoefRec σ k‖ ≤ Bc) :
    ∀ n ≤ N, ∀ k, k ≤ n →
      ‖GFx.val p (mordellCoefFxTable p gHat hHat n k) -
        mordellCoefRec σ k‖ ≤
          mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n := by
  intro n
  induction n with
  | zero =>
      intro hn k hk
      have hk0 : k = 0 := by omega
      subst k
      have h0 : mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc 0 = δ₀ := by
        simp [mordellCoefFxErrorBudget]
      rw [h0]
      simpa [mordellCoefFxTable] using hinit
  | succ n ih =>
      intro hn k hk
      by_cases hkle : k ≤ n
      · rw [mordellCoefFxTable_succ_of_le p gHat hHat n k hkle]
        exact (ih (by omega) k hkle).trans
          (mordellCoefFxErrorBudget_mono
            p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc n)
      · have hkeq : k = n + 1 := by omega
        subst k
        rw [mordellCoefFxTable_succ_head]
        have hstep :=
          mordellCoefRecStepFx_error_for_mordell σ p n
            (gHat (n + 1)) hHat (mordellCoefFxTable p gHat hHat n)
            δg δh (mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n)
            Bh Bc hδh hBh
            (hg n (by omega))
            (fun i hi => hh i (by omega))
            (fun i hi => ih (by omega) (n - i) (by omega))
            (fun i hi => hhnorm i (by omega))
            (fun i hi => hcnorm (n - i) (by omega))
        have hEn := mordellCoefFxErrorBudget_nonneg
          p δ₀ δg δh Bh Bc hδ₀ hδg hδh hBh hBc n
        calc
          ‖GFx.val p
              (mordellCoefRecStepFx p n (gHat (n + 1)) hHat
                (mordellCoefFxTable p gHat hHat n)) -
              mordellCoefRec σ (n + 1)‖
              ≤ δg + (n + 1 : ℝ) *
                (1 / 2 ^ p + δh * Bc +
                  (Bh + δh) * mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n) := hstep
          _ ≤ mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n + δg +
                (n + 1 : ℝ) *
                  (1 / 2 ^ p + δh * Bc +
                    (Bh + δh) * mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc n) := by
            linarith
          _ = mordellCoefFxErrorBudget p δ₀ δg δh Bh Bc (n + 1) := by
            rfl

end ThreeTen
end DirichletDivisor
