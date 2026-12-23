module

public import DirichletDivisor.FrequencyLocalized.FixedPointWatson
public import DirichletDivisor.FrequencyLocalized.MordellCoefRecursive

@[expose] public section

set_option linter.style.whitespace false

/-!
# Fixed-point convolution step for the low-band Mordell coefficients

The Taylor coefficient recurrence is
  c_{n+1} = g_{n+1} - sum_{i=0}^n h_{i+1} c_{n-i}.
This module gives that update an actual GFx program shape.  The inputs gHat, hHat, and cHat
are fixed-point words; the update uses only rounded multiplication, exact addition, and
subtraction.  The main theorem propagates input-coefficient errors through one update with an
explicit bound, ready to be instantiated by the Machin-π, square-root, and rational-input
constructors already in the low-mode library.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- One fixed-point step of the recursive Taylor-coefficient convolution. -/
def mordellCoefRecStepFx (p n : ℕ) (gHat : GFx)
    (hHat cHat : ℕ → GFx) : GFx :=
  GFx.sub gHat
    (GFx.sumFx
      (fun i => GFx.mulR p (hHat (i + 1)) (cHat (n - i)))
      (n + 1))

/-- Error propagation through one finite convolution update.

The exact inputs satisfy cNext = g - sum(h(i+1)*c(n-i)).  If the current words approximate
g, the h-coefficients, and the already-generated c-coefficients, the rounded-product update
approximates cNext with an explicit error.  All hypotheses quantify only over the finite
index range actually used by the update. -/
theorem mordellCoefRecStepFx_error
    (p n : ℕ) (gHat : GFx) (hHat cHat : ℕ → GFx)
    (g : ℂ) (h c : ℕ → ℂ) (δg δh δc Bh Bc : ℝ)
    (hδh : 0 ≤ δh) (hBh : 0 ≤ Bh)
    (hg : ‖GFx.val p gHat - g‖ ≤ δg)
    (hh : ∀ i ≤ n, ‖GFx.val p (hHat (i + 1)) - h (i + 1)‖ ≤ δh)
    (hc : ∀ i ≤ n, ‖GFx.val p (cHat (n - i)) - c (n - i)‖ ≤ δc)
    (hhnorm : ∀ i ≤ n, ‖h (i + 1)‖ ≤ Bh)
    (hcnorm : ∀ i ≤ n, ‖c (n - i)‖ ≤ Bc)
    :
    ‖GFx.val p (mordellCoefRecStepFx p n gHat hHat cHat) -
        (g - ∑ i ∈ Finset.range (n + 1), h (i + 1) * c (n - i))‖ ≤
      δg + (n + 1 : ℝ) *
        (1 / 2 ^ p + δh * Bc + (Bh + δh) * δc) := by
  let approxTerm := fun i =>
    GFx.val p (GFx.mulR p (hHat (i + 1)) (cHat (n - i)))
  let exactTerm := fun i => h (i + 1) * c (n - i)
  have hterm : ∀ i ∈ Finset.range (n + 1),
      ‖approxTerm i - exactTerm i‖ ≤
        1 / 2 ^ p + δh * Bc + (Bh + δh) * δc := by
    intro i hi
    have hi' : i ≤ n := Nat.le_of_lt_succ (Finset.mem_range.mp hi)
    have hmul := GFx.mulR_error p (hHat (i + 1)) (cHat (n - i))
    have hhn := hh i hi'
    have hcn := hc i hi'
    have hhnorm' : ‖GFx.val p (hHat (i + 1))‖ ≤ Bh + δh := by
      calc
        ‖GFx.val p (hHat (i + 1))‖ =
            ‖h (i + 1) + (GFx.val p (hHat (i + 1)) - h (i + 1))‖ := by
              congr 1
              ring
        _ ≤ ‖h (i + 1)‖ +
            ‖GFx.val p (hHat (i + 1)) - h (i + 1)‖ :=
              norm_add_le _ _
        _ ≤ Bh + δh := add_le_add (hhnorm i hi') hhn
    have hsplit :
        GFx.val p (hHat (i + 1)) * GFx.val p (cHat (n - i)) -
            h (i + 1) * c (n - i) =
          (GFx.val p (hHat (i + 1)) - h (i + 1)) * c (n - i) +
            GFx.val p (hHat (i + 1)) *
              (GFx.val p (cHat (n - i)) - c (n - i)) := by ring
    have hprod :
        ‖GFx.val p (hHat (i + 1)) * GFx.val p (cHat (n - i)) -
            h (i + 1) * c (n - i)‖ ≤
          δh * Bc + (Bh + δh) * δc := by
      rw [hsplit]
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [norm_mul]
        exact mul_le_mul hhn (hcnorm i hi') (norm_nonneg _) hδh
      · rw [norm_mul]
        exact mul_le_mul hhnorm' hcn (norm_nonneg _) (by positivity)
    calc
      ‖approxTerm i - exactTerm i‖ =
          ‖GFx.val p (GFx.mulR p (hHat (i + 1)) (cHat (n - i))) -
            GFx.val p (hHat (i + 1)) * GFx.val p (cHat (n - i)) +
            (GFx.val p (hHat (i + 1)) * GFx.val p (cHat (n - i)) -
              h (i + 1) * c (n - i))‖ := by
                dsimp [approxTerm, exactTerm]
                congr 1
                ring
      _ ≤ ‖GFx.val p (GFx.mulR p (hHat (i + 1)) (cHat (n - i))) -
            GFx.val p (hHat (i + 1)) * GFx.val p (cHat (n - i))‖ +
          ‖GFx.val p (hHat (i + 1)) * GFx.val p (cHat (n - i)) -
            h (i + 1) * c (n - i)‖ := norm_add_le _ _
      _ ≤ 1 / 2 ^ p + (δh * Bc + (Bh + δh) * δc) :=
          add_le_add hmul hprod
      _ = 1 / 2 ^ p + δh * Bc + (Bh + δh) * δc := by ring
  have hsum :
      ‖(∑ i ∈ Finset.range (n + 1), approxTerm i) -
        (∑ i ∈ Finset.range (n + 1), exactTerm i)‖ ≤
        (n + 1 : ℝ) * (1 / 2 ^ p + δh * Bc + (Bh + δh) * δc) := by
    rw [← Finset.sum_sub_distrib]
    calc
      ‖∑ i ∈ Finset.range (n + 1), (approxTerm i - exactTerm i)‖ ≤
          ∑ i ∈ Finset.range (n + 1), ‖approxTerm i - exactTerm i‖ :=
        norm_sum_le _ _
      _ ≤ ∑ _i ∈ Finset.range (n + 1),
          (1 / 2 ^ p + δh * Bc + (Bh + δh) * δc) :=
        Finset.sum_le_sum (fun i hi => hterm i hi)
      _ = (n + 1 : ℝ) * (1 / 2 ^ p + δh * Bc + (Bh + δh) * δc) := by
        simp
        ring
  have hvalue :
      GFx.val p (mordellCoefRecStepFx p n gHat hHat cHat) =
        GFx.val p gHat -
          ∑ i ∈ Finset.range (n + 1), approxTerm i := by
    simp [mordellCoefRecStepFx, approxTerm, GFx.val_sub, GFx.val_sumFx]
  have hrewrite :
      GFx.val p (mordellCoefRecStepFx p n gHat hHat cHat) -
          (g - ∑ i ∈ Finset.range (n + 1), exactTerm i) =
        (GFx.val p gHat - g) -
          ((∑ i ∈ Finset.range (n + 1), approxTerm i) -
            (∑ i ∈ Finset.range (n + 1), exactTerm i)) := by
    rw [hvalue]
    ring
  rw [hrewrite]
  calc
    ‖(GFx.val p gHat - g) -
        ((∑ i ∈ Finset.range (n + 1), approxTerm i) -
          (∑ i ∈ Finset.range (n + 1), exactTerm i))‖ ≤
      ‖GFx.val p gHat - g‖ +
        ‖(∑ i ∈ Finset.range (n + 1), approxTerm i) -
          (∑ i ∈ Finset.range (n + 1), exactTerm i)‖ := norm_sub_le _ _
    _ ≤ δg + (n + 1 : ℝ) *
        (1 / 2 ^ p + δh * Bc + (Bh + δh) * δc) := add_le_add hg hsum


/-- The fixed-point step error specialized to the actual recursive coefficients
of the Mordell remainder. This is the numerical update needed for the
coefficient at index n+1; the remaining inputs are approximations to the
Gaussian/cosh coefficients and the already-computed coefficient table. -/
theorem mordellCoefRecStepFx_error_for_mordell
    (σ : ℝ) (p n : ℕ) (gHat : GFx) (hHat cHat : ℕ → GFx)
    (δg δh δc Bh Bc : ℝ)
    (hδh : 0 ≤ δh) (hBh : 0 ≤ Bh)
    (hg : ‖GFx.val p gHat - mordellGaussCoef σ (n + 1)‖ ≤ δg)
    (hh : ∀ i ≤ n,
      ‖GFx.val p (hHat (i + 1)) - mordellHcoef (i + 1)‖ ≤ δh)
    (hc : ∀ i ≤ n,
      ‖GFx.val p (cHat (n - i)) - mordellCoefRec σ (n - i)‖ ≤ δc)
    (hhnorm : ∀ i ≤ n, ‖mordellHcoef (i + 1)‖ ≤ Bh)
    (hcnorm : ∀ i ≤ n, ‖mordellCoefRec σ (n - i)‖ ≤ Bc) :
    ‖GFx.val p (mordellCoefRecStepFx p n gHat hHat cHat) -
        mordellCoefRec σ (n + 1)‖ ≤
      δg + (n + 1 : ℝ) *
        (1 / 2 ^ p + δh * Bc + (Bh + δh) * δc) := by
  rw [mordellCoefRec_succ]
  exact mordellCoefRecStepFx_error p n gHat hHat cHat
    (mordellGaussCoef σ (n + 1)) mordellHcoef (mordellCoefRec σ)
    δg δh δc Bh Bc hδh hBh hg hh hc hhnorm hcnorm

end ThreeTen
end DirichletDivisor
