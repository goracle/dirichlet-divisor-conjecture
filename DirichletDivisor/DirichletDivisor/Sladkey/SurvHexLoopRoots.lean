import DirichletDivisor.Sladkey.SurvHexAllRoots
import DirichletDivisor.Sladkey.SurvHexLoopModel

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor
namespace Sladkey

/-!
# Concrete root data from the top-level weighted Sladkey loop

For the root emitted at `a1 = s + 1`, the previous state has
`x2 = floor sqrt(n/s)`, `y2 = floor(n/x2)`, while the new state has
`x5 = floor sqrt(n/(s+1)) + 1`, `y5 = floor(n/x5)`.  The dimensions and
Farey offsets below are exactly the integer expressions used by
`weighted_sladkey.py`.
-/

def rootLoopX2 (n s : ℕ) : ℕ := Nat.sqrt (n / s)

def rootLoopY2 (n s : ℕ) : ℕ := n / rootLoopX2 n s

def rootLoopY5 (n s : ℕ) : ℕ := n / (Nat.sqrt (n / (s + 1)) + 1)

def rootLoopC1 (n s : ℕ) : ℕ :=
  (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s

def rootLoopC2 (n s : ℕ) : ℕ := s * rootLoopX2 n s + rootLoopY2 n s

def rootLoopW (n s : ℕ) : ℕ :=
  (s + 1) * rootLoopX2 n s + rootLoopY2 n s - rootLoopC1 n s

def rootLoopH (n s : ℕ) : ℕ :=
  s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s - rootLoopC2 n s

/-- The small-index floor gap proves that the concrete loop dimensions are positive
and that their natural-number definitions agree with the signed root equations. -/
theorem rootLoop_dimensions_of_small
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hs : 1 ≤ s)
    (hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    0 < rootLoopW n s ∧ 0 < rootLoopH n s ∧
      (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) ∧
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
  have hGap := rootGap_of_small n s t (rootLoopX2 n s) (rootLoopY2 n s)
    (rootLoopY5 n s) hn ht hs hsSmall rfl rfl rfl
  have hWz :
      ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) >
        ((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) := by
    nlinarith [hGap.2]
  have hHz :
      (s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) <
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) := by
    nlinarith [hGap.1]
  have hWnat :
      (s + 1) * rootLoopX2 n s + rootLoopY2 n s >
        (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s := by
    exact_mod_cast hWz
  have hHnat :
      s * rootLoopX2 n s + rootLoopY2 n s <
        s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s := by
    exact_mod_cast hHz
  have hWpos : 0 < rootLoopW n s := by
    change 0 <
      ((s + 1) * rootLoopX2 n s + rootLoopY2 n s) -
        ((s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s)
    exact Nat.sub_pos_of_lt hWnat
  have hHpos : 0 < rootLoopH n s := by
    change 0 <
      (s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s) -
        (s * rootLoopX2 n s + rootLoopY2 n s)
    exact Nat.sub_pos_of_lt hHnat
  have hWcast :
      (rootLoopW n s : ℤ) =
        ((s : ℤ) + 1) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ) -
          (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
            (rootLoopY5 n s : ℤ)) := by
    change (((s + 1) * rootLoopX2 n s + rootLoopY2 n s -
      ((s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s) : ℕ) : ℤ) = _
    rw [Nat.cast_sub (Nat.le_of_lt hWnat)]
    push_cast
    ring
  have hHcast :
      (rootLoopH n s : ℤ) =
        (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) +
          (rootLoopY5 n s : ℤ) -
            ((s : ℤ) * (rootLoopX2 n s : ℤ) + (rootLoopY2 n s : ℤ)) := by
    change (((s * (Nat.sqrt (n / (s + 1)) + 1) + rootLoopY5 n s -
      (s * rootLoopX2 n s + rootLoopY2 n s) : ℕ) : ℤ) = _
    rw [Nat.cast_sub (Nat.le_of_lt hHnat)]
    push_cast
    ring
  exact ⟨hWpos, hHpos, hWcast, hHcast⟩

/-- The actual loop emits every candidate in the interval `1,...,X` under the
small-scale hypotheses: both strict tests in its `while` guard pass. -/
theorem rootLoop_emits_Icc_of_smallScale
    (n X : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    ∀ s ∈ Finset.Icc 1 X,
      rootLoopXMin n < Nat.sqrt (n / (s + 1)) ∧
        Nat.sqrt (n / (s + 1)) < Nat.sqrt n := by
  have hlast : X ≤ rootLoopLastRoot n (rootLoopXMin n) :=
    rootLoopLastRoot_ge_X_of_smallScale n X t hn ht hXt2 hXsmall
  have hn9 : 9 ≤ n := by
    have ht800 : 800 ≤ t :=
      (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
    have hcube : (800 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht800 3
    have hn3R : (3 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      norm_num at hcube
      linarith
    exact_mod_cast hn3R
  intro s hs
  have hs' := Finset.mem_Icc.mp hs
  exact rootLoop_candidate_emitted n (rootLoopXMin n) s hn9 hs'.1
    (hs'.2.trans hlast)

/--
The concrete root-data specialization of the survival lower bound.

We use the first `X` roots, which the actual top-level loop is proved to emit.
The small-index gap supplies positive `W,H`; all remaining root coordinates
are the literal floor/division expressions from the Python implementation.
The auxiliary range constant is fixed at `c' = 1/20000`.
-/
theorem sladkey_total_theta_root_surv_hex_loop
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (Nn : ℕ) (t c : ℝ)
    (hn : (n : ℝ) = t ^ 3) (hn3 : 3 ≤ n) (ht : 0 < t)
    (hc : 0 < c) (hc4 : c ≤ 1 / 10000)
    (hN : 1 ≤ Nn)
    (hNn : ∀ m : ℕ, 400 * m ^ 3 < n → m ≤ Nn)
    (hNn2 : 400 * Nn ^ 3 ≤ n)
    (X : ℕ) (hX256 : 256 ≤ X)
    (c₀ κ₀ : ℝ) (hc₀ : 0 < c₀) (hκ₀ : 0 ≤ κ₀)
    (hκ₀le : κ₀ ≤ 3 / 10)
    (hXt : c₀ * t ≤ (X : ℝ))
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ (9 : ℝ) / 10000000 * t) :
    (κ₀ * Real.sqrt c₀ / 96) * t * Real.log n ≤
        ∑ s ∈ Finset.Icc 1 X,
          ((run n C F (mkRoot s (rootLoopW n s) (rootLoopH n s)
            (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ) ∧
    (∑ s ∈ Finset.Icc 1 X,
        ((run n C F (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) *
          ((1 / 2 : ℝ) * t * (1 + (Real.log (1 / 20000 : ℝ) + Real.log n / 3))) +
        (7 / 6 * (9.6 / (c * Real.sqrt 7))) * t * Real.log n := by
  let X2 : ℕ → ℕ := rootLoopX2 n
  let Y2 : ℕ → ℕ := rootLoopY2 n
  let Y5 : ℕ → ℕ := rootLoopY5 n
  let C1 : ℕ → ℕ := rootLoopC1 n
  let C2 : ℕ → ℕ := rootLoopC2 n
  let Wv : ℕ → ℕ := rootLoopW n
  let Hv : ℕ → ℕ := rootLoopH n
  have ht800 : 800 ≤ t :=
    (hex_scale_thresholds n X t hn ht hXt2 hXsmall).1
  have hXleN_R : (X : ℝ) ≤ (n : ℝ) := by
    calc
      (X : ℝ) ≤ (9 : ℝ) / 10000000 * t := hXsmall
      _ ≤ t := by nlinarith [ht800]
      _ ≤ t ^ 3 := by
        have ht2 : (1 : ℝ) ≤ t ^ 2 := by nlinarith [ht800]
        have hm := mul_le_mul_of_nonneg_left ht2 ht.le
        nlinarith [hm]
      _ = (n : ℝ) := hn.symm
  have hXleN : X ≤ n := by exact_mod_cast hXleN_R
  have hX2pos : ∀ s ∈ Finset.Icc 1 X, 0 < X2 s := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    have hdiv : 1 ≤ n / s := by
      apply (Nat.le_div_iff_mul_le (by omega : 0 < s)).2
      omega
    dsimp [X2, rootLoopX2]
    exact Nat.sqrt_pos.mpr (by omega)
  have hRt : (X : ℝ) ≤ (1 / 20000 : ℝ) * t := by
    calc
      (X : ℝ) ≤ (9 : ℝ) / 10000000 * t := hXsmall
      _ ≤ (1 / 20000 : ℝ) * t := by
        apply mul_le_mul_of_nonneg_right _ ht.le
        norm_num
  have ht20000 : (20000 : ℝ) ≤ t := by
    have h256 : (256 : ℝ) ≤ (9 : ℝ) / 10000000 * t := by
      exact le_trans (by exact_mod_cast hX256) hXsmall
    nlinarith [h256]
  have hcR : (1 / 20000 : ℝ) * t + 1 ≤ t / 10000 := by
    linarith [ht20000]
  have hLoop := rootLoop_emits_Icc_of_smallScale n X t hn ht hXt2 hXsmall
  have hX2' : ∀ s ∈ Finset.Icc 1 X, X2 s = Nat.sqrt (n / s) := by
    intro s hs
    rfl
  have hY2' : ∀ s ∈ Finset.Icc 1 X, Y2 s = n / X2 s := by
    intro s hs
    rfl
  have hY5' : ∀ s ∈ Finset.Icc 1 X,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1) := by
    intro s hs
    rfl
  have hC1' : ∀ s ∈ Finset.Icc 1 X,
      C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s := by
    intro s hs
    rfl
  have hC2' : ∀ s ∈ Finset.Icc 1 X, C2 s = s * X2 s + Y2 s := by
    intro s hs
    rfl
  have hW' : ∀ s ∈ Finset.Icc 1 X,
      (Wv s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)) := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    have hsR : (s : ℝ) ≤ (X : ℝ) := by exact_mod_cast hs'.2
    have hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t := hsR.trans hXsmall
    exact (rootLoop_dimensions_of_small n s t hn ht hs'.1 hsSmall).2.2.1
  have hH' : ∀ s ∈ Finset.Icc 1 X,
      (Hv s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)) := by
    intro s hs
    have hs' := Finset.mem_Icc.mp hs
    have hsR : (s : ℝ) ≤ (X : ℝ) := by exact_mod_cast hs'.2
    have hsSmall : (s : ℝ) ≤ (9 : ℝ) / 10000000 * t := hsR.trans hXsmall
    exact (rootLoop_dimensions_of_small n s t hn ht hs'.1 hsSmall).2.2.2
  have hR0 : 0 < X := by omega
  have hn3R : (3 : ℝ) ≤ (n : ℝ) := by
    rw [hn]
    have hcube : (800 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht800 3
    norm_num at hcube
    linarith
  have hn3 : 3 ≤ n := by exact_mod_cast hn3R
  exact sladkey_total_theta_root_surv_hex_Icc
    n C F hC hF hF1 Wv Hv C1 C2 X2 Y2 Y5 X
    Nn t c (1 / 20000 : ℝ) hn hn3 ht hc hc4 hR0 hRt
    (by linarith [ht800]) hcR hN hNn hNn2
    hX2' hX2pos hY2' hY5' hC1' hC2' hW' hH'
    X hX256 le_rfl c₀ κ₀ hc₀ hκ₀ hκ₀le hXt hXt2 hXsmall

end Sladkey
end DirichletDivisor
