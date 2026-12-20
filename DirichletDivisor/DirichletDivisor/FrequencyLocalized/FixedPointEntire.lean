module

public import DirichletDivisor.FrequencyLocalized.FixedPointWatson
public import DirichletDivisor.FrequencyLocalized.MordellMoments
public import DirichletDivisor.FrequencyLocalized.MordellEntireEps

@[expose] public section

set_option linter.style.whitespace false

/-!
# The entire-series regime as two multiplicative chains

`entireApprox σ v m = ∑_{n<2M} lin^n/n! · gaussMoment σ n` with `M = ⌈2w⌉ + m`, `w = πv²/σ`.
Using `lin² = rate² = i(2πv)²` and `M_{n+2} = (n+1)/(2πσ) M_n`,
`term_{n+2} = term_n · (2 i w/(n+2))`.  So the even and odd subsequences are chains with ratios
`i w/(k+1)` and `2 i w/(2k+3)`.  Ratios may exceed `1` here, so we prove a general chain-error
lemma: with `‖c‖ ≤ C`, `‖T‖ ≤ B`, step error `≤ γ`, the error after `m` steps is at most
`(C+γ+1)^m (α + m (Bγ + 2^{-p}))`.  This is exponential in `m`, which costs `O(m log C)`
extra bits of working precision, polylogarithmic here.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

namespace GFx

theorem chain_error_gen (p : ℕ) (T : ℕ → ℂ) (Th : ℕ → GFx) (c : ℕ → ℂ) (ch : ℕ → GFx) (N : ℕ)
    (B C γ α : ℝ)
    (hT : ∀ m < N, T (m + 1) = T m * c m)
    (hTh : ∀ m < N, Th (m + 1) = mulR p (Th m) (ch m))
    (hB : ∀ m ≤ N, ‖T m‖ ≤ B)
    (hc : ∀ m < N, ‖c m‖ ≤ C)
    (hch : ∀ m < N, ‖val p (ch m) - c m‖ ≤ γ)
    (hγ0 : 0 ≤ γ) (hC0 : 0 ≤ C) (hB0 : 0 ≤ B)
    (h0 : ‖val p (Th 0) - T 0‖ ≤ α) (hα0 : 0 ≤ α) :
    ∀ m, m ≤ N →
      ‖val p (Th m) - T m‖ ≤
        (C + γ + 1) ^ m * (α + (m : ℝ) * (B * γ + 1 / 2 ^ p)) := by
  have hδ : (0 : ℝ) ≤ 1 / 2 ^ p := by positivity
  have hβ0 : 0 ≤ B * γ + 1 / 2 ^ p := by positivity
  have hlam1 : (1 : ℝ) ≤ C + γ + 1 := by linarith
  intro m
  induction m with
  | zero =>
    intro _
    simpa using h0
  | succ m ih =>
    intro hm
    have hmN : m < N := hm
    have hEm := ih (le_of_lt hmN)
    set β : ℝ := B * γ + 1 / 2 ^ p with hβ
    set lam : ℝ := C + γ + 1 with hlam
    set Em : ℝ := lam ^ m * (α + (m : ℝ) * β) with hEmdef
    have hEm0 : 0 ≤ Em := by rw [hEmdef]; positivity
    have he0 : 0 ≤ ‖val p (Th m) - T m‖ := norm_nonneg _
    have hval : ‖val p (Th m)‖ ≤ B + Em := by
      calc ‖val p (Th m)‖ = ‖T m + (val p (Th m) - T m)‖ := by congr 1; ring
        _ ≤ ‖T m‖ + ‖val p (Th m) - T m‖ := norm_add_le _ _
        _ ≤ B + Em := add_le_add (hB m (le_of_lt hmN)) hEm
    have hr := mulR_error p (Th m) (ch m)
    have hsplit : val p (Th m) * val p (ch m) - T m * c m =
        val p (Th m) * (val p (ch m) - c m) + (val p (Th m) - T m) * c m := by ring
    have hsec : ‖val p (Th m) * val p (ch m) - T m * c m‖ ≤
        (B + Em) * γ + Em * C := by
      rw [hsplit]
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [norm_mul]
        exact mul_le_mul hval (hch m hmN) (norm_nonneg _) (by positivity)
      · rw [norm_mul]
        exact mul_le_mul hEm (hc m hmN) (norm_nonneg _) hEm0
    rw [hTh m hmN, hT m hmN]
    have hstep : ‖val p (mulR p (Th m) (ch m)) - T m * c m‖ ≤
        1 / 2 ^ p + ((B + Em) * γ + Em * C) := by
      calc ‖val p (mulR p (Th m) (ch m)) - T m * c m‖
          ≤ ‖val p (mulR p (Th m) (ch m)) - val p (Th m) * val p (ch m)‖ +
            ‖val p (Th m) * val p (ch m) - T m * c m‖ :=
            norm_sub_le_norm_sub_add_norm_sub _ _ _
        _ ≤ _ := add_le_add hr hsec
    refine hstep.trans ?_
    have h1 : 1 / 2 ^ p + ((B + Em) * γ + Em * C) = (C + γ) * Em + β := by
      rw [hβ]; ring
    rw [h1]
    have h2 : (C + γ) * Em ≤ lam * Em :=
      mul_le_mul_of_nonneg_right (by rw [hlam]; linarith) hEm0
    have h3 : β ≤ lam ^ (m + 1) * β :=
      le_mul_of_one_le_left hβ0 (one_le_pow₀ hlam1)
    have h4 : lam * Em + lam ^ (m + 1) * β = lam ^ (m + 1) * (α + ((m + 1 : ℕ) : ℝ) * β) := by
      rw [hEmdef]; push_cast; ring
    linarith

end GFx

/-- The `n`-th summand of `entireApprox`. -/
noncomputable def entireTerm (σ v : ℝ) (n : ℕ) : ℂ :=
  (mordellLin v) ^ n / ((n.factorial : ℕ) : ℂ) * (gaussMoment σ n : ℂ)

theorem entireApprox_eq_sum (σ v : ℝ) (m : ℕ) :
    entireApprox σ v m =
      ∑ n ∈ range (2 * (⌈2 * mordellW σ v⌉₊ + m)), entireTerm σ v n := rfl

theorem entireTerm_succ_succ (σ v : ℝ) (hσ : 0 < σ) (n : ℕ) :
    entireTerm σ v (n + 2) =
      entireTerm σ v n * (2 * Complex.I * (mordellW σ v : ℂ) / ((n : ℂ) + 2)) := by
  have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hσc : (σ : ℂ) ≠ 0 := by exact_mod_cast hσ.ne'
  have hn1 : ((n : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero n
  have hn2 : ((n : ℂ) + 2) ≠ 0 := by exact_mod_cast (by omega : n + 2 ≠ 0)
  have hf : ((n.factorial : ℕ) : ℂ) ≠ 0 := by exact_mod_cast Nat.factorial_ne_zero n
  have hfac : (((n + 2).factorial : ℕ) : ℂ) =
      ((n : ℂ) + 2) * (((n : ℂ) + 1) * ((n.factorial : ℕ) : ℂ)) := by
    rw [Nat.factorial_succ, Nat.factorial_succ]
    push_cast
    ring
  have hlin2 : (mordellLin v) ^ 2 = ((2 * Real.pi * v : ℝ) : ℂ) ^ 2 * Complex.I := by
    rw [mordellLin_eq_neg_S, neg_sq, mordellRate_sq]
  have hM := gaussMoment_succ_succ σ hσ n
  unfold entireTerm mordellW
  rw [hM, hfac, pow_add, hlin2]
  push_cast
  field_simp

theorem entireTerm_zero (σ v : ℝ) : entireTerm σ v 0 = (gaussMoment σ 0 : ℂ) := by
  simp [entireTerm]

theorem entireTerm_one (σ v : ℝ) : entireTerm σ v 1 = mordellLin v * (gaussMoment σ 1 : ℂ) := by
  simp [entireTerm]

/-- Even subsequence as a chain with ratio `i w/(k+1)`. -/
theorem entireTerm_even_succ (σ v : ℝ) (hσ : 0 < σ) (k : ℕ) :
    entireTerm σ v (2 * (k + 1)) =
      entireTerm σ v (2 * k) * (Complex.I * (mordellW σ v : ℂ) / ((k : ℂ) + 1)) := by
  have h := entireTerm_succ_succ σ v hσ (2 * k)
  rw [show 2 * (k + 1) = 2 * k + 2 by ring, h]
  congr 1
  have hk : ((k : ℂ) + 1) ≠ 0 := by exact_mod_cast Nat.succ_ne_zero k
  push_cast
  field_simp

/-- Odd subsequence as a chain with ratio `2 i w/(2k+3)`. -/
theorem entireTerm_odd_succ (σ v : ℝ) (hσ : 0 < σ) (k : ℕ) :
    entireTerm σ v (2 * (k + 1) + 1) =
      entireTerm σ v (2 * k + 1) *
        (2 * Complex.I * (mordellW σ v : ℂ) / (2 * (k : ℂ) + 3)) := by
  have h := entireTerm_succ_succ σ v hσ (2 * k + 1)
  rw [show 2 * (k + 1) + 1 = (2 * k + 1) + 2 by ring, h]
  congr 1
  push_cast
  ring_nf

theorem sum_range_two_mul (f : ℕ → ℂ) (M : ℕ) :
    ∑ n ∈ range (2 * M), f n = ∑ k ∈ range M, (f (2 * k) + f (2 * k + 1)) := by
  induction M with
  | zero => simp
  | succ M ih =>
    rw [show 2 * (M + 1) = 2 * M + 1 + 1 by ring, Finset.sum_range_succ,
      Finset.sum_range_succ, ih, Finset.sum_range_succ]
    ring

theorem entireApprox_even_odd (σ v : ℝ) (m : ℕ) :
    entireApprox σ v m =
      ∑ k ∈ range (⌈2 * mordellW σ v⌉₊ + m),
        (entireTerm σ v (2 * k) + entireTerm σ v (2 * k + 1)) := by
  rw [entireApprox_eq_sum, sum_range_two_mul]

/-! ### Fixed-point evaluation of the two chains -/

/-- Named ratios (real form) of the even/odd chains. -/
noncomputable def entireRatioE (w : ℝ) (k : ℕ) : ℂ :=
  Complex.I * ((w / ((k : ℝ) + 1) : ℝ) : ℂ)

noncomputable def entireRatioO (w : ℝ) (k : ℕ) : ℂ :=
  Complex.I * ((2 * w / (2 * (k : ℝ) + 3) : ℝ) : ℂ)

theorem entireTerm_even_succ' (σ v : ℝ) (hσ : 0 < σ) (k : ℕ) :
    entireTerm σ v (2 * (k + 1)) =
      entireTerm σ v (2 * k) * entireRatioE (mordellW σ v) k := by
  rw [entireTerm_even_succ σ v hσ k]
  congr 1
  unfold entireRatioE
  push_cast
  ring

theorem entireTerm_odd_succ' (σ v : ℝ) (hσ : 0 < σ) (k : ℕ) :
    entireTerm σ v (2 * (k + 1) + 1) =
      entireTerm σ v (2 * k + 1) * entireRatioO (mordellW σ v) k := by
  rw [entireTerm_odd_succ σ v hσ k]
  congr 1
  unfold entireRatioO
  push_cast
  ring

theorem norm_entireRatioE_le (w : ℝ) (hw : 0 ≤ w) (k : ℕ) : ‖entireRatioE w k‖ ≤ w := by
  unfold entireRatioE
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (by positivity)]
  exact div_le_self hw (by linarith)

theorem norm_entireRatioO_le (w : ℝ) (hw : 0 ≤ w) (k : ℕ) : ‖entireRatioO w k‖ ≤ w := by
  unfold entireRatioO
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  rw [norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (by positivity)]
  rw [div_le_iff₀ (by positivity)]
  nlinarith [mul_nonneg hw hk]

theorem norm_entireTerm (σ v : ℝ) (n : ℕ) : ‖entireTerm σ v n‖ = mordellTN σ v n :=
  norm_mordellSeriesTerm σ v n

namespace GFx

/-- Purely imaginary fixed-point number `i x / 2^p`. -/
def imagG (x : ℤ) : GFx := ⟨0, x⟩

/-- The fixed-point chain `T̂ 0 = T0`, `T̂ (m+1) = T̂ m · ĉ m`. -/
def chainFx (p : ℕ) (ch : ℕ → GFx) (T0 : GFx) : ℕ → GFx
  | 0 => T0
  | m + 1 => mulR p (chainFx p ch T0 m) (ch m)

/-- Error of one rounded ratio `i X/(d 2^p)` against `i x / D`. -/
theorem ratioFx_error (p : ℕ) (X d : ℤ) (hd : 0 < d) (x ε D : ℝ) (hD : (d : ℝ) = D)
    (hX : |(X : ℝ) / 2 ^ p - x| ≤ ε) :
    ‖val p (imagG (rdivG X d)) - Complex.I * ((x / D : ℝ) : ℂ)‖ ≤ 1 / 2 ^ (p + 1) + ε / D := by
  subst hD
  have h1 := rdivG_error X d hd
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have hv : val p (imagG (rdivG X d)) - Complex.I * ((x / (d : ℝ) : ℝ) : ℂ) =
      Complex.I * ((((rdivG X d : ℤ) : ℝ) / 2 ^ p - x / d : ℝ) : ℂ) := by
    show Complex.mk (((0 : ℤ) : ℝ) / 2 ^ p) (((rdivG X d : ℤ) : ℝ) / 2 ^ p) -
      Complex.I * ((x / (d : ℝ) : ℝ) : ℂ) =
      Complex.I * ((((rdivG X d : ℤ) : ℝ) / 2 ^ p - x / d : ℝ) : ℂ)
    generalize ((rdivG X d : ℤ) : ℝ) / 2 ^ p = a
    generalize x / (d : ℝ) = b
    apply Complex.ext <;> simp
  rw [hv, norm_mul, Complex.norm_I, one_mul, Complex.norm_real, Real.norm_eq_abs]
  have key : (((rdivG X d : ℤ) : ℝ) / 2 ^ p - x / d) =
      (((rdivG X d : ℤ) : ℝ) - (X : ℝ) / d) / 2 ^ p + ((X : ℝ) / 2 ^ p - x) / d := by
    ring
  rw [key]
  refine (abs_add_le _ _).trans ?_
  rw [abs_div, abs_div, abs_of_pos hp, abs_of_pos hd']
  have a1 : |((rdivG X d : ℤ) : ℝ) - (X : ℝ) / d| / 2 ^ p ≤ 1 / 2 ^ (p + 1) := by
    calc |((rdivG X d : ℤ) : ℝ) - (X : ℝ) / d| / 2 ^ p ≤ (1 / 2) / 2 ^ p := by gcongr
      _ = 1 / 2 ^ (p + 1) := by rw [pow_succ]; field_simp
  have a2 : |(X : ℝ) / 2 ^ p - x| / d ≤ ε / d := by gcongr
  linarith

/-- Fixed-point value of `∑_{k<K} (even chain k + odd chain k)`. -/
def entireFx (p : ℕ) (wFx : ℤ) (E0 O0 : GFx) (K : ℕ) : GFx :=
  sumFx (fun k =>
    add (chainFx p (fun j => imagG (rdivG wFx ((j : ℤ) + 1))) E0 k)
      (chainFx p (fun j => imagG (rdivG (2 * wFx) (2 * (j : ℤ) + 3))) O0 k)) K

end GFx

open GFx in
/-- **Entire-series evaluation error.**  Given a fixed-point approximation `wFx/2^p` of
`w = πv²/σ` (error `εw`) and approximations `E0 ≈ term 0`, `O0 ≈ term 1` (error `α`), the integer
program `entireFx` approximates `entireApprox σ v m`. -/
theorem entireFx_error (p : ℕ) (σ v : ℝ) (hσ : 0 < σ) (m : ℕ)
    (wFx : ℤ) (εw : ℝ) (hw : |(wFx : ℝ) / 2 ^ p - mordellW σ v| ≤ εw)
    (E0 O0 : GFx) (α : ℝ) (hα0 : 0 ≤ α)
    (hE0 : ‖val p E0 - entireTerm σ v 0‖ ≤ α) (hO0 : ‖val p O0 - entireTerm σ v 1‖ ≤ α) :
    ‖val p (entireFx p wFx E0 O0 (⌈2 * mordellW σ v⌉₊ + m)) - entireApprox σ v m‖ ≤
      2 * ((⌈2 * mordellW σ v⌉₊ + m : ℕ) : ℝ) *
        ((mordellW σ v + (1 / 2 ^ (p + 1) + εw) + 1) ^ (⌈2 * mordellW σ v⌉₊ + m) *
          (α + ((⌈2 * mordellW σ v⌉₊ + m : ℕ) : ℝ) *
            (mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 ^ (p + 1) + εw)
              + 1 / 2 ^ p))) := by
  have hw0 : 0 ≤ mordellW σ v := mordellW_nonneg σ v hσ
  have hε0 : 0 ≤ εw := le_trans (abs_nonneg _) hw
  have hγ0 : 0 ≤ 1 / 2 ^ (p + 1) + εw := add_nonneg (by positivity) hε0
  have hA0 : 0 ≤ mordellAmp σ v := by
    unfold mordellAmp
    exact le_trans (by positivity : (0 : ℝ) ≤ 1 / (2 * Real.sqrt σ)) (le_max_left _ _)
  have hB0 : 0 ≤ mordellAmp σ v * Real.exp (mordellW σ v) :=
    mul_nonneg hA0 (Real.exp_pos _).le
  have hBe : ∀ j : ℕ, mordellTN σ v (2 * j) ≤ mordellAmp σ v * Real.exp (mordellW σ v) ∧
      mordellTN σ v (2 * j + 1) ≤ mordellAmp σ v * Real.exp (mordellW σ v) := by
    intro j
    have h := Real.pow_div_factorial_le_exp (mordellW σ v) hw0 j
    exact ⟨(mordellTN_even_le σ v hσ j).trans (mul_le_mul_of_nonneg_left h hA0),
      (mordellTN_odd_le σ v hσ j).trans (mul_le_mul_of_nonneg_left h hA0)⟩
  rw [GFx.entireFx, GFx.val_sumFx, entireApprox_even_odd, ← Finset.sum_sub_distrib]
  generalize hK : ⌈2 * mordellW σ v⌉₊ + m = K
  -- ratio errors
  have hchE : ∀ k : ℕ, ‖val p (imagG (rdivG wFx ((k : ℤ) + 1))) - entireRatioE (mordellW σ v) k‖ ≤
      1 / 2 ^ (p + 1) + εw := by
    intro k
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have h := ratioFx_error p wFx ((k : ℤ) + 1) (by positivity) (mordellW σ v) εw
      ((k : ℝ) + 1) (by push_cast; ring) hw
    unfold entireRatioE
    refine h.trans ?_
    have : εw / ((k : ℝ) + 1) ≤ εw := div_le_self hε0 (by linarith)
    linarith
  have hchO : ∀ k : ℕ, ‖val p (imagG (rdivG (2 * wFx) (2 * (k : ℤ) + 3))) -
      entireRatioO (mordellW σ v) k‖ ≤ 1 / 2 ^ (p + 1) + εw := by
    intro k
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have hX : |((2 * wFx : ℤ) : ℝ) / 2 ^ p - 2 * mordellW σ v| ≤ 2 * εw := by
      have e : ((2 * wFx : ℤ) : ℝ) / 2 ^ p - 2 * mordellW σ v =
          2 * ((wFx : ℝ) / 2 ^ p - mordellW σ v) := by push_cast; ring
      rw [e, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      linarith
    have h := ratioFx_error p (2 * wFx) (2 * (k : ℤ) + 3) (by positivity)
      (2 * mordellW σ v) (2 * εw) (2 * (k : ℝ) + 3) (by push_cast; ring) hX
    unfold entireRatioO
    refine h.trans ?_
    have : 2 * εw / (2 * (k : ℝ) + 3) ≤ εw := by
      rw [div_le_iff₀ (by positivity)]
      nlinarith [mul_nonneg hε0 hk]
    linarith
  have hEven := GFx.chain_error_gen p (fun k => entireTerm σ v (2 * k))
    (GFx.chainFx p (fun j => imagG (rdivG wFx ((j : ℤ) + 1))) E0)
    (fun k => entireRatioE (mordellW σ v) k)
    (fun j => imagG (rdivG wFx ((j : ℤ) + 1))) K
    (mordellAmp σ v * Real.exp (mordellW σ v)) (mordellW σ v) (1 / 2 ^ (p + 1) + εw) α
    (fun k _ => entireTerm_even_succ' σ v hσ k)
    (fun k _ => rfl)
    (fun k _ => by
      rw [norm_entireTerm]; exact (hBe k).1)
    (fun k _ => norm_entireRatioE_le _ hw0 k)
    (fun k _ => hchE k) hγ0 hw0 hB0 (by simpa [GFx.chainFx] using hE0) hα0
  have hOdd := GFx.chain_error_gen p (fun k => entireTerm σ v (2 * k + 1))
    (GFx.chainFx p (fun j => imagG (rdivG (2 * wFx) (2 * (j : ℤ) + 3))) O0)
    (fun k => entireRatioO (mordellW σ v) k)
    (fun j => imagG (rdivG (2 * wFx) (2 * (j : ℤ) + 3))) K
    (mordellAmp σ v * Real.exp (mordellW σ v)) (mordellW σ v) (1 / 2 ^ (p + 1) + εw) α
    (fun k _ => entireTerm_odd_succ' σ v hσ k)
    (fun k _ => rfl)
    (fun k _ => by
      rw [norm_entireTerm]; exact (hBe k).2)
    (fun k _ => norm_entireRatioO_le _ hw0 k)
    (fun k _ => hchO k) hγ0 hw0 hB0 (by simpa [GFx.chainFx] using hO0) hα0
  set lam : ℝ := mordellW σ v + (1 / 2 ^ (p + 1) + εw) + 1 with hlam
  set β : ℝ := mordellAmp σ v * Real.exp (mordellW σ v) * (1 / 2 ^ (p + 1) + εw) + 1 / 2 ^ p
    with hβ
  have hlam1 : (1 : ℝ) ≤ lam := by rw [hlam]; linarith
  have hβ0 : 0 ≤ β := by rw [hβ]; positivity
  have hmono : ∀ k ≤ K, lam ^ k * (α + (k : ℝ) * β) ≤ lam ^ K * (α + (K : ℝ) * β) := by
    intro k hk
    have h1 : lam ^ k ≤ lam ^ K := pow_le_pow_right₀ hlam1 hk
    have h2 : α + (k : ℝ) * β ≤ α + (K : ℝ) * β := by
      have : (k : ℝ) ≤ K := by exact_mod_cast hk
      nlinarith
    exact mul_le_mul h1 h2 (by positivity) (by positivity)
  have hk : ∀ k ∈ Finset.range K,
      ‖val p (GFx.add (GFx.chainFx p (fun j => imagG (rdivG wFx ((j : ℤ) + 1))) E0 k)
          (GFx.chainFx p (fun j => imagG (rdivG (2 * wFx) (2 * (j : ℤ) + 3))) O0 k)) -
        (entireTerm σ v (2 * k) + entireTerm σ v (2 * k + 1))‖ ≤
        2 * (lam ^ K * (α + (K : ℝ) * β)) := by
    intro k hkK
    have hkK' : k ≤ K := (Finset.mem_range.mp hkK).le
    have e1 := (hEven k hkK').trans (hmono k hkK')
    have e2 := (hOdd k hkK').trans (hmono k hkK')
    rw [GFx.val_add]
    calc _ = ‖(val p (GFx.chainFx p (fun j => imagG (rdivG wFx ((j : ℤ) + 1))) E0 k) -
            entireTerm σ v (2 * k)) +
          (val p (GFx.chainFx p (fun j => imagG (rdivG (2 * wFx) (2 * (j : ℤ) + 3))) O0 k) -
            entireTerm σ v (2 * k + 1))‖ := by congr 1; ring
      _ ≤ _ := (norm_add_le _ _).trans (by linarith)
  refine (norm_sum_le _ _).trans ((Finset.sum_le_sum hk).trans ?_)
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  nlinarith

end ThreeTen
end DirichletDivisor
