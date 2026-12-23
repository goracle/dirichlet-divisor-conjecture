module

public import DirichletDivisor.FrequencyLocalized.MordellEConstructorBitWidth

@[expose] public section

set_option linter.style.whitespace false

/-!
# Bit-width propagation through Gaussian fixed-point arithmetic

The integer coordinates of a GFx.mulR output are rounded bilinear forms:
a.re*b.re - a.im*b.im and a.re*b.im + a.im*b.re. The existing
positive-divisor rounding lemma shows that the final quotient cannot be
larger in absolute value than its numerator. Thus one rounded multiplication
adds at most the two input coordinate widths plus one carry bit.

This file propagates that bound through multiplicative chains. It also
bounds the exact sumFx accumulation by charging the number of summands
through its binary width, rather than adding one bit at every addition.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Width budget for a rounded Gaussian product with input coordinate
widths A and B. -/
def mordellGFxMulBitBudget (A B : ℕ) : ℕ := A + B + 1

/-- The sum of two naturals of width at most A has width at most A+1. -/
theorem mordellNatAddSameBudget_fits
    (x y A : ℕ) (hx : x < 2 ^ A) (hy : y < 2 ^ A) :
    x + y < 2 ^ (A + 1) := by
  calc
    x + y < 2 ^ A + 2 ^ A := Nat.add_lt_add hx hy
    _ = 2 ^ (A + 1) := by
      rw [pow_succ]
      ring

/-- Integer absolute values satisfy the usual triangle inequality. -/
theorem mordellIntNatAbs_add_le (x y : ℤ) :
    (x + y).natAbs ≤ x.natAbs + y.natAbs := by
  have h : ((x + y).natAbs : ℝ) ≤
      (x.natAbs : ℝ) + (y.natAbs : ℝ) := by
    rw [mordellIntNatAbsCast, Int.cast_add,
      mordellIntNatAbsCast, mordellIntNatAbsCast]
    exact abs_add_le _ _
  exact_mod_cast h

/-- Integer absolute values satisfy the subtraction triangle inequality. -/
theorem mordellIntNatAbs_sub_le (x y : ℤ) :
    (x - y).natAbs ≤ x.natAbs + y.natAbs := by
  have h : ((x - y).natAbs : ℝ) ≤
      (x.natAbs : ℝ) + (y.natAbs : ℝ) := by
    rw [mordellIntNatAbsCast, Int.cast_sub,
      mordellIntNatAbsCast, mordellIntNatAbsCast]
    simpa only [sub_eq_add_neg, abs_neg] using
      (abs_add_le (x : ℝ) (-(y : ℝ)))
  exact_mod_cast h

/-- The difference of two products with coordinate widths A and B
fits in A+B+1 bits. -/
theorem mordellIntSubMul_fits
    (a b c d : ℤ) (A B : ℕ)
    (ha : a.natAbs < 2 ^ A) (hb : b.natAbs < 2 ^ B)
    (hc : c.natAbs < 2 ^ A) (hd : d.natAbs < 2 ^ B) :
    (a * b - c * d).natAbs < 2 ^ (A + B + 1) := by
  have hab := mordellIntMul_fits a b A B ha hb
  have hcd := mordellIntMul_fits c d A B hc hd
  have hadd := mordellNatAddSameBudget_fits
    (a * b).natAbs (c * d).natAbs (A + B) hab hcd
  exact (mordellIntNatAbs_sub_le (a * b) (c * d)).trans_lt hadd

/-- The sum of two products with coordinate widths A and B fits in
A+B+1 bits. -/
theorem mordellIntAddMul_fits
    (a b c d : ℤ) (A B : ℕ)
    (ha : a.natAbs < 2 ^ A) (hb : b.natAbs < 2 ^ B)
    (hc : c.natAbs < 2 ^ A) (hd : d.natAbs < 2 ^ B) :
    (a * b + c * d).natAbs < 2 ^ (A + B + 1) := by
  have hab := mordellIntMul_fits a b A B ha hb
  have hcd := mordellIntMul_fits c d A B hc hd
  have hadd := mordellNatAddSameBudget_fits
    (a * b).natAbs (c * d).natAbs (A + B) hab hcd
  exact (mordellIntNatAbs_add_le (a * b) (c * d)).trans_lt hadd

/-- The power-of-two rounded division in GFx.mulR is the same operation
as rdivG with divisor 2^p. -/
theorem mordellRdiv_eq_rdivG (x : ℤ) (p : ℕ) :
    GFx.rdiv x p = GFx.rdivG x (2 ^ p) := by
  unfold GFx.rdiv GFx.rdivG
  have hden : (2 ^ (p + 1) : ℤ) = 2 * (2 ^ p : ℤ) := by
    rw [pow_succ]
    ring
  rw [hden]

/-- The fixed-point power-of-two rounding cannot increase integer
absolute value. -/
theorem mordellRdiv_natAbs_le (x : ℤ) (p : ℕ) :
    (GFx.rdiv x p).natAbs ≤ x.natAbs := by
  rw [mordellRdiv_eq_rdivG]
  exact mordellRdivG_natAbs_le x (2 ^ p) (by positivity)

/-- The real coordinate of a rounded Gaussian product has the advertised
width bound. -/
theorem mordellGFxMulR_re_fits
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (haRe : a.re.natAbs < 2 ^ A) (haIm : a.im.natAbs < 2 ^ A)
    (hbRe : b.re.natAbs < 2 ^ B) (hbIm : b.im.natAbs < 2 ^ B) :
    (GFx.mulR p a b).re.natAbs < 2 ^ mordellGFxMulBitBudget A B := by
  change (GFx.rdiv (a.re * b.re - a.im * b.im) p).natAbs <
    2 ^ mordellGFxMulBitBudget A B
  exact (mordellRdiv_natAbs_le _ p).trans_lt
    (by
      simpa [mordellGFxMulBitBudget] using
        mordellIntSubMul_fits a.re b.re a.im b.im A B
          haRe hbRe haIm hbIm)

/-- The imaginary coordinate of a rounded Gaussian product has the
advertised width bound. -/
theorem mordellGFxMulR_im_fits
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (haRe : a.re.natAbs < 2 ^ A) (haIm : a.im.natAbs < 2 ^ A)
    (hbRe : b.re.natAbs < 2 ^ B) (hbIm : b.im.natAbs < 2 ^ B) :
    (GFx.mulR p a b).im.natAbs < 2 ^ mordellGFxMulBitBudget A B := by
  change (GFx.rdiv (a.re * b.im + a.im * b.re) p).natAbs <
    2 ^ mordellGFxMulBitBudget A B
  exact (mordellRdiv_natAbs_le _ p).trans_lt
    (by
      simpa [mordellGFxMulBitBudget] using
        mordellIntAddMul_fits a.re b.im a.im b.re A B
          haRe hbIm haIm hbRe)

/-- Both output coordinates of GFx.mulR satisfy the same width bound. -/
theorem mordellGFxMulR_fits
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (haRe : a.re.natAbs < 2 ^ A) (haIm : a.im.natAbs < 2 ^ A)
    (hbRe : b.re.natAbs < 2 ^ B) (hbIm : b.im.natAbs < 2 ^ B) :
    (GFx.mulR p a b).re.natAbs < 2 ^ mordellGFxMulBitBudget A B ∧
    (GFx.mulR p a b).im.natAbs < 2 ^ mordellGFxMulBitBudget A B := by
  exact ⟨mordellGFxMulR_re_fits p a b A B haRe haIm hbRe hbIm,
    mordellGFxMulR_im_fits p a b A B haRe haIm hbRe hbIm⟩

/-- Coordinate width after n rounded multiplications by factors whose
coordinates each have width at most B. -/
def mordellGFxChainBitBudget (A B n : ℕ) : ℕ :=
  A + n * (B + 1)

theorem mordellGFxChainBitBudget_succ (A B n : ℕ) :
    mordellGFxChainBitBudget A B (n + 1) =
      mordellGFxMulBitBudget (mordellGFxChainBitBudget A B n) B := by
  simp only [mordellGFxChainBitBudget, mordellGFxMulBitBudget]
  ring

/-- Propagate coordinate widths through the actual recursive GFx.chainFx
constructor. Every rounded multiplication adds the factor width and one
carry bit. -/
theorem mordellGFxChain_fits
    (p : ℕ) (ch : ℕ → GFx) (T0 : GFx) (A B N : ℕ)
    (hT0Re : T0.re.natAbs < 2 ^ A)
    (hT0Im : T0.im.natAbs < 2 ^ A)
    (hch : ∀ n < N,
      (ch n).re.natAbs < 2 ^ B ∧ (ch n).im.natAbs < 2 ^ B) :
    ∀ n ≤ N,
      (GFx.chainFx p ch T0 n).re.natAbs <
          2 ^ mordellGFxChainBitBudget A B n ∧
      (GFx.chainFx p ch T0 n).im.natAbs <
          2 ^ mordellGFxChainBitBudget A B n := by
  intro n
  induction n with
  | zero =>
      intro _
      simpa [GFx.chainFx, mordellGFxChainBitBudget] using
        (show T0.re.natAbs < 2 ^ A ∧ T0.im.natAbs < 2 ^ A from
          ⟨hT0Re, hT0Im⟩)
  | succ n ih =>
      intro hn
      have hnN : n < N := by omega
      have hprev := ih (by omega)
      have hfactor := hch n hnN
      have hmul := mordellGFxMulR_fits p
        (GFx.chainFx p ch T0 n) (ch n)
        (mordellGFxChainBitBudget A B n) B
        hprev.1 hprev.2 hfactor.1 hfactor.2
      simpa only [GFx.chainFx, mordellGFxChainBitBudget_succ] using hmul

/-- Exact coordinate formulas for the recursively accumulated sumFx. -/
theorem mordellGFxSumFx_re_eq (f : ℕ → GFx) (N : ℕ) :
    (GFx.sumFx f N).re = ∑ m ∈ Finset.range N, (f m).re := by
  induction N with
  | zero => simp [GFx.sumFx, GFx.gzero]
  | succ N ih =>
      simp [GFx.sumFx, GFx.add, ih, Finset.sum_range_succ]

theorem mordellGFxSumFx_im_eq (f : ℕ → GFx) (N : ℕ) :
    (GFx.sumFx f N).im = ∑ m ∈ Finset.range N, (f m).im := by
  induction N with
  | zero => simp [GFx.sumFx, GFx.gzero]
  | succ N ih =>
      simp [GFx.sumFx, GFx.add, ih, Finset.sum_range_succ]

/-- The natural absolute value of an integer sum is bounded by the sum
of the natural absolute values. -/
theorem mordellIntNatAbs_sum_range_le (f : ℕ → ℤ) (N : ℕ) :
    (∑ m ∈ Finset.range N, f m).natAbs ≤
      ∑ m ∈ Finset.range N, (f m).natAbs := by
  induction N with
  | zero => simp
  | succ N ih =>
      rw [Finset.sum_range_succ, Finset.sum_range_succ]
      exact (mordellIntNatAbs_add_le _ _).trans
        (Nat.add_le_add_right ih _)

/-- A sum of N integer words, each of width at most W, has width at
most W + bitWidth(N). This uses the count of summands, not an O(N)-bit
recurrence from repeated one-bit carry bounds. -/
theorem mordellNatSumRange_fits
    (f : ℕ → ℤ) (N W : ℕ)
    (hf : ∀ m < N, (f m).natAbs < 2 ^ W) :
    (∑ m ∈ Finset.range N, (f m).natAbs) <
      2 ^ (W + mordellNatBitWidth N) := by
  have hsum : (∑ m ∈ Finset.range N, (f m).natAbs) ≤
      N * 2 ^ W := by
    calc
      (∑ m ∈ Finset.range N, (f m).natAbs) ≤
          ∑ m ∈ Finset.range N, 2 ^ W := by
            apply Finset.sum_le_sum
            intro m hm
            exact Nat.le_of_lt (hf m (Finset.mem_range.mp hm))
      _ = N * 2 ^ W := by simp
  have hN := mordellNatBitWidth_spec N
  have hmul : N * 2 ^ W <
      2 ^ mordellNatBitWidth N * 2 ^ W :=
    Nat.mul_lt_mul_of_pos_right hN (by positivity)
  calc
    (∑ m ∈ Finset.range N, (f m).natAbs) ≤ N * 2 ^ W := hsum
    _ < 2 ^ mordellNatBitWidth N * 2 ^ W := hmul
    _ = 2 ^ (mordellNatBitWidth N + W) := by rw [← pow_add]
    _ = 2 ^ (W + mordellNatBitWidth N) := by
      rw [Nat.add_comm]

/-- Width propagation through the exact coordinate-wise addition in
GFx.sumFx. -/
theorem mordellGFxSumFx_fits
    (f : ℕ → GFx) (N W : ℕ)
    (hf : ∀ m < N,
      (f m).re.natAbs < 2 ^ W ∧ (f m).im.natAbs < 2 ^ W) :
    (GFx.sumFx f N).re.natAbs <
        2 ^ (W + mordellNatBitWidth N) ∧
    (GFx.sumFx f N).im.natAbs <
        2 ^ (W + mordellNatBitWidth N) := by
  constructor
  · rw [mordellGFxSumFx_re_eq]
    exact (mordellIntNatAbs_sum_range_le
      (fun m => (f m).re) N).trans_lt
        (mordellNatSumRange_fits
          (fun m => (f m).re) N W (fun m hm => (hf m hm).1))
  · rw [mordellGFxSumFx_im_eq]
    exact (mordellIntNatAbs_sum_range_le
      (fun m => (f m).im) N).trans_lt
        (mordellNatSumRange_fits
          (fun m => (f m).im) N W (fun m hm => (hf m hm).2))

end ThreeTen
end DirichletDivisor
