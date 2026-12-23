module

public import DirichletDivisor.FrequencyLocalized.MordellEWordOperationCost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Raw temporary widths for the integer Mordell E core

The output-width layer alone is not a workspace certificate.  This module
bounds the actual signed-integer temporaries created by the source-level
implementations of GFx.mulR and rdivG, including bilinear products, rounded
numerators, dyadic divisors, and the division numerator/denominator.

It also supplies prefix-sum bounds: every intermediate sumFx accumulator is
bounded using the final number of summands, not just the final accumulator.
The final section instantiates the rdivG ledger on the actual even/odd
entire-series ratios and on the rebuilt Watson factor words.
-/

namespace DirichletDivisor
namespace ThreeTen

/-! ## Elementary signed-integer width propagation -/

/-- A sum of signed integers with respective A- and B-bit magnitudes fits
in max(A,B)+1 bits. -/
theorem mordellIntAdd_fits_max
    (x y : ℤ) (A B : ℕ)
    (hx : x.natAbs < 2 ^ A) (hy : y.natAbs < 2 ^ B) :
    (x + y).natAbs < 2 ^ (max A B + 1) := by
  have hx' : x.natAbs < 2 ^ max A B :=
    lt_of_lt_of_le hx (mordellTwoPow_mono (Nat.le_max_left A B))
  have hy' : y.natAbs < 2 ^ max A B :=
    lt_of_lt_of_le hy (mordellTwoPow_mono (Nat.le_max_right A B))
  exact (mordellIntNatAbs_add_le x y).trans_lt
    (mordellNatAddSameBudget_fits x.natAbs y.natAbs
      (max A B) hx' hy')

/-- A difference of signed integers with respective A- and B-bit
magnitudes fits in max(A,B)+1 bits. -/
theorem mordellIntSub_fits_max
    (x y : ℤ) (A B : ℕ)
    (hx : x.natAbs < 2 ^ A) (hy : y.natAbs < 2 ^ B) :
    (x - y).natAbs < 2 ^ (max A B + 1) := by
  have hx' : x.natAbs < 2 ^ max A B :=
    lt_of_lt_of_le hx (mordellTwoPow_mono (Nat.le_max_left A B))
  have hy' : y.natAbs < 2 ^ max A B :=
    lt_of_lt_of_le hy (mordellTwoPow_mono (Nat.le_max_right A B))
  exact (mordellIntNatAbs_sub_le x y).trans_lt
    (mordellNatAddSameBudget_fits x.natAbs y.natAbs
      (max A B) hx' hy')

/-- Doubling an A-bit signed integer takes at most A+1 bits. -/
theorem mordellIntDouble_fits
    (x : ℤ) (A : ℕ) (hx : x.natAbs < 2 ^ A) :
    (2 * x).natAbs < 2 ^ (A + 1) := by
  have h := mordellIntAdd_fits_max x x A A hx hx
  simpa [two_mul] using h

/-! ## Every raw temporary in one rounded Gaussian multiplication -/

/-- Uniform workspace width for the literal source expression of
GFx.mulR p a b, given A- and B-bit coordinates for its inputs.

The first component covers the doubled bilinear numerators and their
rounding biases; the second covers the dyadic bias; the third covers the
shared dyadic divisor. -/
def mordellGFxMulRWorkspaceBitBudget
    (p A B : ℕ) : ℕ :=
  max
    (max (A + B + 2) (mordellIntBitWidth (2 ^ p : ℤ)))
    (mordellIntBitWidth (2 ^ (p + 1) : ℤ)) + 1

/-- Raw signed-integer temporaries created by one actual GFx.mulR call.
The conjunction includes all four coordinate products, both bilinear
numerators, both doubled-and-biased rounding numerators, the dyadic
denominator, and both returned coordinates. -/
theorem mordellGFxMulR_rawTemporaries_fits
    (p : ℕ) (a b : GFx) (A B : ℕ)
    (haRe : a.re.natAbs < 2 ^ A) (haIm : a.im.natAbs < 2 ^ A)
    (hbRe : b.re.natAbs < 2 ^ B) (hbIm : b.im.natAbs < 2 ^ B) :
    let W := mordellGFxMulRWorkspaceBitBudget p A B
    (a.re * b.re).natAbs < 2 ^ W ∧
    (a.im * b.im).natAbs < 2 ^ W ∧
    (a.re * b.im).natAbs < 2 ^ W ∧
    (a.im * b.re).natAbs < 2 ^ W ∧
    (a.re * b.re - a.im * b.im).natAbs < 2 ^ W ∧
    (a.re * b.im + a.im * b.re).natAbs < 2 ^ W ∧
    (2 * (a.re * b.re - a.im * b.im) + 2 ^ p).natAbs < 2 ^ W ∧
    (2 * (a.re * b.im + a.im * b.re) + 2 ^ p).natAbs < 2 ^ W ∧
    ((2 : ℤ) ^ (p + 1)).natAbs < 2 ^ W ∧
    (GFx.mulR p a b).re.natAbs < 2 ^ W ∧
    (GFx.mulR p a b).im.natAbs < 2 ^ W := by
  dsimp
  let W := mordellGFxMulRWorkspaceBitBudget p A B
  let X := A + B + 2
  let Y := mordellIntBitWidth (2 ^ p : ℤ)
  let Z := mordellIntBitWidth (2 ^ (p + 1) : ℤ)
  have hprodRR := mordellIntMul_fits a.re b.re A B haRe hbRe
  have hprodII := mordellIntMul_fits a.im b.im A B haIm hbIm
  have hprodRI := mordellIntMul_fits a.re b.im A B haRe hbIm
  have hprodIR := mordellIntMul_fits a.im b.re A B haIm hbRe
  have hnumRe := mordellIntSubMul_fits
    a.re b.re a.im b.im A B haRe hbRe haIm hbIm
  have hnumIm := mordellIntAddMul_fits
    a.re b.im a.im b.re A B haRe hbIm haIm hbRe
  have hdoubleRe := mordellIntDouble_fits
    (a.re * b.re - a.im * b.im) (A + B + 1) hnumRe
  have hdoubleIm := mordellIntDouble_fits
    (a.re * b.im + a.im * b.re) (A + B + 1) hnumIm
  have hbiasPow : ((2 : ℤ) ^ p).natAbs < 2 ^ Y :=
    mordellIntBitWidth_spec _
  have hden : ((2 : ℤ) ^ (p + 1)).natAbs < 2 ^ Z :=
    mordellIntBitWidth_spec _
  have hBiasRe := mordellIntAdd_fits_max
    (2 * (a.re * b.re - a.im * b.im)) ((2 : ℤ) ^ p)
    (A + B + 2) Y hdoubleRe hbiasPow
  have hBiasIm := mordellIntAdd_fits_max
    (2 * (a.re * b.im + a.im * b.re)) ((2 : ℤ) ^ p)
    (A + B + 2) Y hdoubleIm hbiasPow
  have hXW : X ≤ max (max X Y) Z + 1 := by
    exact le_trans (Nat.le_max_left X Y)
      (le_trans (Nat.le_max_left (max X Y) Z) (Nat.le_succ _))
  have hYW : Y ≤ max (max X Y) Z + 1 := by
    exact le_trans (Nat.le_max_right X Y)
      (le_trans (Nat.le_max_left (max X Y) Z) (Nat.le_succ _))
  have hZW : Z ≤ max (max X Y) Z + 1 := by
    exact le_trans (Nat.le_max_right (max X Y) Z) (Nat.le_succ _)
  have hBiasW : max X Y + 1 ≤ max (max X Y) Z + 1 := by
    exact Nat.add_le_add_right (Nat.le_max_left (max X Y) Z) 1
  have hABW : A + B ≤ max (max X Y) Z + 1 := by
    have h : A + B ≤ X := by dsimp [X]; omega
    exact h.trans hXW
  have hNumW : A + B + 1 ≤ max (max X Y) Z + 1 := by
    have h : A + B + 1 ≤ X := by dsimp [X]; omega
    exact h.trans hXW
  have hDoubleW : A + B + 2 ≤ max (max X Y) Z + 1 := by
    have h : A + B + 2 = X := by rfl
    rw [h]
    exact hXW
  have lift (z : ℤ) (C : ℕ) (hz : z.natAbs < 2 ^ C)
      (hCW : C ≤ max (max X Y) Z + 1) :
      z.natAbs < 2 ^ W := by
    exact lt_of_lt_of_le hz (mordellTwoPow_mono hCW)
  have hReBiasW := lift _ (max X Y + 1) hBiasRe hBiasW
  have hImBiasW := lift _ (max X Y + 1) hBiasIm hBiasW
  have hDenW := lift _ Z hden hZW
  have hReNumW := lift _ (A + B + 1) hnumRe hNumW
  have hImNumW := lift _ (A + B + 1) hnumIm hNumW
  have hRRW := lift _ (A + B) hprodRR hABW
  have hIIW := lift _ (A + B) hprodII hABW
  have hRIW := lift _ (A + B) hprodRI hABW
  have hIRW := lift _ (A + B) hprodIR hABW
  have hOutReSmall :
      (GFx.rdiv (a.re * b.re - a.im * b.im) p).natAbs <
        2 ^ (A + B + 1) :=
    (mordellRdiv_natAbs_le _ _).trans_lt hnumRe
  have hOutImSmall :
      (GFx.rdiv (a.re * b.im + a.im * b.re) p).natAbs <
        2 ^ (A + B + 1) :=
    (mordellRdiv_natAbs_le _ _).trans_lt hnumIm
  have hOutRe := lift _ (A + B + 1) hOutReSmall hNumW
  have hOutIm := lift _ (A + B + 1) hOutImSmall hNumW
  exact ⟨hRRW, hIIW, hRIW, hIRW, hReNumW, hImNumW,
    hReBiasW, hImBiasW, hDenW, hOutRe, hOutIm⟩

/-- A complete recursive GFx chain has a uniform raw-temporary
workspace bound. Every multiplication step uses the maximal chain output
width and the uniform factor width; the companion result gives the
coordinate bounds at every chain depth. -/
theorem mordellGFxChain_rawWorkspace_fits
    (p : ℕ) (ch : ℕ → GFx) (T0 : GFx) (A B N : ℕ)
    (hT0Re : T0.re.natAbs < 2 ^ A)
    (hT0Im : T0.im.natAbs < 2 ^ A)
    (hch : ∀ n < N,
      (ch n).re.natAbs < 2 ^ B ∧ (ch n).im.natAbs < 2 ^ B) :
    (∀ n ≤ N,
      (GFx.chainFx p ch T0 n).re.natAbs <
          2 ^ mordellGFxChainBitBudget A B N ∧
      (GFx.chainFx p ch T0 n).im.natAbs <
          2 ^ mordellGFxChainBitBudget A B N) ∧
    (∀ n, n < N →
      let W := mordellGFxMulRWorkspaceBitBudget p (mordellGFxChainBitBudget A B N) B
      ((GFx.chainFx p ch T0 n).re * (ch n).re).natAbs < 2 ^ W ∧
      ((GFx.chainFx p ch T0 n).im * (ch n).im).natAbs < 2 ^ W ∧
      ((GFx.chainFx p ch T0 n).re * (ch n).im).natAbs < 2 ^ W ∧
      ((GFx.chainFx p ch T0 n).im * (ch n).re).natAbs < 2 ^ W ∧
      ((GFx.chainFx p ch T0 n).re * (ch n).re -
        (GFx.chainFx p ch T0 n).im * (ch n).im).natAbs < 2 ^ W ∧
      ((GFx.chainFx p ch T0 n).re * (ch n).im +
        (GFx.chainFx p ch T0 n).im * (ch n).re).natAbs < 2 ^ W ∧
      (2 * ((GFx.chainFx p ch T0 n).re * (ch n).re -
        (GFx.chainFx p ch T0 n).im * (ch n).im) + 2 ^ p).natAbs < 2 ^ W ∧
      (2 * ((GFx.chainFx p ch T0 n).re * (ch n).im +
        (GFx.chainFx p ch T0 n).im * (ch n).re) + 2 ^ p).natAbs < 2 ^ W ∧
      ((2 : ℤ) ^ (p + 1)).natAbs < 2 ^ W ∧
      (GFx.mulR p (GFx.chainFx p ch T0 n) (ch n)).re.natAbs < 2 ^ W ∧
      (GFx.mulR p (GFx.chainFx p ch T0 n) (ch n)).im.natAbs < 2 ^ W) := by
  have hchain := mordellGFxChain_fits p ch T0 A B N
    hT0Re hT0Im hch
  have huniform : ∀ n ≤ N,
      mordellGFxChainBitBudget A B n ≤
        mordellGFxChainBitBudget A B N := by
    intro n hn
    unfold mordellGFxChainBitBudget
    exact Nat.add_le_add_left
      (Nat.mul_le_mul_right (B + 1) hn) A
  refine ⟨?_, ?_⟩
  · intro n hn
    have h := hchain n hn
    have hmono := mordellTwoPow_mono (huniform n hn)
    exact ⟨lt_of_lt_of_le h.1 hmono, lt_of_lt_of_le h.2 hmono⟩
  · intro n hn
    have hprev := hchain n (Nat.le_of_lt hn)
    have hfactor := hch n hn
    have hmono := mordellTwoPow_mono (huniform n (Nat.le_of_lt hn))
    exact mordellGFxMulR_rawTemporaries_fits p
      (GFx.chainFx p ch T0 n) (ch n)
      (mordellGFxChainBitBudget A B N) B
      (lt_of_lt_of_le hprev.1 hmono)
      (lt_of_lt_of_le hprev.2 hmono)
      hfactor.1 hfactor.2

/-! ## Literal rounded division and its temporaries -/

/-- Workspace width for rdivG x d when x and d have respective widths
A and B. It includes 2*x, 2*x+d, 2*d, and the integer quotient. -/
def mordellRdivGWorkspaceBitBudget (A B : ℕ) : ℕ :=
  max (A + 1) B + 1

theorem mordellRdivG_rawTemporaries_fits
    (x d : ℤ) (A B : ℕ)
    (hd : 0 < d)
    (hx : x.natAbs < 2 ^ A)
    (hdBits : d.natAbs < 2 ^ B) :
    let W := mordellRdivGWorkspaceBitBudget A B
    (2 * x).natAbs < 2 ^ W ∧
    (2 * x + d).natAbs < 2 ^ W ∧
    (2 * d).natAbs < 2 ^ W ∧
    (GFx.rdivG x d).natAbs < 2 ^ W := by
  dsimp
  let W := mordellRdivGWorkspaceBitBudget A B
  have hdoubleX := mordellIntDouble_fits x A hx
  have hdoubleD := mordellIntDouble_fits d B hdBits
  have hnum := mordellIntAdd_fits_max (2 * x) d (A + 1) B
    hdoubleX hdBits
  have hdoubleXW : A + 1 ≤ W := by
    dsimp [W, mordellRdivGWorkspaceBitBudget]
    exact le_trans (Nat.le_max_left (A + 1) B) (Nat.le_succ _)
  have hdoubleDW : B + 1 ≤ W := by
    dsimp [W, mordellRdivGWorkspaceBitBudget]
    exact Nat.add_le_add_right (Nat.le_max_right (A + 1) B) 1
  have hnumW : max (A + 1) B + 1 ≤ W := by rfl
  have hquot := mordellRdivG_fits x d A hd hx
  have hquotW : A ≤ W :=
    le_trans (Nat.le_succ A) hdoubleXW
  have lift (z : ℤ) (C : ℕ) (hz : z.natAbs < 2 ^ C)
      (hCW : C ≤ W) : z.natAbs < 2 ^ W :=
    lt_of_lt_of_le hz (mordellTwoPow_mono hCW)
  exact ⟨lift _ (A + 1) hdoubleX hdoubleXW,
    lift _ (max (A + 1) B + 1) hnum hnumW,
    lift _ (B + 1) hdoubleD hdoubleDW,
    lift _ A hquot hquotW⟩

/-! ## Intermediate sumFx accumulators -/

/-- A prefix of a sum of at most N signed words, each W bits, fits in
W+bitWidth(N) bits. This is the uniform bound needed for every recursive
sumFx accumulator, including the intermediate ones. -/
theorem mordellNatSumRange_fits_of_prefix
    (f : ℕ → ℤ) (k N W : ℕ) (hk : k ≤ N)
    (hf : ∀ m < N, (f m).natAbs < 2 ^ W) :
    (∑ m ∈ Finset.range k, (f m).natAbs) <
      2 ^ (W + mordellNatBitWidth N) := by
  have hsum :
      (∑ m ∈ Finset.range k, (f m).natAbs) ≤ k * 2 ^ W := by
    calc
      _ ≤ ∑ m ∈ Finset.range k, 2 ^ W := by
        apply Finset.sum_le_sum
        intro m hm
        exact Nat.le_of_lt (hf m (lt_of_lt_of_le
          (Finset.mem_range.mp hm) hk))
      _ = k * 2 ^ W := by simp
  have hkMul : k * 2 ^ W ≤ N * 2 ^ W :=
    Nat.mul_le_mul_right (2 ^ W) hk
  have hNWidth := mordellNatBitWidth_spec N
  have hNmul : N * 2 ^ W <
      2 ^ mordellNatBitWidth N * 2 ^ W :=
    Nat.mul_lt_mul_of_pos_right hNWidth (by positivity)
  calc
    _ ≤ k * 2 ^ W := hsum
    _ ≤ N * 2 ^ W := hkMul
    _ < 2 ^ mordellNatBitWidth N * 2 ^ W := hNmul
    _ = 2 ^ (mordellNatBitWidth N + W) := by rw [← pow_add]
    _ = 2 ^ (W + mordellNatBitWidth N) := by rw [Nat.add_comm]

/-- Every intermediate coordinate of the recursive sumFx accumulation is
bounded uniformly by the final number of summands. -/
theorem mordellGFxSumFx_prefix_fits
    (f : ℕ → GFx) (k N W : ℕ) (hk : k ≤ N)
    (hf : ∀ m < N,
      (f m).re.natAbs < 2 ^ W ∧ (f m).im.natAbs < 2 ^ W) :
    (GFx.sumFx f k).re.natAbs <
        2 ^ (W + mordellNatBitWidth N) ∧
    (GFx.sumFx f k).im.natAbs <
        2 ^ (W + mordellNatBitWidth N) := by
  constructor
  · rw [mordellGFxSumFx_re_eq]
    exact (mordellIntNatAbs_sum_range_le (fun m => (f m).re) k).trans_lt
      (mordellNatSumRange_fits_of_prefix
        (fun m => (f m).re) k N W hk
        (fun m hm => (hf m hm).1))
  · rw [mordellGFxSumFx_im_eq]
    exact (mordellIntNatAbs_sum_range_le (fun m => (f m).im) k).trans_lt
      (mordellNatSumRange_fits_of_prefix
        (fun m => (f m).im) k N W hk
        (fun m hm => (hf m hm).2))

/-! ## Actual non-GFx words entering the E core -/

/-- The doubled index and odd coefficient used by every Watson factor
construction fit the same index-width budget. -/
theorem mordellWatsonFactorIndexTemporaries_fits
    (m N : ℕ) (hm : m < N) :
    (2 * (m : ℤ)).natAbs <
        2 ^ mordellNatBitWidth (2 * N + 1) ∧
    (2 * (m : ℤ) + 1).natAbs <
        2 ^ mordellNatBitWidth (2 * N + 1) := by
  have hcap := mordellNatBitWidth_spec (2 * N + 1)
  have hdouble : (2 * (m : ℤ)).natAbs = 2 * m := by
    have heq : 2 * (m : ℤ) = ((2 * m : ℕ) : ℤ) := by push_cast; ring
    first | omega | (rw [heq]; first | rfl | simp)
  have hodd : (2 * (m : ℤ) + 1).natAbs = 2 * m + 1 := by
    have heq : 2 * (m : ℤ) + 1 = ((2 * m + 1 : ℕ) : ℤ) := by push_cast; ring
    first | omega | (rw [heq]; first | rfl | simp)
  constructor
  · rw [hdouble]
    exact lt_of_le_of_lt (by omega : 2 * m ≤ 2 * N + 1) hcap
  · rw [hodd]
    exact lt_of_le_of_lt (by omega : 2 * m + 1 ≤ 2 * N + 1) hcap

/-- Raw operand/output widths for a rebuilt Watson factor word
(2*m+1)*rhoRe. -/
theorem mordellWatsonFactorWordTemporaries_fits
    (m N : ℕ) (rhoRe : ℤ) (rhoWidth : ℕ)
    (hm : m < N)
    (hrho : rhoRe.natAbs < 2 ^ rhoWidth) :
    (2 * (m : ℤ)).natAbs <
        2 ^ mordellNatBitWidth (2 * N + 1) ∧
    (2 * (m : ℤ) + 1).natAbs <
        2 ^ mordellNatBitWidth (2 * N + 1) ∧
    ((2 * (m : ℤ) + 1) * rhoRe).natAbs <
        2 ^ mordellWatsonFactorBitBudget N rhoWidth := by
  obtain ⟨hdouble, hodd⟩ :=
    mordellWatsonFactorIndexTemporaries_fits m N hm
  have hmul := mordellIntMul_fits
    (2 * (m : ℤ) + 1) rhoRe
    (mordellNatBitWidth (2 * N + 1)) rhoWidth hodd hrho
  exact ⟨hdouble, hodd, by
    simpa [mordellWatsonFactorBitBudget, mordellIntMulBitBudget,
      Nat.add_comm] using hmul⟩

/-- Uniform index width for the actual even and odd entire-series
denominators j+1 and 2*j+3, for all j<K. -/
def mordellEntireRatioDenominatorBitBudget (K : ℕ) : ℕ :=
  mordellNatBitWidth (2 * K + 3)

theorem mordellEntireRatioDenominators_fits
    (j K : ℕ) (hj : j < K) :
    ((j : ℤ) + 1).natAbs <
        2 ^ mordellEntireRatioDenominatorBitBudget K ∧
    (2 * (j : ℤ) + 3).natAbs <
        2 ^ mordellEntireRatioDenominatorBitBudget K ∧
    0 < (j : ℤ) + 1 ∧
    0 < 2 * (j : ℤ) + 3 := by
  have hcap := mordellNatBitWidth_spec (2 * K + 3)
  have hEven : ((j : ℤ) + 1).natAbs = j + 1 := by
    have heq : (j : ℤ) + 1 = ((j + 1 : ℕ) : ℤ) := by push_cast; ring
    first | omega | (rw [heq]; first | rfl | simp)
  have hOdd : (2 * (j : ℤ) + 3).natAbs = 2 * j + 3 := by
    have heq : 2 * (j : ℤ) + 3 = ((2 * j + 3 : ℕ) : ℤ) := by push_cast; ring
    first | omega | (rw [heq]; first | rfl | simp)
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hEven]
    exact lt_of_le_of_lt (by omega : j + 1 ≤ 2 * K + 3) hcap
  · rw [hOdd]
    exact lt_of_le_of_lt (by omega : 2 * j + 3 ≤ 2 * K + 3) hcap
  · omega
  · omega

/-- Raw workspace for the even ratio construction used by entireFx. -/
theorem mordellEntireEvenRatio_rawWorkspace_fits
    (j K : ℕ) (wFx : ℤ) (wWidth : ℕ)
    (hj : j < K)
    (hw : wFx.natAbs < 2 ^ wWidth) :
    (2 * wFx).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          wWidth (mordellEntireRatioDenominatorBitBudget K) ∧
    (2 * wFx + ((j : ℤ) + 1)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          wWidth (mordellEntireRatioDenominatorBitBudget K) ∧
    (2 * ((j : ℤ) + 1)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          wWidth (mordellEntireRatioDenominatorBitBudget K) ∧
    (GFx.rdivG wFx ((j : ℤ) + 1)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          wWidth (mordellEntireRatioDenominatorBitBudget K) := by
  obtain ⟨hden, _, hpos, _⟩ :=
    mordellEntireRatioDenominators_fits j K hj
  exact mordellRdivG_rawTemporaries_fits wFx ((j : ℤ) + 1)
    wWidth (mordellEntireRatioDenominatorBitBudget K)
    hpos hw hden

/-- Raw workspace for the odd ratio construction used by entireFx. Its
numerator is the literal doubled word 2*wFx. -/
theorem mordellEntireOddRatio_rawWorkspace_fits
    (j K : ℕ) (wFx : ℤ) (wWidth : ℕ)
    (hj : j < K)
    (hw : wFx.natAbs < 2 ^ wWidth) :
    (2 * (2 * wFx)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          (wWidth + 1) (mordellEntireRatioDenominatorBitBudget K) ∧
    (2 * (2 * wFx) + (2 * (j : ℤ) + 3)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          (wWidth + 1) (mordellEntireRatioDenominatorBitBudget K) ∧
    (2 * (2 * (j : ℤ) + 3)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          (wWidth + 1) (mordellEntireRatioDenominatorBitBudget K) ∧
    (GFx.rdivG (2 * wFx) (2 * (j : ℤ) + 3)).natAbs <
        2 ^ mordellRdivGWorkspaceBitBudget
          (wWidth + 1) (mordellEntireRatioDenominatorBitBudget K) := by
  obtain ⟨_, hden, _, hpos⟩ :=
    mordellEntireRatioDenominators_fits j K hj
  have hnum := mordellIntDouble_fits wFx wWidth hw
  exact mordellRdivG_rawTemporaries_fits (2 * wFx)
    (2 * (j : ℤ) + 3) (wWidth + 1)
    (mordellEntireRatioDenominatorBitBudget K)
    hpos hnum hden

end ThreeTen
end DirichletDivisor
