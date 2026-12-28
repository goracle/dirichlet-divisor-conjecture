module

public import DirichletDivisor.FrequencyLocalized.CubicQueryWordOps
public import DirichletDivisor.FrequencyLocalized.CubicTableFFTWidth
public import DirichletDivisor.FrequencyLocalized.CubicQueryCoeffWidth
public import DirichletDivisor.FrequencyLocalized.CubicTableEntryError
public import DirichletDivisor.FrequencyLocalized.CubicTablePrecision
public import DirichletDivisor.FrequencyLocalized.CubicTableRowFx

@[expose] public section

set_option linter.style.whitespace false

/-!
# Width instances for the cubic table bit-cost theorems

`cubicQueryBitCost_le` and `tableFillBitCost_le` take the word width `W * S` as a free parameter.
Here it is instantiated with the widths proved in `CubicQueryCoeffWidth` (query words,
`e + 3` bits) and `CubicTableFFTWidth` (FFT words, `p + 2(2T+1) + clog₂(X + 2(2T+1)) + 1`
bits including sign).
-/

namespace DirichletDivisor
namespace ThreeTen

/-- Word width (bits) of the FFT states in a table row of length `2^T`. -/
def fftWordBits (T p X : ℕ) : ℕ :=
  p + 2 * (2 * T + 1) + Nat.clog 2 (X + 2 * (2 * T + 1)) + 1

/-- Word width (bits) of a query coefficient with `e` fractional bits (entries have norm ≤ 2). -/
def queryWordBits (e : ℕ) : ℕ := e + 3

/-- **Bit cost of one query** with the proved width `e + 3`: at most `40 D² · Cword (e+3)²`. -/
theorem cubicQueryBitCost_width (D Cword e : ℕ) (hD : 1 ≤ D) :
    (cubicQueryWordOps D : ℝ) * ((Cword : ℝ) * ((1 : ℝ) * (queryWordBits e : ℝ)) ^ 2) ≤
      40 * (D : ℝ) ^ 2 * ((Cword : ℝ) * ((queryWordBits e : ℝ)) ^ 2) := by
  have h := cubicQueryBitCost_le D Cword 1 (queryWordBits e) hD
  simpa using h

/-- **Bit cost of the table fill** with the proved FFT width. -/
theorem tableFillBitCost_width (M Nt q P l d rows Cword T p X : ℕ) (hM : 1 ≤ M)
    (hMN : M ^ 3 ≤ Nt) (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ)) :
    (tableFillWordOps M q P l d rows : ℝ) *
        ((Cword : ℝ) * ((1 : ℝ) * (fftWordBits T p X : ℝ)) ^ 2) ≤
      ((setupWordOps P q : ℝ) + 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) +
        105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) *
          ((inputEntryOps q l d : ℝ) + 3 * (tableFFTLog M : ℝ) + 1)) *
        ((Cword : ℝ) * ((1 : ℝ) * (fftWordBits T p X : ℝ)) ^ 2) := by
  have h := tableFillBitCost_le M Nt q P l d rows Cword 1 (fftWordBits T p X) hM hMN hrows
  simpa using h

/-- **The FFT word width is `p + O(log M)`**: for inputs of size `X ≤ M^l` (entries `k^l e(·)` with
`k ≤ M`) and `2^T ≤ 64 M`, the width is at most `p + 36 + (4 + l)·⌈log₂ M⌉`. -/
theorem fftWordBits_le (T p X M l : ℕ) (hM : 1 ≤ M) (hl : 1 ≤ l) (hT : 2 ^ T ≤ 64 * M)
    (hX : X ≤ M ^ l) :
    fftWordBits T p X ≤ p + 36 + (4 + l) * Nat.clog 2 M := by
  set c := Nat.clog 2 M with hc
  have hMc : M ≤ 2 ^ c := Nat.le_pow_clog (by norm_num) M
  have hTc : T ≤ 6 + c := by
    have h1 : 2 ^ T ≤ 2 ^ (6 + c) := by
      calc 2 ^ T ≤ 64 * M := hT
        _ ≤ 64 * 2 ^ c := by omega
        _ = 2 ^ (6 + c) := by rw [pow_add]; norm_num
    exact (Nat.pow_le_pow_iff_right (by norm_num)).1 h1
  have hT2 : T < 2 ^ T := Nat.lt_two_pow_self
  have hMl : M ≤ M ^ l := Nat.le_self_pow (by omega) M
  have h4 : 4 * T + 2 ≤ 256 * M ^ l := by
    have : 4 * T + 2 ≤ 4 * 2 ^ T := by omega
    nlinarith
  have hcl : Nat.clog 2 (X + 2 * (2 * T + 1)) ≤ 9 + l * c := by
    rw [Nat.clog_le_iff_le_pow (by norm_num)]
    have h5 : M ^ l ≤ (2 ^ c) ^ l := Nat.pow_le_pow_left hMc l
    have h6 : (2 ^ c) ^ l = 2 ^ (l * c) := by rw [← pow_mul, mul_comm]
    rw [pow_add]
    have : (2 : ℕ) ^ 9 = 512 := by norm_num
    rw [this]
    nlinarith
  unfold fftWordBits
  nlinarith

/-- **Width of every FFT state in a table row** fed by the fixed-point phase input: with phase
accuracy `≤ 1` the input norm is `≤ 2 N^l`, so all FFT states have words of at most
`fftWordBits T (q+2) (2 N^l)` bits, hence `≤ (q+2) + 36 + (4+l)⌈log₂ N⌉ + 1` when `N ≤ M`. -/
theorem fillFFT_width (q P l N T : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b)
    (hq : 5 ≤ q) (hP : 10 ≤ P) (herr : thetaRationalPhaseError q P ≤ 1)
    (w : ℕ → ZMod (2 ^ T) → GFx) (ε : ℝ) (hε : 0 ≤ ε) (hε1 : ε ≤ 1)
    (hεW : ε * (2 ^ (2 * T + 1) * ((2 * N ^ l : ℕ) : ℝ)) ≤ 1)
    (hw : ∀ n, 1 ≤ n → n ≤ T → ∀ i, ‖GFx.val (q + 2) (w n i) - TauCeti.twiddleMatrix T n i i‖ ≤ ε)
    (k : ℕ) (i : ZMod (2 ^ T)) :
    |((fxEvalMX ((fftMachinePairs T (q + 2) w).drop k) (phaseInputFx q P l N (2 ^ T) a d b) i).re : ℝ)| ≤
        2 ^ (fftWordBits T (q + 2) (2 * N ^ l)) ∧
      |((fxEvalMX ((fftMachinePairs T (q + 2) w).drop k) (phaseInputFx q P l N (2 ^ T) a d b) i).im : ℝ)| ≤
        2 ^ (fftWordBits T (q + 2) (2 * N ^ l)) := by
  have hX : ‖gfxEv (q + 2) (phaseInputFx q P l N (2 ^ T) a d b)‖ ≤ ((2 * N ^ l : ℕ) : ℝ) := by
    have h := phaseInputFx_norm_le q P l N T a d b hb hq hP
    have hN : (0 : ℝ) ≤ (N : ℝ) ^ l := by positivity
    refine h.trans ?_
    push_cast
    nlinarith
  have := fft_int_bound_pow2 T (q + 2) w ε (2 * N ^ l) hε hε1 hεW hw _ hX k i
  have hle : (2 : ℝ) ^ ((q + 2) + 2 * (2 * T + 1) + Nat.clog 2 (2 * N ^ l + 2 * (2 * T + 1))) ≤
      2 ^ (fftWordBits T (q + 2) (2 * N ^ l)) :=
    pow_le_pow_right₀ (by norm_num) (by unfold fftWordBits; omega)
  exact ⟨this.1.trans hle, this.2.trans hle⟩

/-- **Twiddle-accuracy condition as a condition on `q`** (`P = q`): `ε = thetaRationalPhaseError q q`
satisfies `ε ≤ 1` and `ε · 2^{2T+1} · 2N^l ≤ 1` as soon as `100 (q+1) 2^{2T+2} N^l ≤ 2^q`. -/
theorem twiddle_eps_of_q (q T l N : ℕ) (hq : 11 ≤ q) (hcond : 100 * (q + 1) * 2 ^ (2 * T + 2) * N ^ l ≤ 2 ^ q) :
    thetaRationalPhaseError q q ≤ 1 ∧
      thetaRationalPhaseError q q * (2 ^ (2 * T + 1) * ((2 * N ^ l : ℕ) : ℝ)) ≤ 1 := by
  have h := thetaRationalPhaseError_self_le q hq
  have hc : (100 : ℝ) * ((q : ℝ) + 1) * 2 ^ (2 * T + 2) * (N : ℝ) ^ l ≤ 2 ^ q := by exact_mod_cast hcond
  have hq0 : (0 : ℝ) < 2 ^ q := by positivity
  have hX : (0 : ℝ) ≤ (N : ℝ) ^ l := by positivity
  have hP : (0 : ℝ) ≤ 2 ^ (2 * T + 1) := by positivity
  have e1 : 100 * (((q : ℝ) + 1) / 2 ^ q) * (2 ^ (2 * T + 1) * ((2 * N ^ l : ℕ) : ℝ)) =
      100 * ((q : ℝ) + 1) * 2 ^ (2 * T + 2) * (N : ℝ) ^ l / 2 ^ q := by
    push_cast; field_simp; ring
  have e2 : 100 * ((q : ℝ) + 1) * 2 ^ (2 * T + 2) * (N : ℝ) ^ l / 2 ^ q ≤ 1 := by
    rw [div_le_one hq0]; exact hc
  have hE0 := thetaRationalPhaseError_nonneg q q
  have hX2 : (0 : ℝ) ≤ 2 ^ (2 * T + 1) * ((2 * N ^ l : ℕ) : ℝ) := by positivity
  have hmain : thetaRationalPhaseError q q * (2 ^ (2 * T + 1) * ((2 * N ^ l : ℕ) : ℝ)) ≤ 1 :=
    (mul_le_mul_of_nonneg_right h hX2).trans (by rw [e1]; exact e2)
  refine ⟨?_, hmain⟩
  have h1 : (1 : ℝ) ≤ 2 ^ (2 * T + 1) * ((2 * N ^ l : ℕ) : ℝ) ∨ N ^ l = 0 := by
    by_cases hz : N ^ l = 0
    · exact Or.inr hz
    · left
      have : (1 : ℝ) ≤ ((2 * N ^ l : ℕ) : ℝ) := by
        have : 1 ≤ 2 * N ^ l := by omega
        exact_mod_cast this
      have h2 : (1 : ℝ) ≤ 2 ^ (2 * T + 1) := one_le_pow₀ (by norm_num)
      nlinarith
  rcases h1 with h1 | hz
  · nlinarith
  · have : (N : ℝ) ^ l = 0 := by exact_mod_cast hz
    -- N = 0 case: bound ε ≤ 100(q+1)/2^q ≤ 1
    have ht : (100 : ℝ) * ((q : ℝ) + 1) ≤ 2 ^ q := by exact_mod_cast hundred_succ_le_two_pow q hq
    have : 100 * (((q : ℝ) + 1) / 2 ^ q) ≤ 1 := by
      rw [← mul_div_assoc, div_le_one hq0]; exact ht
    linarith

/-- **FFT word width with the concrete twiddle words and `P = q`**: the only condition on `q` is
`100 (q+1) 2^{2T+2} N^l ≤ 2^q` (so `q ≥ 11` and `q = O(T + l log N + log q)`). -/
theorem fillFFT_width_q (q l N T : ℕ) (a : ℕ → ℤ) (d : ℕ) (b : ℤ) (hb : 0 < b) (hq : 11 ≤ q)
    (hcond : 100 * (q + 1) * 2 ^ (2 * T + 2) * N ^ l ≤ 2 ^ q) (k : ℕ) (i : ZMod (2 ^ T)) :
    |((fxEvalMX ((fftMachinePairs T (q + 2) (twiddleWord q q T)).drop k)
        (phaseInputFx q q l N (2 ^ T) a d b) i).re : ℝ)| ≤ 2 ^ (fftWordBits T (q + 2) (2 * N ^ l)) ∧
      |((fxEvalMX ((fftMachinePairs T (q + 2) (twiddleWord q q T)).drop k)
        (phaseInputFx q q l N (2 ^ T) a d b) i).im : ℝ)| ≤ 2 ^ (fftWordBits T (q + 2) (2 * N ^ l)) := by
  obtain ⟨h1, h2⟩ := twiddle_eps_of_q q T l N hq hcond
  exact fillFFT_width q q l N T a d b hb (by omega) (by omega) h1 (twiddleWord q q T)
    (thetaRationalPhaseError q q) (thetaRationalPhaseError_nonneg q q) h1 h2
    (fun n _ _ i => twiddleWord_error q q T n i (by omega) (by omega)) k i

/-- The fixed-point `π` word has `|piFx P| ≤ 4 · 2^P` (`P ≥ 10`). -/
theorem piFx_abs_le (P : ℕ) (hP : 10 ≤ P) : |(piFx P : ℝ)| ≤ 4 * 2 ^ P := by
  have h := piFx_error P
  have h2 := piFx_error_le_quarter P hP
  have hp := Real.pi_lt_d2
  have hq : (0 : ℝ) < 2 ^ P := by positivity
  have h3 : |(piFx P : ℝ) / 2 ^ P| ≤ 4 := by
    rw [abs_le] at h ⊢
    constructor <;> linarith [Real.pi_pos, h.1, h.2]
  rw [abs_div, abs_of_pos hq, div_le_iff₀ hq] at h3
  linarith

/-- **Width of the widest integer in the unit-phase evaluation**: the numerator
`piFx P · 2^{q+1} · r` of the angle division has `|·| ≤ 2^{P+q+2} · b`. All other integers
(the angle `≤ 4·2^q`, the `expIwide` Horner words at scale `q+2`) are at most `P+q+2+⌈log₂ b⌉` bits
wide. -/
theorem angle_numerator_abs_le (q P : ℕ) (a b : ℤ) (hb : 0 < b) (hP : 10 ≤ P) :
    |((piFx P * (2 : ℤ) ^ (q + 1) * centeredResidue a b : ℤ) : ℝ)| ≤ 2 ^ (P + q + 2) * (b : ℝ) := by
  have hr := centeredResidue_abs_le a b hb
  have hrR : 2 * |(centeredResidue a b : ℝ)| ≤ (b : ℝ) := by exact_mod_cast hr
  have hπ := piFx_abs_le P hP
  push_cast
  rw [abs_mul, abs_mul, abs_pow, abs_two]
  have hq : (0 : ℝ) ≤ 2 ^ (q + 1) := by positivity
  have hrn : 0 ≤ |(centeredResidue a b : ℝ)| := abs_nonneg _
  calc |(piFx P : ℝ)| * 2 ^ (q + 1) * |(centeredResidue a b : ℝ)|
      ≤ (4 * 2 ^ P) * 2 ^ (q + 1) * ((b : ℝ) / 2) := by
        apply mul_le_mul (mul_le_mul_of_nonneg_right hπ hq) (by linarith) hrn (by positivity)
    _ = 2 ^ (P + q + 2) * (b : ℝ) := by ring

/-- Bits of the angle numerator `piFx P · 2^{q+1} · r` (`|·| ≤ 2^{P+q+2} b`, with sign). -/
def angleNumerBits (q P b : ℕ) : ℕ := P + q + 2 + Nat.clog 2 b + 1

/-- **The single word width `W·S` of the table fill** (`W = 1`): the larger of the FFT word width
and the unit-phase angle-numerator width (`P = q`). -/
def fillWordBits (q l N T b : ℕ) : ℕ :=
  max (fftWordBits T (q + 2) (2 * N ^ l)) (angleNumerBits q q b)

theorem fftWordBits_le_fill (q l N T b : ℕ) : fftWordBits T (q + 2) (2 * N ^ l) ≤ fillWordBits q l N T b :=
  le_max_left _ _

theorem angleNumer_le_fill (q l N T b : ℕ) : angleNumerBits q q b ≤ fillWordBits q l N T b :=
  le_max_right _ _

/-- The angle numerator fits in `angleNumerBits` bits (`|·| ≤ 2^{angleNumerBits - 1}`). -/
theorem angle_numerator_fits (q a b : ℕ) (hb : 0 < b) (hP : 10 ≤ q) (a' : ℤ) :
    |((piFx q * (2 : ℤ) ^ (q + 1) * centeredResidue a' b : ℤ) : ℝ)| ≤
      2 ^ (angleNumerBits q q b - 1) := by
  have h := angle_numerator_abs_le q q a' b (by exact_mod_cast hb) hP
  have hb' : (b : ℝ) ≤ 2 ^ Nat.clog 2 b := by exact_mod_cast Nat.le_pow_clog (by norm_num) b
  have e : angleNumerBits q q b - 1 = q + q + 2 + Nat.clog 2 b := by unfold angleNumerBits; omega
  rw [e]
  calc _ ≤ 2 ^ (q + q + 2) * (b : ℝ) := by push_cast at h ⊢; exact h
    _ ≤ 2 ^ (q + q + 2) * 2 ^ Nat.clog 2 b := mul_le_mul_of_nonneg_left hb' (by positivity)
    _ = _ := by rw [← pow_add]

/-- **Table-fill bit cost at the single proved width** `fillWordBits`. -/
theorem tableFillBitCost_fill (M Nt q P l d rows Cword N T b : ℕ) (hM : 1 ≤ M) (hMN : M ^ 3 ≤ Nt)
    (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ)) :
    (tableFillWordOps M q P l d rows : ℝ) *
        ((Cword : ℝ) * ((1 : ℝ) * (fillWordBits q l N T b : ℝ)) ^ 2) ≤
      ((setupWordOps P q : ℝ) + 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) +
        105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) *
          ((inputEntryOps q l d : ℝ) + 3 * (tableFFTLog M : ℝ) + 1)) *
        ((Cword : ℝ) * ((1 : ℝ) * (fillWordBits q l N T b : ℝ)) ^ 2) := by
  have h := tableFillBitCost_le M Nt q P l d rows Cword 1 (fillWordBits q l N T b) hM hMN hrows
  simpa using h

/-- **Precision threshold for the table fill**: `q₀ = 2⌈log₂(100·2^{2T+2} N^l)⌉ + 11 = O(T + l log N)`. -/
def fillPrecision (T l N : ℕ) : ℕ := 2 * Nat.clog 2 (100 * 2 ^ (2 * T + 2) * N ^ l) + 11

theorem fillPrecision_cond (T l N q : ℕ) (hq : fillPrecision T l N ≤ q) :
    11 ≤ q ∧ 100 * (q + 1) * 2 ^ (2 * T + 2) * N ^ l ≤ 2 ^ q := by
  refine ⟨by unfold fillPrecision at hq; omega, ?_⟩
  have h := exists_pow_ge_mul ((100 * 2 ^ (2 * T + 2) * N ^ l : ℕ) : ℝ) (Nat.cast_nonneg _) q (by
    have : ⌈((100 * 2 ^ (2 * T + 2) * N ^ l : ℕ) : ℝ)⌉₊ = 100 * 2 ^ (2 * T + 2) * N ^ l := Nat.ceil_natCast _
    rw [this]; exact hq)
  have h' : ((100 * 2 ^ (2 * T + 2) * N ^ l * (q + 1) : ℕ) : ℝ) ≤ ((2 ^ q : ℕ) : ℝ) := by
    push_cast at h ⊢; exact h
  have := Nat.cast_le.1 h'
  calc 100 * (q + 1) * 2 ^ (2 * T + 2) * N ^ l = 100 * 2 ^ (2 * T + 2) * N ^ l * (q + 1) := by ring
    _ ≤ 2 ^ q := this

/-- **Budget instantiation**: for every `q ≥ fillPrecision T l N`, every FFT word of a row has at
most `fftWordBits T (q+2) (2N^l)` bits, and the fill costs at most the ledger bound at width
`fillWordBits q l N T b`. -/
theorem tableFill_budget (M Nt q P l d rows Cword N T b : ℕ) (hq : fillPrecision T l N ≤ q)
    (hM : 1 ≤ M) (hMN : M ^ 3 ≤ Nt) (hrows : (rows : ℝ) ≤ sixGridRows (M : ℝ) (Nt : ℝ))
    (a : ℕ → ℤ) (dd : ℕ) (bb : ℤ) (hbb : 0 < bb) :
    (∀ (k : ℕ) (i : ZMod (2 ^ T)),
      |((fxEvalMX ((fftMachinePairs T (q + 2) (twiddleWord q q T)).drop k)
        (phaseInputFx q q l N (2 ^ T) a dd bb) i).re : ℝ)| ≤ 2 ^ (fillWordBits q l N T b) ∧
      |((fxEvalMX ((fftMachinePairs T (q + 2) (twiddleWord q q T)).drop k)
        (phaseInputFx q q l N (2 ^ T) a dd bb) i).im : ℝ)| ≤ 2 ^ (fillWordBits q l N T b)) ∧
    (tableFillWordOps M q P l d rows : ℝ) *
        ((Cword : ℝ) * ((1 : ℝ) * (fillWordBits q l N T b : ℝ)) ^ 2) ≤
      ((setupWordOps P q : ℝ) + 64 * (M : ℝ) * ((3 * q + 35 : ℕ) : ℝ) +
        105 ^ 6 * (Nt : ℝ) ^ 3 * (M : ℝ) *
          ((inputEntryOps q l d : ℝ) + 3 * (tableFFTLog M : ℝ) + 1)) *
        ((Cword : ℝ) * ((1 : ℝ) * (fillWordBits q l N T b : ℝ)) ^ 2) := by
  obtain ⟨h11, hc⟩ := fillPrecision_cond T l N q hq
  refine ⟨fun k i => ?_, tableFillBitCost_fill M Nt q P l d rows Cword N T b hM hMN hrows⟩
  have h := fillFFT_width_q q l N T a dd bb hbb h11 hc k i
  have hle : (2 : ℝ) ^ (fftWordBits T (q + 2) (2 * N ^ l)) ≤ 2 ^ (fillWordBits q l N T b) :=
    pow_le_pow_right₀ (by norm_num) (fftWordBits_le_fill q l N T b)
  exact ⟨h.1.trans hle, h.2.trans hle⟩

end ThreeTen
end DirichletDivisor
