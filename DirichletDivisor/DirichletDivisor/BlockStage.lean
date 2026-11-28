import DirichletDivisor.Program

set_option linter.style.whitespace false

open Finset

namespace DirichletDivisor

/-! # DRAFT (not compiled): the block stage as an actual loop nest

Structure (all structurally recursive, returning `(value, ticks)`):

* `blockStage`  : loop over shells `j < J`, shell `j` covers products `s j < ab ≤ s (j+1)`.
  Per shell: `tc j` ticks for the moment tables (abstract, value-free), then `shellStage`.
* `shellStage`  : loop over rows `a = 1 .. ⌊√hi⌋`.
* `rowProg`     : row `a`: `b ∈ [rowLo, rowHi)`, cut into `ℓ / K` full blocks (one call of the
  block oracle `bo a B`, `cb + 1` ticks each) plus a direct remainder of `ℓ % K` entries
  (`c + 1` ticks each).

Idealisation (to be replaced by the real Bluestein/moment-table evaluation, whose error goes
into the ledger): `bo` returns the EXACT block sum (`hbo`).

Proved here: values (`blockStage_val`: exact pair sum over `s 0 < ab ≤ s J`), exact tick
identities, and the per-shell real bound `shellStage_ticks_le`.
-/

/-! ## Blocks and remainder of one row -/

/-- Direct tail: `∑_{i<j} f(a (s+i))`, `c+1` ticks per entry. -/
def tailLoop (f : ℕ → ℝ) (c a s : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | j + 1 => ((tailLoop f c a s j).1 + f (a * (s + j)), (tailLoop f c a s j).2 + (c + 1))

theorem tailLoop_val (f : ℕ → ℝ) (c a s j : ℕ) :
    (tailLoop f c a s j).1 = ∑ i ∈ range j, f (a * (s + i)) := by
  induction j with
  | zero => simp [tailLoop]
  | succ j ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp [tailLoop]

theorem tailLoop_cost (f : ℕ → ℝ) (c a s j : ℕ) : (tailLoop f c a s j).2 = j * (c + 1) := by
  induction j with
  | zero => simp [tailLoop]
  | succ j ih =>
    show (tailLoop f c a s j).2 + (c + 1) = (j + 1) * (c + 1)
    rw [ih]
    ring

/-- `q` full blocks of length `K` starting at `s`, each one oracle call `bo B`. -/
def blockLoop (bo : ℕ → ℝ) (cb s K : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | q + 1 => ((blockLoop bo cb s K q).1 + bo (s + q * K), (blockLoop bo cb s K q).2 + (cb + 1))

theorem blockLoop_val (f : ℕ → ℝ) (bo : ℕ → ℝ) (cb a s K : ℕ)
    (hbo : ∀ B, bo B = ∑ i ∈ range K, f (a * (B + i))) (q : ℕ) :
    (blockLoop bo cb s K q).1 = ∑ i ∈ range (q * K), f (a * (s + i)) := by
  induction q with
  | zero => simp [blockLoop]
  | succ q ih =>
    have e : (q + 1) * K = q * K + K := by ring
    rw [e, Finset.sum_range_add]
    show (blockLoop bo cb s K q).1 + bo (s + q * K) = _
    rw [ih, hbo]
    congr 1
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [add_assoc]

theorem blockLoop_cost (bo : ℕ → ℝ) (cb s K q : ℕ) :
    (blockLoop bo cb s K q).2 = q * (cb + 1) := by
  induction q with
  | zero => simp [blockLoop]
  | succ q ih =>
    show (blockLoop bo cb s K q).2 + (cb + 1) = (q + 1) * (cb + 1)
    rw [ih]
    ring

/-- One row: `ℓ` entries from `s`; `ℓ / K` blocks, then `ℓ % K` direct entries; `+1` overhead. -/
def rowProg (f : ℕ → ℝ) (bo : ℕ → ℝ) (c cb K s ℓ a : ℕ) : ℝ × ℕ :=
  ((blockLoop bo cb s K (ℓ / K)).1 + (tailLoop f c a (s + (ℓ / K) * K) (ℓ % K)).1,
   (blockLoop bo cb s K (ℓ / K)).2 + (tailLoop f c a (s + (ℓ / K) * K) (ℓ % K)).2 + 1)

theorem rowProg_val (f : ℕ → ℝ) (bo : ℕ → ℝ) (c cb K s ℓ a : ℕ)
    (hbo : ∀ B, bo B = ∑ i ∈ range K, f (a * (B + i))) :
    (rowProg f bo c cb K s ℓ a).1 = ∑ i ∈ range ℓ, f (a * (s + i)) := by
  show (blockLoop bo cb s K (ℓ / K)).1 + (tailLoop f c a (s + (ℓ / K) * K) (ℓ % K)).1 = _
  rw [blockLoop_val f bo cb a s K hbo, tailLoop_val]
  have e : ℓ = (ℓ / K) * K + ℓ % K := by
    rw [mul_comm]
    exact (Nat.div_add_mod ℓ K).symm
  conv_rhs => rw [e]
  rw [Finset.sum_range_add]
  congr 1
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [add_assoc]

theorem rowProg_cost (f : ℕ → ℝ) (bo : ℕ → ℝ) (c cb K s ℓ a : ℕ) :
    (rowProg f bo c cb K s ℓ a).2 = (ℓ / K) * (cb + 1) + (ℓ % K) * (c + 1) + 1 := by
  show (blockLoop bo cb s K (ℓ / K)).2 + (tailLoop f c a (s + (ℓ / K) * K) (ℓ % K)).2 + 1 = _
  rw [blockLoop_cost, tailLoop_cost]

/-! ## One shell: rows `a ≤ ⌊√hi⌋`, products in `(lo, hi]` -/

/-- First `b` in row `a`: `a ≤ b` and `lo < a b`. -/
def rowLo (lo a : ℕ) : ℕ := max a (lo / a + 1)

/-- One past the last `b` in row `a`: `a b ≤ hi`. -/
def rowHi (hi a : ℕ) : ℕ := hi / a + 1

def shellLoop (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ) (c cb K lo hi : ℕ) : ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | k + 1 =>
    ((shellLoop f bo c cb K lo hi k).1
        + (rowProg f (bo (k + 1)) c cb K (rowLo lo (k + 1))
            (rowHi hi (k + 1) - rowLo lo (k + 1)) (k + 1)).1,
     (shellLoop f bo c cb K lo hi k).2
        + (rowProg f (bo (k + 1)) c cb K (rowLo lo (k + 1))
            (rowHi hi (k + 1) - rowLo lo (k + 1)) (k + 1)).2)

theorem shellLoop_val (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ) (c cb K lo hi : ℕ)
    (hbo : ∀ a B, bo a B = ∑ i ∈ range K, f (a * (B + i))) (k : ℕ) :
    (shellLoop f bo c cb K lo hi k).1
      = ∑ a ∈ Icc 1 k, ∑ b ∈ Ico (rowLo lo a) (rowHi hi a), f (a * b) := by
  induction k with
  | zero => simp [shellLoop]
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ← ih, Finset.sum_Ico_eq_sum_range]
    simp only [shellLoop, rowProg_val f (bo (k + 1)) c cb K _ _ (k + 1) (hbo (k + 1))]

theorem shellLoop_cost (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ) (c cb K lo hi k : ℕ) :
    (shellLoop f bo c cb K lo hi k).2
      = ∑ a ∈ Icc 1 k,
          (((rowHi hi a - rowLo lo a) / K) * (cb + 1)
            + ((rowHi hi a - rowLo lo a) % K) * (c + 1) + 1) := by
  induction k with
  | zero => simp [shellLoop]
  | succ k ih =>
    rw [Finset.sum_Icc_succ_top (by omega), ← ih]
    simp only [shellLoop, rowProg_cost]

def shellStage (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ) (c cb K lo hi : ℕ) : ℝ × ℕ :=
  shellLoop f bo c cb K lo hi (Nat.sqrt hi)

/-- The rows of the shell loop enumerate exactly the pairs `a ≤ b`, `lo < ab ≤ hi`. -/
theorem shell_pairs (f : ℕ → ℝ) (M lo hi : ℕ) (hhi : hi ≤ M) :
    ∑ a ∈ Icc 1 (Nat.sqrt hi), ∑ b ∈ Ico (rowLo lo a) (rowHi hi a), f (a * b)
      = ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
          (fun p => p.1 ≤ p.2 ∧ lo < p.1 * p.2 ∧ p.1 * p.2 ≤ hi), f (p.1 * p.2) := by
  simp only [Finset.sum_filter, Finset.sum_product]
  have hsub : Icc 1 (Nat.sqrt hi) ⊆ Icc 1 M := by
    intro a ha
    simp only [Finset.mem_Icc] at ha ⊢
    exact ⟨ha.1, ha.2.trans ((Nat.sqrt_le_self hi).trans hhi)⟩
  refine Eq.trans (Finset.sum_congr rfl ?_) (Finset.sum_subset hsub ?_)
  · intro a ha
    have ha1 : 0 < a := (Finset.mem_Icc.mp ha).1
    rw [← Finset.sum_filter]
    refine Finset.sum_congr ?_ (fun _ _ => rfl)
    ext b
    simp only [Finset.mem_Ico, Finset.mem_filter, Finset.mem_Icc, rowLo, rowHi]
    constructor
    · rintro ⟨h1, h2⟩
      have h1' := max_le_iff.mp h1
      have h3 : lo < a * b := by
        have := (Nat.div_lt_iff_lt_mul ha1).mp (by omega : lo / a < b)
        rw [mul_comm]
        exact this
      have h4 : a * b ≤ hi := by
        have := (Nat.le_div_iff_mul_le ha1).mp (by omega : b ≤ hi / a)
        rw [mul_comm]
        exact this
      refine ⟨⟨by omega, ?_⟩, h1'.1, h3, h4⟩
      nlinarith
    · rintro ⟨⟨hb1, hbM⟩, hab, hlo, hhi'⟩
      refine ⟨max_le hab ?_, Nat.lt_succ_of_le ((Nat.le_div_iff_mul_le ha1).mpr ?_)⟩
      · exact (Nat.div_lt_iff_lt_mul ha1).mpr (by rw [mul_comm]; exact hlo)
      · rw [mul_comm]
        exact hhi'
  · intro a ha hna
    refine Finset.sum_eq_zero fun b _ => if_neg ?_
    rintro ⟨hab, _, hq⟩
    have hsq : a * a ≤ hi := le_trans (Nat.mul_le_mul_left a hab) hq
    apply hna
    exact Finset.mem_Icc.mpr ⟨(Finset.mem_Icc.mp ha).1, Nat.le_sqrt.mpr hsq⟩

theorem shellStage_val (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ) (c cb K lo hi M : ℕ) (hhi : hi ≤ M)
    (hbo : ∀ a B, bo a B = ∑ i ∈ range K, f (a * (B + i))) :
    (shellStage f bo c cb K lo hi).1
      = ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
          (fun p => p.1 ≤ p.2 ∧ lo < p.1 * p.2 ∧ p.1 * p.2 ≤ hi), f (p.1 * p.2) := by
  unfold shellStage
  rw [shellLoop_val f bo c cb K lo hi hbo, shell_pairs f M lo hi hhi]

/-! ## Per-shell tick bound (real) -/

theorem nat_add_div_le (x y a : ℕ) (ha : 0 < a) : (x + y) / a ≤ x / a + y / a + 1 := by
  have h1 := Nat.div_add_mod x a
  have h2 := Nat.div_add_mod y a
  have h3 := Nat.mod_lt x ha
  have h4 := Nat.mod_lt y ha
  have h5 : (x + y) / a < x / a + y / a + 2 := by
    rw [Nat.div_lt_iff_lt_mul ha]
    nlinarith
  omega

/-- Row length `≤ (hi - lo)/a + 1`. -/
theorem row_len_le (lo hi a : ℕ) (ha : 0 < a) (hlo : lo ≤ hi) :
    rowHi hi a - rowLo lo a ≤ (hi - lo) / a + 1 := by
  have h1 : lo / a + 1 ≤ rowLo lo a := le_max_right _ _
  have h2 := nat_add_div_le lo (hi - lo) a ha
  rw [Nat.add_sub_of_le hlo] at h2
  have h3 : 0 ≤ (hi - lo) / a := Nat.zero_le _
  have h4 : 0 ≤ lo / a := Nat.zero_le _
  unfold rowHi
  omega

theorem row_ticks_le (c cb K lo hi a : ℕ) (hK : 1 ≤ K) (ha : 0 < a) (hlo : lo ≤ hi) :
    ((((rowHi hi a - rowLo lo a) / K) * (cb + 1)
        + ((rowHi hi a - rowLo lo a) % K) * (c + 1) + 1 : ℕ) : ℝ)
      ≤ ((((cb : ℝ) + 1) / K * ((hi - lo : ℕ) : ℝ)) * (a : ℝ)⁻¹
          + (((cb : ℝ) + 1) / K + ((K : ℝ) * ((c : ℝ) + 1) + 1))) := by
  set ℓ := rowHi hi a - rowLo lo a with hℓ
  have hK0 : (0 : ℝ) < K := by exact_mod_cast hK
  have ha0 : (0 : ℝ) < a := by exact_mod_cast ha
  have hℓle : ℓ ≤ (hi - lo) / a + 1 := row_len_le lo hi a ha hlo
  have hdiv : (((hi - lo) / a : ℕ) : ℝ) ≤ ((hi - lo : ℕ) : ℝ) * (a : ℝ)⁻¹ := by
    have := (Nat.cast_div_le : (((hi - lo) / a : ℕ) : ℝ) ≤ ((hi - lo : ℕ) : ℝ) / (a : ℝ))
    rwa [div_eq_mul_inv] at this
  have hℓR : (ℓ : ℝ) ≤ ((hi - lo : ℕ) : ℝ) * (a : ℝ)⁻¹ + 1 := by
    have : (ℓ : ℝ) ≤ (((hi - lo) / a : ℕ) : ℝ) + 1 := by exact_mod_cast hℓle
    linarith
  have h1 : ((ℓ / K : ℕ) : ℝ) ≤ (((hi - lo : ℕ) : ℝ) * (a : ℝ)⁻¹ + 1) / K := by
    calc ((ℓ / K : ℕ) : ℝ) ≤ (ℓ : ℝ) / K := Nat.cast_div_le
      _ ≤ (((hi - lo : ℕ) : ℝ) * (a : ℝ)⁻¹ + 1) / K :=
          div_le_div_of_nonneg_right hℓR hK0.le
  have h2 : ((ℓ % K : ℕ) : ℝ) ≤ K := by
    exact_mod_cast (Nat.mod_lt ℓ hK).le
  have hcb : (0 : ℝ) ≤ (cb : ℝ) + 1 := by positivity
  have hc : (0 : ℝ) ≤ (c : ℝ) + 1 := by positivity
  calc ((ℓ / K * (cb + 1) + ℓ % K * (c + 1) + 1 : ℕ) : ℝ)
      = ((ℓ / K : ℕ) : ℝ) * ((cb : ℝ) + 1) + ((ℓ % K : ℕ) : ℝ) * ((c : ℝ) + 1) + 1 := by
        push_cast
        ring
    _ ≤ ((((hi - lo : ℕ) : ℝ) * (a : ℝ)⁻¹ + 1) / K) * ((cb : ℝ) + 1)
          + (K : ℝ) * ((c : ℝ) + 1) + 1 :=
        add_le_add (add_le_add (mul_le_mul_of_nonneg_right h1 hcb)
          (mul_le_mul_of_nonneg_right h2 hc)) le_rfl
    _ = ((((cb : ℝ) + 1) / K * ((hi - lo : ℕ) : ℝ)) * (a : ℝ)⁻¹
          + (((cb : ℝ) + 1) / K + ((K : ℝ) * ((c : ℝ) + 1) + 1))) := by
        field_simp
        ring

/-- **Per-shell bound.** With `D = hi - lo`, `k = ⌊√hi⌋`:
ticks `≤ ((cb+1)/K · D) (1 + ln k) + k ((cb+1)/K + K (c+1) + 1)`. -/
theorem shellStage_ticks_le (f : ℕ → ℝ) (bo : ℕ → ℕ → ℝ) (c cb K lo hi : ℕ) (hK : 1 ≤ K)
    (hlo : lo ≤ hi) :
    (((shellStage f bo c cb K lo hi).2 : ℕ) : ℝ)
      ≤ (((cb : ℝ) + 1) / K * ((hi - lo : ℕ) : ℝ)) * (1 + Real.log (Nat.sqrt hi : ℕ))
        + (Nat.sqrt hi : ℕ) * (((cb : ℝ) + 1) / K + ((K : ℝ) * ((c : ℝ) + 1) + 1)) := by
  unfold shellStage
  rw [shellLoop_cost, Nat.cast_sum]
  set k := Nat.sqrt hi with hk
  set U : ℝ := ((cb : ℝ) + 1) / K * ((hi - lo : ℕ) : ℝ) with hU
  set V : ℝ := ((cb : ℝ) + 1) / K + ((K : ℝ) * ((c : ℝ) + 1) + 1) with hV
  have hK0 : (0 : ℝ) < K := by exact_mod_cast hK
  have hU0 : 0 ≤ U := by positivity
  have hharm : ∑ a ∈ Icc 1 k, ((a : ℝ))⁻¹ ≤ 1 + Real.log k := by
    have hH : ∑ a ∈ Icc 1 k, ((a : ℝ))⁻¹ = (harmonic k : ℝ) := by
      simp [harmonic_eq_sum_Icc]
    rw [hH]
    exact harmonic_le_one_add_log k
  calc ∑ a ∈ Icc 1 k, ((((rowHi hi a - rowLo lo a) / K) * (cb + 1)
          + ((rowHi hi a - rowLo lo a) % K) * (c + 1) + 1 : ℕ) : ℝ)
      ≤ ∑ a ∈ Icc 1 k, (U * (a : ℝ)⁻¹ + V) := by
        refine Finset.sum_le_sum fun a ha => ?_
        have ha1 : 0 < a := (Finset.mem_Icc.mp ha).1
        exact row_ticks_le c cb K lo hi a hK ha1 hlo
    _ = U * ∑ a ∈ Icc 1 k, (a : ℝ)⁻¹ + k * V := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum]
        simp
    _ ≤ U * (1 + Real.log k) + k * V := by
        have := mul_le_mul_of_nonneg_left hharm hU0
        linarith

/-! ## All shells -/

def blockStage (f : ℕ → ℝ) (bo : ℕ → ℕ → ℕ → ℝ) (c cb : ℕ) (Kf tc s : ℕ → ℕ) :
    ℕ → ℝ × ℕ
  | 0 => (0, 0)
  | j + 1 =>
    ((blockStage f bo c cb Kf tc s j).1
        + (shellStage f (bo j) c cb (Kf j) (s j) (s (j + 1))).1,
     (blockStage f bo c cb Kf tc s j).2
        + (shellStage f (bo j) c cb (Kf j) (s j) (s (j + 1))).2 + tc j)

theorem blockStage_cost (f : ℕ → ℝ) (bo : ℕ → ℕ → ℕ → ℝ) (c cb : ℕ) (Kf tc s : ℕ → ℕ)
    (J : ℕ) :
    (blockStage f bo c cb Kf tc s J).2
      = ∑ j ∈ range J, ((shellStage f (bo j) c cb (Kf j) (s j) (s (j + 1))).2 + tc j) := by
  induction J with
  | zero => simp [blockStage]
  | succ J ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp only [blockStage]
    ring

theorem ite_split2 (a : Prop) [Decidable a] (q s t u : ℕ) (hst : s ≤ t) (htu : t ≤ u)
    (x : ℝ) :
    (if a ∧ s < q ∧ q ≤ u then x else 0)
      = (if a ∧ s < q ∧ q ≤ t then x else 0) + (if a ∧ t < q ∧ q ≤ u then x else 0) := by
  by_cases ha : a <;> by_cases h1 : s < q <;> by_cases h2 : q ≤ t <;> by_cases h3 : q ≤ u <;>
    by_cases h4 : t < q <;> simp [ha, h1, h2, h3, h4] <;> omega

/-- **Value of the block stage**: the exact pair sum over `s 0 < ab ≤ s J`, `a ≤ b`
(with `s` monotone and `s J ≤ M`). -/
theorem blockStage_val (f : ℕ → ℝ) (bo : ℕ → ℕ → ℕ → ℝ) (c cb : ℕ) (Kf tc s : ℕ → ℕ)
    (M : ℕ) (hs : Monotone s)
    (hbo : ∀ j a B, bo j a B = ∑ i ∈ range (Kf j), f (a * (B + i))) (J : ℕ) :
    s J ≤ M →
    (blockStage f bo c cb Kf tc s J).1
      = ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
          (fun p => p.1 ≤ p.2 ∧ s 0 < p.1 * p.2 ∧ p.1 * p.2 ≤ s J), f (p.1 * p.2) := by
  induction J with
  | zero =>
    intro _
    simp only [blockStage]
    symm
    refine Finset.sum_eq_zero fun p hp => ?_
    exfalso
    have := (Finset.mem_filter.mp hp).2
    omega
  | succ J ih =>
    intro hM
    have hJ : s J ≤ M := (hs (Nat.le_succ J)).trans hM
    have hsplit : ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
          (fun p => p.1 ≤ p.2 ∧ s 0 < p.1 * p.2 ∧ p.1 * p.2 ≤ s (J + 1)), f (p.1 * p.2)
        = ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
            (fun p => p.1 ≤ p.2 ∧ s 0 < p.1 * p.2 ∧ p.1 * p.2 ≤ s J), f (p.1 * p.2)
          + ∑ p ∈ ((Icc 1 M) ×ˢ (Icc 1 M)).filter
            (fun p => p.1 ≤ p.2 ∧ s J < p.1 * p.2 ∧ p.1 * p.2 ≤ s (J + 1)),
            f (p.1 * p.2) := by
      simp only [Finset.sum_filter, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun p _ =>
        ite_split2 _ _ _ _ _ (hs (Nat.zero_le J)) (hs (Nat.le_succ J)) _
    show (blockStage f bo c cb Kf tc s J).1
        + (shellStage f (bo J) c cb (Kf J) (s J) (s (J + 1))).1 = _
    rw [shellStage_val f (bo J) c cb (Kf J) (s J) (s (J + 1)) M hM (hbo J), ih hJ, hsplit]

end DirichletDivisor
