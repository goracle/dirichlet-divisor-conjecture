module

public import DirichletDivisor.FrequencyLocalized.L53BPolylog
public import DirichletDivisor.FrequencyLocalized.CubicLedgerPolylog
public import DirichletDivisor.FrequencyLocalized.AiryLedgerPolylog
public import DirichletDivisor.FrequencyLocalized.CubicEndpointWeightPoly
public import DirichletDivisor.FrequencyLocalized.CubicPhase1Params

@[expose] public section

set_option linter.style.whitespace false

/-!
# Table op totals of the Phase 1 assembly

Every entry of every table costs at most `E(S) = (7S+9) · nearCostEnvelope(10^5 (S+1)^3)`
(`isL53Table_ops`).  Summed over `nT ≤ 3S+6` tables, two endpoint shifts and `S+1` orders, the total is at
most `c0 (S+1)^24`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem sumOps_le {ι : Type*} (ys : Finset ι) (ops : ι → ℕ → ℕ) (E S : ℕ)
    (h : ∀ y ∈ ys, ∀ l ≤ S, ops y l ≤ E) :
    ∑ y ∈ ys, ∑ l ∈ range (S + 1), ops y l ≤ ys.card * ((S + 1) * E) := by
  calc ∑ y ∈ ys, ∑ l ∈ range (S + 1), ops y l ≤ ∑ _y ∈ ys, (S + 1) * E := by
        refine Finset.sum_le_sum fun y hy => ?_
        calc ∑ l ∈ range (S + 1), ops y l ≤ ∑ _l ∈ range (S + 1), E :=
              Finset.sum_le_sum fun l hl => h y hy l (by simpa [Nat.lt_succ_iff] using hl)
          _ = (S + 1) * E := by simp
    _ = _ := by simp

/-- The per-entry bound used in the ledger. -/
def entryOps (S : ℕ) : ℕ := (7 * (S + 1) + 2) * nearCostEnvelope (100000 * (S + 1) ^ 3)

theorem entryOps_le (S : ℕ) : entryOps S ≤ 9 * (S + 1) * (26 * (200000 * (S + 1) ^ 3) ^ 7) := by
  unfold entryOps
  have hu : 1 ≤ S + 1 := by omega
  have h1 : 7 * (S + 1) + 2 ≤ 9 * (S + 1) := by omega
  have h2 := nearCostEnvelope_le_pow (100000 * (S + 1) ^ 3)
  have h3 : 100000 * (S + 1) ^ 3 + 1 ≤ 200000 * (S + 1) ^ 3 := by
    have : 1 ≤ (S + 1) ^ 3 := Nat.one_le_pow _ _ hu
    omega
  calc (7 * (S + 1) + 2) * nearCostEnvelope (100000 * (S + 1) ^ 3)
      ≤ (9 * (S + 1)) * (26 * (100000 * (S + 1) ^ 3 + 1) ^ 7) := Nat.mul_le_mul h1 h2
    _ ≤ _ := Nat.mul_le_mul le_rfl (Nat.mul_le_mul le_rfl (Nat.pow_le_pow_left h3 7))

/-- **Total table ops** of an assembly with at most `3S+6` tables, two shifts each and orders `≤ S`. -/
theorem assembly_table_ops_le (S nT : ℕ) (hnT : nT ≤ 3 * S + 6) :
    nT * (2 * ((S + 1) * entryOps S)) ≤ 2808 * 200000 ^ 7 * (S + 1) ^ 24 := by
  have hE := entryOps_le S
  have hu : 1 ≤ S + 1 := by omega
  have h1 : nT ≤ 6 * (S + 1) := by omega
  calc nT * (2 * ((S + 1) * entryOps S))
      ≤ (6 * (S + 1)) * (2 * ((S + 1) * (9 * (S + 1) * (26 * (200000 * (S + 1) ^ 3) ^ 7)))) :=
        Nat.mul_le_mul h1 (Nat.mul_le_mul le_rfl (Nat.mul_le_mul le_rfl hE))
    _ = 2808 * 200000 ^ 7 * (S + 1) ^ 24 := by ring

/-- **Polylog table ledger.** If the size scale `S N` is `≤ K1 (log N)^a`, the table op total is
`≤ c0 (K1+1)^24 (log N)^(24 a)`. -/
theorem assembly_table_ops_polylog (S nT : ℕ → ℕ) (K1 : ℝ) (a : ℕ) (hK1 : 0 ≤ K1)
    (hnT : ∀ N, nT N ≤ 3 * S N + 6)
    (hS : ∀ N : ℕ, 2 ^ 36 ≤ N → (((S N + 1 : ℕ)) : ℝ) ≤ K1 * (Real.log (N : ℝ)) ^ a) :
    ∀ N : ℕ, 2 ^ 36 ≤ N →
      ((nT N * (2 * ((S N + 1) * entryOps (S N))) : ℕ) : ℝ) ≤
        ((2808 * 200000 ^ 7 : ℕ) : ℝ) * K1 ^ 24 * (Real.log (N : ℝ)) ^ (a * 24) :=
  natCost_polylog (fun N => nT N * (2 * ((S N + 1) * entryOps (S N)))) (fun N => S N + 1)
    (2808 * 200000 ^ 7) 24 K1 a hK1 (fun N => assembly_table_ops_le (S N) (nT N) (hnT N)) hS

/-- **Ops of a Phase 1 table** (`αG = -1`, accuracy `η = ξ/(4(wt+1))`), with all geometry and
`1/η0` hypotheses discharged: scale `s0` bounds `R, i, c, l`, `1/ξ`, `wt+1` and `7(R+1)+1`; the
per-entry bound is `entryOps (6 (s0+1)^2)`-shaped. -/
theorem phase1Table_ops (R : ℕ) (a b h w z ξ wt : ℝ) (i c s0 : ℕ) (T : ℝ → ℕ → ℂ)
    (hT : IsL53Table (2 ^ R) a (-1) b h w z i (ξ / (4 * (wt + 1))) c T)
    (hw : |w| ≤ 1) (hz : |z| ≤ 1) (hwz : w ≤ z) (hzw : z - w ≤ 1)
    (hξ : 0 < ξ) (hwt : 0 ≤ wt) (hi : i ≤ s0) (hR : R ≤ s0) (hc : c ≤ s0)
    (hξs : 1 / ξ ≤ (2 : ℝ) ^ s0) (hws : wt + 1 ≤ (2 : ℝ) ^ s0)
    (hCs : 7 * ((R : ℝ) + 1) + 1 ≤ (2 : ℝ) ^ s0) :
    ∃ (fl : ℝ → ℕ → List FarLeaf) (nl : ℝ → ℕ → Option NearLeaf),
      (∀ y l, T y l = ((((-(-1 / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a - -1 / 2 ^ i * h) b (y / (-(-1 / 2 ^ i))) ((-(-1 / 2 ^ i)) * w)
          ((-(-1 / 2 ^ i)) * z) l (fl y l) (nl y l)) ∧
      ∀ y, ∀ l ≤ s0, l53Ops l c (fl y l) (nl y l) ≤ entryOps (6 * (s0 + 1) ^ 2) := by
  set S1 := 6 * (s0 + 1) ^ 2 with hS1
  have hα : -(-1 / (2 : ℝ) ^ i) = 1 / 2 ^ i := by ring
  have hpos : 0 < -(-1 / (2 : ℝ) ^ i) := by rw [hα]; positivity
  have hα1 : -(-1 / (2 : ℝ) ^ i) ≤ 1 := by
    rw [hα]; exact div_le_one_of_le₀ (one_le_pow₀ (by norm_num)) (by positivity)
  have hηpos : 0 < ξ / (4 * (wt + 1)) := by positivity
  have hnlog : Nat.log 2 (2 ^ R) = R := Nat.log_pow (by norm_num) R
  have hs1 : s0 ≤ S1 := by nlinarith
  have hbig : s0 + 2 + s0 + (s0 + 1) * s0 + s0 ≤ S1 := by nlinarith
  obtain ⟨fl, nl, hv, hops⟩ := isL53Table_ops (2 ^ R) a (-1) b h w z i _ c S1 s0 hs1 T hT
    (by rw [abs_of_pos hpos, hα]
        have : (1 : ℝ) / 2 ^ i ≤ 1 := div_le_one_of_le₀ (one_le_pow₀ (by norm_num)) (by positivity)
        nlinarith [abs_nonneg w, abs_nonneg z]) (by linarith) (by linarith) hwz hzw hηpos hpos hα1 (hc.trans hs1)
    (by exact Nat.pow_le_pow_right (by norm_num) (by omega))
    (by
      intro l hl
      have hA : 1 / |(-(-1 / (2 : ℝ) ^ i))| ≤ (2 : ℝ) ^ s0 := by
        rw [abs_of_pos hpos, hα, one_div_one_div]
        exact pow_le_pow_right₀ (by norm_num) hi
      have := eta0_inv_le |(-(-1 / (2 : ℝ) ^ i))| ξ wt (2 ^ R) l s0 s0 s0 s0
        (abs_pos.2 hpos.ne') hξ hwt hA hξs hws (by rw [hnlog]; exact hCs)
      refine this.trans (pow_le_pow_right₀ (by norm_num) ?_)
      nlinarith)
  refine ⟨fl, nl, hv, fun y l hl => ?_⟩
  refine (hops y l hl).trans ?_
  rw [hnlog]
  unfold entryOps
  gcongr
  omega

/-- **The endpoint weight is `2^(poly)`**: `wt + 1 ≤ 2^(2u²+14u+4)` when `M, j ≤ u`. -/
theorem weight_succ_le (K j M u : ℕ) (hK : 1 ≤ K) (c : ℝ) (hc : |c| * (K : ℝ) ^ 2 ≤ 1)
    (hu : 1 ≤ u) (hM : M ≤ u) (hj : j ≤ u) :
    cubicEndpointsWeight K j M c + 1 ≤ (2 : ℝ) ^ (2 * u ^ 2 + 14 * u + 4) := by
  have h := cubicEndpointsWeight_le_poly K j M hK c hc
  have hMr : (M : ℝ) ≤ u := by exact_mod_cast hM
  have hjr : (j : ℝ) ≤ u := by exact_mod_cast hj
  have hu2 : (u : ℝ) ≤ 2 ^ u := by exact_mod_cast (Nat.lt_two_pow_self (n := u)).le
  have hM2 : (M : ℝ) ≤ 2 ^ u := hMr.trans hu2
  have hB : ((32 : ℝ) + 4 * M + j) ≤ 2 ^ (6 + u) := by
    have hu1 : (1 : ℝ) ≤ u := by exact_mod_cast hu
    rw [pow_add]; nlinarith
  have hB1 : (1 : ℝ) ≤ (32 : ℝ) + 4 * M + j := by
    have : (0 : ℝ) ≤ M := Nat.cast_nonneg M
    have : (0 : ℝ) ≤ j := Nat.cast_nonneg j
    linarith
  have hP : ((32 : ℝ) + 4 * M + j) ^ (2 * M) ≤ (2 : ℝ) ^ ((6 + u) * (2 * u)) := by
    calc ((32 : ℝ) + 4 * M + j) ^ (2 * M) ≤ ((2 : ℝ) ^ (6 + u)) ^ (2 * M) :=
          pow_le_pow_left₀ (by positivity) hB _
      _ ≤ ((2 : ℝ) ^ (6 + u)) ^ (2 * u) :=
          pow_le_pow_right₀ (one_le_pow₀ (by norm_num)) (by omega)
      _ = _ := by rw [← pow_mul]
  have hMsq : (M : ℝ) ^ 2 ≤ 2 ^ (2 * u) := by
    rw [pow_mul']; exact pow_le_pow_left₀ (Nat.cast_nonneg M) hM2 2
  have hone : (1 : ℝ) ≤ 4 * (M : ℝ) ^ 2 * ((32 : ℝ) + 4 * M + j) ^ (2 * M) + 1 := by
    have : 0 ≤ 4 * (M : ℝ) ^ 2 * ((32 : ℝ) + 4 * M + j) ^ (2 * M) := by positivity
    linarith
  have h4 : 4 * (M : ℝ) ^ 2 * ((32 : ℝ) + 4 * M + j) ^ (2 * M) ≤
      2 ^ 2 * 2 ^ (2 * u) * 2 ^ ((6 + u) * (2 * u)) := by
    have := mul_le_mul (mul_le_mul_of_nonneg_left hMsq (by norm_num : (0:ℝ) ≤ 4)) hP
      (by positivity) (by positivity)
    nlinarith
  have h5 : (1 : ℝ) ≤ 2 ^ 2 * 2 ^ (2 * u) * 2 ^ ((6 + u) * (2 * u)) := by
    rw [← pow_add, ← pow_add]; exact one_le_pow₀ (by norm_num)
  calc cubicEndpointsWeight K j M c + 1 ≤ 1 + 4 * (M : ℝ) ^ 2 * ((32 : ℝ) + 4 * M + j) ^ (2 * M) + 1 := by
        linarith
    _ ≤ 2 ^ 2 * 2 ^ (2 * u) * 2 ^ ((6 + u) * (2 * u)) * 2 + 2 ^ 2 * 2 ^ (2 * u) * 2 ^ ((6 + u) * (2 * u)) * 2 := by
        nlinarith
    _ = _ := by
        rw [← pow_add, ← pow_add]
        rw [show 2 * u ^ 2 + 14 * u + 4 = (2 + 2 * u + (6 + u) * (2 * u)) + 2 by ring, pow_add (2 : ℝ) (2 + 2 * u + (6 + u) * (2 * u)) 2]
        ring

/-- **Ops of a Phase 1 table at the explicit accuracy** `phase1EtaVal (cubicEndpointsWeight …) ξ`. -/
theorem phase1Table_ops_explicit (R K j M : ℕ) (a b h w z ξ c' : ℝ) (i c u s0 : ℕ)
    (T : ℝ → ℕ → ℂ)
    (hT : IsL53Table (2 ^ R) a (-1) b h w z i
      (phase1EtaVal (cubicEndpointsWeight K j M c') ξ) c T)
    (hw : |w| ≤ 1) (hz : |z| ≤ 1) (hwz : w ≤ z) (hzw : z - w ≤ 1) (hξ : 0 < ξ)
    (hK : 1 ≤ K) (hc' : |c'| * (K : ℝ) ^ 2 ≤ 1) (hu : 1 ≤ u) (hM : M ≤ u) (hj : j ≤ u)
    (hi : i ≤ s0) (hR : R ≤ s0) (hc : c ≤ s0) (hus : 2 * u ^ 2 + 14 * u + 4 ≤ s0)
    (hξs : 1 / ξ ≤ (2 : ℝ) ^ s0) (hCs : 7 * ((R : ℝ) + 1) + 1 ≤ (2 : ℝ) ^ s0) :
    ∃ (fl : ℝ → ℕ → List FarLeaf) (nl : ℝ → ℕ → Option NearLeaf),
      (∀ y l, T y l = ((((-(-1 / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a - -1 / 2 ^ i * h) b (y / (-(-1 / 2 ^ i))) ((-(-1 / 2 ^ i)) * w)
          ((-(-1 / 2 ^ i)) * z) l (fl y l) (nl y l)) ∧
      ∀ y, ∀ l ≤ s0, l53Ops l c (fl y l) (nl y l) ≤ entryOps (6 * (s0 + 1) ^ 2) := by
  have hwt := weight_succ_le K j M u hK c' hc' hu hM hj
  refine phase1Table_ops R a b h w z ξ (cubicEndpointsWeight K j M c') i c s0 T hT hw hz hwz hzw hξ
    (cubicEndpointsWeight_nonneg K j M c') hi hR hc hξs ?_ hCs
  exact hwt.trans (pow_le_pow_right₀ (by norm_num) hus)

end ThreeTen
end DirichletDivisor
