module

public import DirichletDivisor.FrequencyLocalized.AiryBoundedSel
public import DirichletDivisor.FrequencyLocalized.AiryBoundedOps

@[expose] public section

set_option linter.style.whitespace false

/-!
# Operation count for the well-conditioned evaluator

`linMomSel` costs either the `k+1` recursion steps or the `nm` Taylor terms, whichever branch the
piece takes, so `linMomSelOps k nm = max (20 (k+1)) (20 nm)`.  The rest of the ledger has the shape
of `airyBoundedOps`: the binomial sum over `i ≤ m`, the Taylor sum over `m < n`, the amplitude
expansion over `l ≤ j`, and the `P` pieces.
-/

namespace DirichletDivisor
namespace ThreeTen

def linMomSelOps (k nm : ℕ) : ℕ := max (20 * (k + 1)) (20 * nm)

def airyLinApproxSelOps (j n nm : ℕ) : ℕ :=
  ∑ m ∈ Finset.range n,
    ((∑ i ∈ Finset.range (m + 1), (linMomSelOps (j + 2 * m + i) nm + 20)) + 10)

def airyPieceSelOps (j n nm : ℕ) : ℕ :=
  ∑ l ∈ Finset.range (j + 1), (airyLinApproxSelOps l n nm + 10)

def airyBoundedSelOps (j n nm P : ℕ) : ℕ := P * (airyPieceSelOps j n nm + 10)

theorem linMomSelOps_le (k nm : ℕ) : linMomSelOps k nm ≤ 20 * (k + 1) + 20 * nm := by
  unfold linMomSelOps
  exact max_le (by omega) (by omega)

theorem airyLinApproxSelOps_inner_le (j n nm m : ℕ) (hm : m < n) :
    ∑ i ∈ Finset.range (m + 1), (linMomSelOps (j + 2 * m + i) nm + 20) ≤
      n * (20 * (j + 3 * n + 1) + 20 * nm + 20) := by
  calc ∑ i ∈ Finset.range (m + 1), (linMomSelOps (j + 2 * m + i) nm + 20)
      ≤ ∑ i ∈ Finset.range (m + 1), (20 * (j + 3 * n + 1) + 20 * nm + 20) :=
        Finset.sum_le_sum (fun i hi => by
          have hi' := Finset.mem_range.mp hi
          have h := linMomSelOps_le (j + 2 * m + i) nm
          have h2 : 20 * (j + 2 * m + i + 1) ≤ 20 * (j + 3 * n + 1) := by omega
          omega)
    _ = (m + 1) * (20 * (j + 3 * n + 1) + 20 * nm + 20) := by simp
    _ ≤ n * (20 * (j + 3 * n + 1) + 20 * nm + 20) := Nat.mul_le_mul_right _ (by omega)

theorem airyLinApproxSelOps_le (j n nm : ℕ) :
    airyLinApproxSelOps j n nm ≤ n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) := by
  unfold airyLinApproxSelOps
  calc ∑ m ∈ Finset.range n,
        ((∑ i ∈ Finset.range (m + 1), (linMomSelOps (j + 2 * m + i) nm + 20)) + 10)
      ≤ ∑ m ∈ Finset.range n, (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) :=
        Finset.sum_le_sum (fun m hm =>
          Nat.add_le_add_right (airyLinApproxSelOps_inner_le j n nm m (Finset.mem_range.mp hm)) 10)
    _ = n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) := by simp

theorem airyPieceSelOps_le (j n nm : ℕ) :
    airyPieceSelOps j n nm ≤
      (j + 1) * (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) := by
  unfold airyPieceSelOps
  calc ∑ l ∈ Finset.range (j + 1), (airyLinApproxSelOps l n nm + 10)
      ≤ ∑ l ∈ Finset.range (j + 1),
          (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) :=
        Finset.sum_le_sum (fun l hl => by
          have hl' := Finset.mem_range.mp hl
          have h1 := airyLinApproxSelOps_le l n nm
          have h2 : n * (n * (20 * (l + 3 * n + 1) + 20 * nm + 20) + 10) ≤
              n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) :=
            Nat.mul_le_mul_left _ (Nat.add_le_add_right
              (Nat.mul_le_mul_left _ (by omega)) _)
          omega)
    _ = (j + 1) * (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) := by simp

theorem airyBoundedSelOps_le (j n nm P : ℕ) :
    airyBoundedSelOps j n nm P ≤
      P * ((j + 1) * (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) + 10) := by
  unfold airyBoundedSelOps
  exact Nat.mul_le_mul_left _ (Nat.add_le_add_right (airyPieceSelOps_le j n nm) 10)

/-- Crude single-power envelope: with `S = j + n + nm + P + 1` the whole evaluator costs at most
`110 S^5` operations. -/
theorem airyBoundedSelOps_le_pow (j n nm P : ℕ) :
    airyBoundedSelOps j n nm P ≤ 110 * (j + n + nm + P + 1) ^ 5 := by
  set S := j + n + nm + P + 1 with hS
  have hj : j + 1 ≤ S := by omega
  have hn : n ≤ S := by omega
  have hP : P ≤ S := by omega
  have hS1 : 1 ≤ S := by omega
  have hS2 : 1 ≤ S ^ 2 := Nat.one_le_pow _ _ (by omega)
  have hS3 : 1 ≤ S ^ 3 := Nat.one_le_pow _ _ (by omega)
  have hS4 : 1 ≤ S ^ 4 := Nat.one_le_pow _ _ (by omega)
  have hinner : 20 * (j + 3 * n + 1) + 20 * nm + 20 ≤ 80 * S := by omega
  have h1 : n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10 ≤ 90 * S ^ 2 := by
    calc n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10 ≤ S * (80 * S) + 10 :=
          Nat.add_le_add_right (Nat.mul_le_mul hn hinner) 10
      _ = 80 * S ^ 2 + 10 := by ring
      _ ≤ 90 * S ^ 2 := by omega
  have h2 : n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10 ≤ 100 * S ^ 3 := by
    calc n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10 ≤ S * (90 * S ^ 2) + 10 :=
          Nat.add_le_add_right (Nat.mul_le_mul hn h1) 10
      _ = 90 * S ^ 3 + 10 := by ring
      _ ≤ 100 * S ^ 3 := by omega
  have h3 : (j + 1) * (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) + 10 ≤
      110 * S ^ 4 := by
    calc (j + 1) * (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) + 10
        ≤ S * (100 * S ^ 3) + 10 := Nat.add_le_add_right (Nat.mul_le_mul hj h2) 10
      _ = 100 * S ^ 4 + 10 := by ring
      _ ≤ 110 * S ^ 4 := by omega
  calc airyBoundedSelOps j n nm P
      ≤ P * ((j + 1) * (n * (n * (20 * (j + 3 * n + 1) + 20 * nm + 20) + 10) + 10) + 10) :=
        airyBoundedSelOps_le j n nm P
    _ ≤ S * (110 * S ^ 4) := Nat.mul_le_mul hP h3
    _ = 110 * S ^ 5 := by ring

end ThreeTen
end DirichletDivisor
