import DirichletDivisor.Sladkey.Count
import DirichletDivisor.Sladkey.UpperSL
import DirichletDivisor.Sladkey.Totient

set_option linter.style.whitespace false

open Finset

/-!
# Counting primitive spine vectors:  `(1/16) √X ln X ≤ ∑_{(a,b) coprime, b ≤ a, ab ≤ X} (ab)^(-1/2)`

* every term is `≥ 1/√X` (as `ab ≤ X`), so the sum is `≥ #V / √X`;
* `#V ≥ #T`, where `T` = the coprime `a` in `b`-blocks `[b, q b)`, `q = ⌊X/b²⌋`, for `b ≤ B₀ = ⌊√X⌋/2`;
  each block contains exactly `φ(b)` coprime residues, so `#T = ∑_b (q_b - 1) φ(b)`;
* `∑_{b ≤ B₀} φ(b)/b² ≥ ½ ln B₀` (`Totient.lean`) and `B₀⁴ ≥ X`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- Coprime pairs `b ≤ a`, `ab ≤ X`, stored as `⟨b, a⟩`. -/
def Vc (X : ℕ) : Finset (Σ _ : ℕ, ℕ) := (pairs X).filter (fun y => Nat.Coprime y.2 y.1)

theorem card_coprime_blocks (b : ℕ) : ∀ j : ℕ,
    ((Ico b (b + j * b)).filter (Nat.Coprime b)).card = j * Nat.totient b := by
  intro j
  induction j with
  | zero => simp
  | succ j ih =>
    rw [show b + (j + 1) * b = (b + j * b) + b by ring,
      ← Finset.Ico_union_Ico_eq_Ico (Nat.le_add_right b (j * b))
        (Nat.le_add_right (b + j * b) b),
      Finset.filter_union,
      Finset.card_union_of_disjoint
        (Finset.disjoint_filter_filter (Finset.Ico_disjoint_Ico_consecutive _ _ _)),
      ih, Nat.filter_coprime_Ico_eq_totient]
    ring

theorem aux_sub (b q : ℕ) (hq : 1 ≤ q) : b + (q - 1) * b = q * b := by
  obtain ⟨q', rfl⟩ : ∃ q', q = q' + 1 := ⟨q - 1, by omega⟩
  rw [Nat.add_sub_cancel]
  ring

/-- The block set. -/
def Tset (X B0 : ℕ) : Finset (Σ _ : ℕ, ℕ) :=
  (Ioc 0 B0).sigma (fun b => (Ico b (b + (X / (b * b) - 1) * b)).filter (Nat.Coprime b))

theorem Tset_card (X B0 : ℕ) :
    (Tset X B0).card = ∑ b ∈ Ioc 0 B0, (X / (b * b) - 1) * Nat.totient b := by
  unfold Tset
  rw [Finset.card_sigma]
  apply Finset.sum_congr rfl
  intro b _
  rw [card_coprime_blocks]

theorem Tset_sub (X B0 : ℕ) (hB : 4 * (B0 * B0) ≤ X) : Tset X B0 ⊆ Vc X := by
  intro x hx
  obtain ⟨b, a⟩ := x
  simp only [Tset, Finset.mem_sigma, Finset.mem_Ioc, Finset.mem_filter, Finset.mem_Ico] at hx
  obtain ⟨⟨hb0, hbB⟩, ⟨hab1, hab2⟩, hcop⟩ := hx
  have hbb : b * b ≤ B0 * B0 := Nat.mul_le_mul hbB hbB
  have h4 : 4 * (b * b) ≤ X := by omega
  have hbpos : 0 < b * b := Nat.mul_pos hb0 hb0
  have hq : 1 ≤ X / (b * b) := (Nat.le_div_iff_mul_le hbpos).2 (by omega)
  have hlt : a < X / (b * b) * b := by
    rw [← aux_sub b _ hq]; exact hab2
  have hab : a * b < X / (b * b) * b * b := mul_lt_mul_of_pos_right hlt hb0
  have hle : X / (b * b) * b * b ≤ X := by
    calc X / (b * b) * b * b = X / (b * b) * (b * b) := by ring
      _ ≤ X := Nat.div_mul_le_self X (b * b)
  unfold Vc
  rw [Finset.mem_filter, mem_pairs]
  exact ⟨⟨by omega, hab1, by omega⟩, hcop.symm⟩

theorem Tset_card_ge (X B0 : ℕ) (hB : 4 * (B0 * B0) ≤ X) :
    (X : ℝ) / 2 * ∑ b ∈ Ioc 0 B0, (Nat.totient b : ℝ) / b / b ≤ (Tset X B0).card := by
  rw [Tset_card, Nat.cast_sum, Finset.mul_sum]
  apply Finset.sum_le_sum
  intro b hb
  obtain ⟨hb0, hbB⟩ := Finset.mem_Ioc.1 hb
  have hbb : b * b ≤ B0 * B0 := Nat.mul_le_mul hbB hbB
  have h4 : 4 * (b * b) ≤ X := by omega
  have hbpos : 0 < b * b := Nat.mul_pos hb0 hb0
  have hq1 : 1 ≤ X / (b * b) := (Nat.le_div_iff_mul_le hbpos).2 (by omega)
  have hbR : (0 : ℝ) < b := by exact_mod_cast hb0
  have hbbR : (0 : ℝ) < (b : ℝ) * b := by positivity
  have h4R : 4 * ((b : ℝ) * b) ≤ X := by exact_mod_cast h4
  have hlt : (X : ℝ) < ((b : ℝ) * b) * (((X / (b * b) : ℕ) : ℝ) + 1) := by
    exact_mod_cast Nat.lt_mul_div_succ X hbpos
  set Q : ℝ := ((X / (b * b) : ℕ) : ℝ) with hQ
  have hQ3 : 3 < Q := by
    by_contra hcon
    push_neg at hcon
    nlinarith [mul_le_mul_of_nonneg_left hcon hbbR.le]
  have hx : (X : ℝ) / (2 * ((b : ℝ) * b)) ≤ Q - 1 := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith [mul_pos hbbR (sub_pos.2 hQ3)]
  rw [Nat.cast_mul, Nat.cast_sub hq1, Nat.cast_one]
  calc (X : ℝ) / 2 * ((Nat.totient b : ℝ) / b / b)
      = (Nat.totient b : ℝ) * ((X : ℝ) / (2 * ((b : ℝ) * b))) := by ring
    _ ≤ (Nat.totient b : ℝ) * (Q - 1) := mul_le_mul_of_nonneg_left hx (Nat.cast_nonneg _)
    _ = (Q - 1) * (Nat.totient b : ℝ) := by ring

theorem gI_ge (X : ℕ) (y : Σ _ : ℕ, ℕ) (hy : y ∈ Vc X) : 1 / Real.sqrt (X : ℝ) ≤ gI y := by
  obtain ⟨b, a⟩ := y
  have hy' := (Finset.mem_filter.1 hy).1
  rw [mem_pairs] at hy'
  obtain ⟨hb1, hba, hX⟩ := hy'
  have hab : 0 < a * b := Nat.mul_pos (by omega) (by omega)
  have habR : (0 : ℝ) < (a : ℝ) * b := by exact_mod_cast hab
  have hXR : (a : ℝ) * b ≤ X := by exact_mod_cast hX
  unfold gI
  exact one_div_le_one_div_of_le (Real.sqrt_pos.2 habR) (Real.sqrt_le_sqrt hXR)

/-- **Counting estimate**: `(1/16) √X ln X ≤ ∑_{primitive (a,b), ab ≤ X} 1/√(ab)`. -/
theorem coprime_gI_lower (X : ℕ) (hX : 256 ≤ X) :
    (1 / 16 : ℝ) * Real.sqrt X * Real.log X ≤ ∑ y ∈ Vc X, gI y := by
  obtain ⟨s, hs⟩ : ∃ s, s = Nat.sqrt X := ⟨_, rfl⟩
  have hle : s * s ≤ X := hs ▸ Nat.sqrt_le X
  have hlt : X < (s + 1) * (s + 1) := hs ▸ Nat.lt_succ_sqrt X
  have hs16 : 16 ≤ s := by
    by_contra h
    push_neg at h
    have h1 : s + 1 ≤ 16 := by omega
    nlinarith [Nat.mul_le_mul h1 h1]
  obtain ⟨B0, hB0⟩ : ∃ B0, B0 = s / 2 := ⟨_, rfl⟩
  have hB8 : 8 ≤ B0 := by omega
  have h2B : 2 * B0 ≤ s := by omega
  have hsB : s ≤ 2 * B0 + 1 := by omega
  have h4 : 4 * (B0 * B0) ≤ X := by
    have := Nat.mul_le_mul h2B h2B
    nlinarith
  have hXB : X < B0 ^ 4 := by
    have h1 : 2 * (B0 + 1) ≤ B0 * B0 := by nlinarith
    calc X < (s + 1) * (s + 1) := hlt
      _ ≤ (2 * (B0 + 1)) * (2 * (B0 + 1)) := Nat.mul_le_mul (by omega) (by omega)
      _ ≤ (B0 * B0) * (B0 * B0) := Nat.mul_le_mul h1 h1
      _ = B0 ^ 4 := by ring
  have hXpos : (0 : ℝ) < X := by exact_mod_cast (by omega : 0 < X)
  have hsx : 0 < Real.sqrt (X : ℝ) := Real.sqrt_pos.2 hXpos
  have hXsq : Real.sqrt (X : ℝ) * Real.sqrt (X : ℝ) = X := Real.mul_self_sqrt hXpos.le
  set sx : ℝ := Real.sqrt (X : ℝ) with hsxdef
  -- log X ≤ 4 log B0
  have hlogB : Real.log X ≤ 4 * Real.log (B0 : ℝ) := by
    have hB0R : (0 : ℝ) < B0 := by exact_mod_cast (by omega : 0 < B0)
    have : (X : ℝ) ≤ (B0 : ℝ) ^ 4 := by exact_mod_cast hXB.le
    calc Real.log X ≤ Real.log ((B0 : ℝ) ^ 4) := Real.log_le_log hXpos this
      _ = 4 * Real.log (B0 : ℝ) := by rw [Real.log_pow]; norm_num
  -- the totient sum
  obtain ⟨B, hB⟩ : ∃ B, B0 = B + 1 := ⟨B0 - 1, by omega⟩
  have hS := totient_log_lower B
  have hlogeq : Real.log ((B : ℝ) + 1) = Real.log (B0 : ℝ) := by
    rw [hB]; push_cast; rfl
  have hS' : (1 / 2 : ℝ) * Real.log (B0 : ℝ) ≤
      ∑ b ∈ Ioc 0 B0, (Nat.totient b : ℝ) / b / b := by
    rw [← hlogeq, hB]; exact hS
  have hT := Tset_card_ge X B0 h4
  have hcard : ((Tset X B0).card : ℝ) ≤ (Vc X).card := by
    exact_mod_cast Finset.card_le_card (Tset_sub X B0 h4)
  have hV : (X : ℝ) / 16 * Real.log X ≤ (Vc X).card := by
    have h1 : (X : ℝ) / 2 * ((1 / 2 : ℝ) * Real.log (B0 : ℝ)) ≤
        (X : ℝ) / 2 * ∑ b ∈ Ioc 0 B0, (Nat.totient b : ℝ) / b / b :=
      mul_le_mul_of_nonneg_left hS' (by positivity)
    nlinarith [hlogB, hXpos]
  -- sum of gI
  have hsum : ((Vc X).card : ℝ) * (1 / Real.sqrt X) ≤ ∑ y ∈ Vc X, gI y := by
    have : ∑ y ∈ Vc X, (1 / Real.sqrt (X : ℝ)) ≤ ∑ y ∈ Vc X, gI y :=
      Finset.sum_le_sum (fun y hy => gI_ge X y hy)
    rwa [Finset.sum_const, nsmul_eq_mul] at this
  have key : ∀ (x L r : ℝ), 0 < r → r * r = x →
      (1 / 16 : ℝ) * r * L = (x / 16 * L) * (1 / r) := by
    intro x L r hr h
    subst h
    field_simp <;> ring
  calc (1 / 16 : ℝ) * Real.sqrt X * Real.log X
      = ((X : ℝ) / 16 * Real.log X) * (1 / sx) := key (X : ℝ) (Real.log X) sx hsx hXsq
    _ ≤ ((Vc X).card : ℝ) * (1 / Real.sqrt X) :=
        mul_le_mul_of_nonneg_right hV (by positivity)
    _ ≤ ∑ y ∈ Vc X, gI y := hsum

end Sladkey
end DirichletDivisor
