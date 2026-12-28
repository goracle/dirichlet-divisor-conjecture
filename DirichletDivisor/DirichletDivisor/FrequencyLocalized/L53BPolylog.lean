module

public import DirichletDivisor.FrequencyLocalized.L53TotalCost
public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableL53

@[expose] public section

set_option linter.style.whitespace false

/-!
# `l53B` is polynomial in the size parameter

For tables of Phase 1 (`R ≤ 2`, `|w|,|z| ≤ 2`, `z - w ≤ 1`), the size bound `l53B` of the leaf
op count is at most `10^5 (S+1)^3`, where `S` bounds `l`, `c`, `log₂ n` and `log₂(1/η0)`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

theorem farCoeff_norm_le (l i : ℕ) (hi : i ≤ l) : ‖farCoeff l i‖ ≤ (l.factorial : ℝ) := by
  unfold farCoeff
  rw [norm_mul, norm_div, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul,
    Complex.norm_natCast, Complex.norm_natCast, norm_pow, norm_div, norm_one]
  have hπ : (1 : ℝ) < 2 * Real.pi := by linarith [Real.pi_gt_three]
  have h1 : ‖(2 * (Real.pi : ℂ) * Complex.I)‖ = 2 * Real.pi := by
    simp [Complex.norm_mul, abs_of_pos Real.pi_pos]
  rw [h1]
  have hf : (1 : ℝ) ≤ (i.factorial : ℝ) := by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero i)
  have hp : (1 / (2 * Real.pi)) ^ (l - i + 1) ≤ 1 := pow_le_one₀ (by positivity)
    (by rw [div_le_one (by positivity)]; exact hπ.le)
  have hl : (0 : ℝ) ≤ (l.factorial : ℝ) := Nat.cast_nonneg _
  calc (l.factorial : ℝ) / (i.factorial : ℝ) * (1 / (2 * Real.pi)) ^ (l - i + 1)
      ≤ (l.factorial : ℝ) / 1 * 1 := by
        apply mul_le_mul (div_le_div_of_nonneg_left hl one_pos hf) hp (by positivity) (by positivity)
    _ = _ := by ring

theorem clog_le_of_le_pow_real (x : ℝ) (E : ℕ) (hx : x ≤ (2 : ℝ) ^ E) : Nat.clog 2 ⌈x⌉₊ ≤ E := by
  apply Nat.clog_le_of_le_pow
  have : ⌈x⌉₊ ≤ 2 ^ E := by
    apply Nat.ceil_le.2
    exact_mod_cast hx
  exact this

theorem nearC0_le (l T : ℕ) (R : ℝ) (hR0 : 0 ≤ R) (hR2 : R ≤ 2) :
    nearC0 l T R ≤ 1 + (T : ℝ) * ((l + T : ℕ) : ℝ) * (2 * ((l + T).factorial : ℝ) * 2 ^ (l + T)) := by
  unfold nearC0
  have hterm : ∀ i' ∈ range T, ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j) ≤
      ((l + T : ℕ) : ℝ) * (2 * ((l + T).factorial : ℝ) * 2 ^ (l + T)) := by
    intro i' hi'
    have hi := mem_range.1 hi'
    have hs1 : ∑ j ∈ range (l + i' + 1), ‖farCoeff (l + i') j‖ * (2 * R ^ j) ≤
        ∑ j ∈ range (l + i' + 1), ((l + T).factorial : ℝ) * (2 * 2 ^ (l + T)) := by
      refine Finset.sum_le_sum fun j hj => ?_
      have hj' := mem_range.1 hj
      have h1 := farCoeff_norm_le (l + i') j (by omega)
      have h2 : ((l + i').factorial : ℝ) ≤ ((l + T).factorial : ℝ) := by
        exact_mod_cast Nat.factorial_le (by omega)
      have h3 : R ^ j ≤ 2 ^ (l + T) :=
        (pow_le_pow_left₀ hR0 hR2 j).trans (pow_le_pow_right₀ (by norm_num) (by omega))
      apply mul_le_mul (h1.trans h2) (by linarith) (by positivity) (by positivity)
    have hs2 : ∑ j ∈ range (l + i' + 1), ((l + T).factorial : ℝ) * (2 * 2 ^ (l + T)) =
        ((l + i' + 1 : ℕ) : ℝ) * (((l + T).factorial : ℝ) * (2 * 2 ^ (l + T))) := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have hs3 : ((l + i' + 1 : ℕ) : ℝ) * (((l + T).factorial : ℝ) * (2 * 2 ^ (l + T))) ≤
        ((l + T : ℕ) : ℝ) * (((l + T).factorial : ℝ) * (2 * 2 ^ (l + T))) := by
      apply mul_le_mul_of_nonneg_right _ (by positivity)
      exact_mod_cast (by omega : l + i' + 1 ≤ l + T)
    calc _ ≤ _ := hs1
      _ = _ := hs2
      _ ≤ _ := hs3
      _ = _ := by ring
  have := Finset.sum_le_sum hterm
  rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
  linarith

theorem nearC0_le_pow (l T : ℕ) (R : ℝ) (hR0 : 0 ≤ R) (hR2 : R ≤ 2) :
    nearC0 l T R ≤ (2 : ℝ) ^ ((l + T) * (l + T) + 3 * (l + T) + 2) := by
  refine (nearC0_le l T R hR0 hR2).trans ?_
  set Q : ℕ := l + T with hQ
  have hTQ : T ≤ Q := by omega
  have hQ2 : Q ≤ 2 ^ Q := (Nat.lt_two_pow_self).le
  have hfac : Q.factorial ≤ 2 ^ (Q * Q) := by
    calc Q.factorial ≤ Q ^ Q := Nat.factorial_le_pow Q
      _ ≤ (2 ^ Q) ^ Q := Nat.pow_le_pow_left hQ2 Q
      _ = 2 ^ (Q * Q) := by rw [← pow_mul]
  have key : 1 + T * Q * (2 * Q.factorial * 2 ^ Q) ≤ 2 ^ (Q * Q + 3 * Q + 2) := by
    have h1 : T * Q * (2 * Q.factorial * 2 ^ Q) ≤ 2 ^ Q * 2 ^ Q * (2 * 2 ^ (Q * Q) * 2 ^ Q) :=
      Nat.mul_le_mul (Nat.mul_le_mul (hTQ.trans hQ2) hQ2)
        (Nat.mul_le_mul (Nat.mul_le_mul le_rfl hfac) le_rfl)
    have h2 : 2 ^ Q * 2 ^ Q * (2 * 2 ^ (Q * Q) * 2 ^ Q) = 2 ^ (Q * Q + 3 * Q + 1) := by
      rw [show Q * Q + 3 * Q + 1 = 1 + (Q * Q) + Q + Q + Q by ring, pow_add, pow_add, pow_add, pow_add]
      ring
    have h3 : 1 ≤ 2 ^ (Q * Q + 3 * Q + 1) := Nat.one_le_two_pow
    calc 1 + T * Q * (2 * Q.factorial * 2 ^ Q) ≤ 2 ^ (Q * Q + 3 * Q + 1) + 2 ^ (Q * Q + 3 * Q + 1) :=
          Nat.add_le_add h3 (h1.trans h2.le)
      _ = 2 ^ (Q * Q + 3 * Q + 2) := by ring
  exact_mod_cast key

theorem exp_le_four_pow (n : ℕ) : Real.exp (n : ℝ) ≤ 4 ^ n := by
  rw [← Real.exp_one_pow]
  have : Real.exp 1 ≤ 4 := by have := Real.exp_one_lt_d9; linarith
  exact pow_le_pow_left₀ (Real.exp_pos 1).le this n

theorem l53Tb_le (R w z η0 : ℝ) (l S : ℕ) (hR0 : 0 ≤ R) (hR2 : R ≤ 2) (hwz : w ≤ z)
    (hzw : z - w ≤ 1) (hη0 : 0 < η0) (hηS : 1 / η0 ≤ (2 : ℝ) ^ S) :
    l53Tb R w z η0 l ≤ l + S + 6 := by
  unfold l53Tb
  have : Nat.clog 2 ⌈4 * 8 * R ^ l * (z - w) / η0⌉₊ ≤ l + S + 5 := by
    apply clog_le_of_le_pow_real
    have h1 : R ^ l ≤ 2 ^ l := pow_le_pow_left₀ hR0 hR2 l
    have hzw0 : 0 ≤ z - w := by linarith
    calc 4 * 8 * R ^ l * (z - w) / η0 = 4 * 8 * R ^ l * (z - w) * (1 / η0) := by ring
      _ ≤ 4 * 8 * 2 ^ l * 1 * 2 ^ S := by
          apply mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left h1 (by norm_num)) hzw
            hzw0 (by positivity)) hηS (by positivity) (by positivity)
      _ = 2 ^ (l + S + 5) := by rw [pow_add, pow_add]; norm_num; ring
  omega

theorem l53Nb_le (w z : ℝ) (hwz : w ≤ z) (hzw : z - w ≤ 1) : l53Nb w z ≤ 52 := by
  unfold l53Nb
  have h : ⌈Real.pi * 16 * (z - w)⌉₊ ≤ 51 := by
    apply Nat.ceil_le.2
    have := Real.pi_lt_d2
    have hzw0 : 0 ≤ z - w := by linarith
    push_cast
    nlinarith
  omega

theorem l53EtaMin_inv_le (R w z η0 : ℝ) (l S : ℕ) (hR0 : 0 ≤ R) (hR2 : R ≤ 2) (hwz : w ≤ z)
    (hzw : z - w ≤ 1) (hη0 : 0 < η0) (hηS : 1 / η0 ≤ (2 : ℝ) ^ S) :
    1 / l53EtaMin R w z η0 l ≤
      (2 : ℝ) ^ (613 + ((l + l53Tb R w z η0 l) * (l + l53Tb R w z η0 l) +
        3 * (l + l53Tb R w z η0 l) + 2) + S) := by
  set T := l53Tb R w z η0 l with hT
  have hNb := l53Nb_le w z hwz hzw
  have hNbpos : (0 : ℝ) < (l53Nb w z : ℝ) := by unfold l53Nb; positivity
  have hNbR : (l53Nb w z : ℝ) ≤ 52 := by exact_mod_cast hNb
  have hC := nearC0_le_pow l T R hR0 hR2
  have hC1 := nearC0_pos l T R hR0
  have hexp : Real.exp (2 * Real.pi * 16 * (1 + R)) ≤ 2 ^ 606 := by
    have h1 : 2 * Real.pi * 16 * (1 + R) ≤ ((303 : ℕ) : ℝ) := by
      have := Real.pi_lt_d2
      push_cast
      nlinarith
    calc Real.exp (2 * Real.pi * 16 * (1 + R)) ≤ Real.exp ((303 : ℕ) : ℝ) := Real.exp_le_exp.2 h1
      _ ≤ 4 ^ 303 := exp_le_four_pow 303
      _ = 2 ^ 606 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, ← pow_mul]
  have hepos := Real.exp_pos (2 * Real.pi * 16 * (1 + R))
  unfold l53EtaMin
  rw [one_div_div, div_div_eq_mul_div]
  calc nearC0 l T R * (2 * (l53Nb w z : ℝ) * Real.exp (2 * Real.pi * 16 * (1 + R))) / η0
      = nearC0 l T R * (2 * (l53Nb w z : ℝ) * Real.exp (2 * Real.pi * 16 * (1 + R))) * (1 / η0) := by ring
    _ ≤ 2 ^ ((l + T) * (l + T) + 3 * (l + T) + 2) * ((2 * 52) * 2 ^ 606) * 2 ^ S := by
        apply mul_le_mul (mul_le_mul hC (mul_le_mul (by linarith) hexp hepos.le (by norm_num))
          (by positivity) (by positivity)) hηS (by positivity) (by positivity)
    _ ≤ 2 ^ ((l + T) * (l + T) + 3 * (l + T) + 2) * (2 ^ 7 * 2 ^ 606) * 2 ^ S := by
        gcongr
        norm_num
    _ = _ := by
        rw [← pow_add, ← pow_add, ← pow_add]; ring_nf

theorem l53EtaMin_pos (R w z η0 : ℝ) (l : ℕ) (hR0 : 0 ≤ R) (hη0 : 0 < η0) :
    0 < l53EtaMin R w z η0 l := by
  unfold l53EtaMin
  have := nearC0_pos l (l53Tb R w z η0 l) R hR0
  have hN : (0 : ℝ) < (l53Nb w z : ℝ) := by unfold l53Nb; positivity
  positivity

theorem l53Dn_le (R w z η0 : ℝ) (l S : ℕ) (hR0 : 0 ≤ R) (hR2 : R ≤ 2) (hwz : w ≤ z)
    (hzw : z - w ≤ 1) (hη0 : 0 < η0) (hηS : 1 / η0 ≤ (2 : ℝ) ^ S) :
    l53Dn R w z η0 l ≤ (l + l53Tb R w z η0 l) *
      (8 * (2 * (l + l53Tb R w z η0 l) + (613 + ((l + l53Tb R w z η0 l) * (l + l53Tb R w z η0 l) +
        3 * (l + l53Tb R w z η0 l) + 2) + S) + 6)) := by
  set Q : ℕ := l + l53Tb R w z η0 l with hQ
  unfold l53Dn
  rw [← hQ]
  apply Nat.mul_le_mul_left
  apply Nat.mul_le_mul_left
  apply clog_le_of_le_pow_real
  have hEm := l53EtaMin_inv_le R w z η0 l S hR0 hR2 hwz hzw hη0 hηS
  rw [← hQ] at hEm
  have hQ2 : (Q : ℝ) ≤ 2 ^ Q := by exact_mod_cast (Nat.lt_two_pow_self (n := Q)).le
  have hnum : 3 * (1 + (7 : ℝ) * (Q : ℝ) * 2 ^ Q) ≤ 2 ^ (2 * Q + 5) := by
    have h1 : (1 : ℝ) ≤ 2 ^ Q := one_le_pow₀ (by norm_num)
    calc 3 * (1 + (7 : ℝ) * (Q : ℝ) * 2 ^ Q) ≤ 3 * (2 ^ Q * 2 ^ Q + 7 * 2 ^ Q * 2 ^ Q) := by
          gcongr
          nlinarith
      _ ≤ 2 ^ (2 * Q + 5) := by
          have e : (2 : ℝ) ^ (2 * Q + 5) = 2 ^ Q * 2 ^ Q * 32 := by
            rw [show 2 * Q + 5 = Q + Q + 5 by ring, pow_add, pow_add]; norm_num
          rw [e]
          nlinarith [mul_nonneg (by positivity : (0:ℝ) ≤ 2 ^ Q) (by positivity : (0:ℝ) ≤ 2 ^ Q)]
  have hA : 3 * (1 + (7 : ℝ) * (Q : ℝ) * 2 ^ Q) / l53EtaMin R w z η0 l ≤
      2 ^ (2 * Q + 5) * 2 ^ (613 + (Q * Q + 3 * Q + 2) + S) := by
    rw [div_eq_mul_one_div]
    have hp := one_div_pos.2 (l53EtaMin_pos R w z η0 l hR0 hη0)
    exact mul_le_mul hnum hEm hp.le (by positivity)
  have hone : (1 : ℝ) ≤ 2 ^ (2 * Q + 5) * 2 ^ (613 + (Q * Q + 3 * Q + 2) + S) := by
    rw [← pow_add]; exact one_le_pow₀ (by norm_num)
  calc 1 + 3 * (1 + (7 : ℝ) * ((Q : ℕ) : ℝ) * 2 ^ Q) / l53EtaMin R w z η0 l
      ≤ 1 + 2 ^ (2 * Q + 5) * 2 ^ (613 + (Q * Q + 3 * Q + 2) + S) := by linarith
    _ ≤ 2 ^ (2 * Q + 5) * 2 ^ (613 + (Q * Q + 3 * Q + 2) + S) +
          2 ^ (2 * Q + 5) * 2 ^ (613 + (Q * Q + 3 * Q + 2) + S) := by linarith
    _ = 2 ^ (2 * Q + (613 + (Q * Q + 3 * Q + 2) + S) + 6) := by
        rw [← pow_add]; rw [show 2 * Q + (613 + (Q * Q + 3 * Q + 2) + S) + 6 =
          (2 * Q + 5 + (613 + (Q * Q + 3 * Q + 2) + S)) + 1 by ring, pow_succ]; ring

theorem farWeightSum_le_pow (l : ℕ) (w z : ℝ) (hw : |w| ≤ 2) (hz : |z| ≤ 2) :
    farWeightSum l w z ≤ (2 : ℝ) ^ ((l + 1) * (l + 1) + 3 * (l + 1) + 2) := by
  refine (farWeightSum_le_R l w z 2 hw hz).trans ?_
  have h := nearC0_le_pow l 1 2 (by norm_num) le_rfl
  have e : nearC0 l 1 2 = 1 + ∑ j ∈ range (l + 1), ‖farCoeff l j‖ * (2 * 2 ^ j) := by
    unfold nearC0; simp
  rw [e] at h
  linarith

theorem farDb_le (R w z η0 : ℝ) (n l S : ℕ) (hw : |w| ≤ 2) (hz : |z| ≤ 2) (hη0 : 0 < η0)
    (hηS : 1 / η0 ≤ (2 : ℝ) ^ S) (hn : n ≤ 2 ^ S) :
    farDb n (l + 1) ((1 + farWeightSum l w z) / η0) ≤
      (S + 2 * l + 5) + (((l + 1) * (l + 1) + 3 * (l + 1) + 2) + 1 + S) := by
  unfold farDb nearQ
  apply Nat.clog_le_of_le_pow
  apply Nat.ceil_le.2
  have hfw := farWeightSum_le_pow l w z hw hz
  have hf0 : 0 ≤ farWeightSum l w z := Finset.sum_nonneg fun _ _ => by positivity
  have hnR : (n : ℝ) ≤ 2 ^ S := by exact_mod_cast hn
  have hl2 : ((l + 1 : ℕ) : ℝ) ≤ 2 ^ (l + 1) := by exact_mod_cast (Nat.lt_two_pow_self (n := l + 1)).le
  have hA : 3 * (1 + (n : ℝ) * ((l + 1 : ℕ) : ℝ) * 2 ^ (l + 1)) ≤ 2 ^ (S + 2 * l + 5) := by
    have h1 : (n : ℝ) * ((l + 1 : ℕ) : ℝ) * 2 ^ (l + 1) ≤ 2 ^ S * 2 ^ (l + 1) * 2 ^ (l + 1) := by
      gcongr
    have h2 : (1 : ℝ) ≤ 2 ^ S * 2 ^ (l + 1) * 2 ^ (l + 1) := by
      rw [← pow_add, ← pow_add]; exact one_le_pow₀ (by norm_num)
    have e : (2 : ℝ) ^ (S + 2 * l + 5) = 2 ^ S * 2 ^ (l + 1) * 2 ^ (l + 1) * 8 := by
      rw [show S + 2 * l + 5 = S + (l + 1) + (l + 1) + 3 by ring, pow_add, pow_add, pow_add]
      norm_num
    rw [e]; nlinarith
  have hΛ : (1 + farWeightSum l w z) / η0 ≤ 2 ^ (((l + 1) * (l + 1) + 3 * (l + 1) + 2) + 1 + S) := by
    rw [div_eq_mul_one_div]
    have h1 : 1 + farWeightSum l w z ≤ 2 ^ (((l + 1) * (l + 1) + 3 * (l + 1) + 2) + 1) := by
      have : (1 : ℝ) ≤ 2 ^ ((l + 1) * (l + 1) + 3 * (l + 1) + 2) := one_le_pow₀ (by norm_num)
      rw [pow_succ]; linarith
    rw [pow_add]
    exact mul_le_mul h1 hηS (by positivity) (by positivity)
  have hΛ0 : 0 ≤ (1 + farWeightSum l w z) / η0 := by positivity
  calc 3 * (1 + (n : ℝ) * ((l + 1 : ℕ) : ℝ) * 2 ^ (l + 1)) * ((1 + farWeightSum l w z) / η0)
      ≤ 2 ^ (S + 2 * l + 5) * 2 ^ (((l + 1) * (l + 1) + 3 * (l + 1) + 2) + 1 + S) :=
        mul_le_mul hA hΛ hΛ0 (by positivity)
    _ = _ := by rw [← pow_add]; push_cast; ring_nf

/-- **`l53B` is polynomial in the size scale `S`.** -/
theorem l53B_le (R w z η0 : ℝ) (n l c S : ℕ) (hR0 : 0 ≤ R) (hR2 : R ≤ 2) (hw : |w| ≤ 2)
    (hz : |z| ≤ 2) (hwz : w ≤ z) (hzw : z - w ≤ 1) (hη0 : 0 < η0) (hηS : 1 / η0 ≤ (2 : ℝ) ^ S)
    (hl : l ≤ S) (hc : c ≤ S) (hn : n ≤ 2 ^ S) :
    l53B R w z η0 n l c ≤ 100000 * (S + 1) ^ 3 := by
  have hNb := l53Nb_le w z hwz hzw
  have hTb := l53Tb_le R w z η0 l S hR0 hR2 hwz hzw hη0 hηS
  have hDn := l53Dn_le R w z η0 l S hR0 hR2 hwz hzw hη0 hηS
  have hFd := farDb_le R w z η0 n l S hw hz hη0 hηS hn
  unfold l53B
  set Tb := l53Tb R w z η0 l with hTbdef
  have hQ : l + Tb ≤ 3 * S + 6 := by omega
  have hDn' : l53Dn R w z η0 l ≤ (3 * S + 6) * (8 * (2 * (3 * S + 6) +
      (613 + ((3 * S + 6) * (3 * S + 6) + 3 * (3 * S + 6) + 2) + S) + 6)) := by
    refine hDn.trans ?_
    gcongr
  have hFd' : farDb n (l + 1) ((1 + farWeightSum l w z) / η0) ≤
      (S + 2 * S + 5) + (((S + 1) * (S + 1) + 3 * (S + 1) + 2) + 1 + S) := by
    refine hFd.trans ?_
    gcongr
  have h1 : 1 ≤ S + 1 := by omega
  nlinarith [Nat.zero_le S, hNb, hTb, hDn', hFd', pow_pos (by omega : 0 < S + 1) 3,
    Nat.mul_le_mul h1 h1]

/-- **Op count of one table entry**: a leaf list satisfying `L53Bounds` costs at most
`(7(log₂ n+1)+2) · nearCostEnvelope(10^5 (S+1)^3)`. -/
theorem l53Ops_poly (R t w z η0 : ℝ) (n l c S : ℕ) (fl : List FarLeaf) (nl : Option NearLeaf)
    (hR0 : 0 ≤ R) (hR2 : R ≤ 2) (hw : |w| ≤ 2) (hz : |z| ≤ 2) (hwz : w ≤ z) (hzw : z - w ≤ 1)
    (hη0 : 0 < η0) (hηS : 1 / η0 ≤ (2 : ℝ) ^ S) (hl : l ≤ S) (hc : c ≤ S) (hn : n ≤ 2 ^ S)
    (hb : L53Bounds R η0 t w z n l c fl nl) :
    l53Ops l c fl nl ≤ (7 * (Nat.log 2 n + 1) + 2) * nearCostEnvelope (100000 * (S + 1) ^ 3) := by
  obtain ⟨hlen, hfl, hnl⟩ := hb
  have hΛ : 0 ≤ (1 + farWeightSum l w z) / η0 := by
    have : 0 ≤ farWeightSum l w z := Finset.sum_nonneg fun _ _ => by positivity
    positivity
  refine (l53Ops_le R t w z η0 n l c fl nl hR0 hwz hη0 hfl hnl hΛ).trans ?_
  have hB := l53B_le R w z η0 n l c S hR0 hR2 hw hz hwz hzw hη0 hηS hl hc hn
  have hm : nearCostEnvelope (l53B R w z η0 n l c) ≤ nearCostEnvelope (100000 * (S + 1) ^ 3) := by
    unfold nearCostEnvelope; gcongr
  exact Nat.mul_le_mul (by omega) hm

/-- **Inverse of the table accuracy `η0`** (`TblBounds` form): `1/η0 ≤ 2^(C+2+W+(l+1)A+B)` when
`1/|α'| ≤ 2^A`, `1/ξ ≤ 2^B`, `w+1 ≤ 2^W`, `7(log₂ n+1)+1 ≤ 2^C`, with `η = ξ/(4(w+1))`. -/
theorem eta0_inv_le (a ξ wt : ℝ) (n l A B W C : ℕ) (ha : 0 < a) (hξ : 0 < ξ) (hwt : 0 ≤ wt)
    (hA : 1 / a ≤ (2 : ℝ) ^ A) (hB : 1 / ξ ≤ (2 : ℝ) ^ B) (hW : wt + 1 ≤ (2 : ℝ) ^ W)
    (hC : 7 * ((Nat.log 2 n : ℝ) + 1) + 1 ≤ (2 : ℝ) ^ C) :
    1 / (min 1 (a ^ (l + 1) * (ξ / (4 * (wt + 1)))) / (7 * ((Nat.log 2 n : ℝ) + 1) + 1)) ≤
      (2 : ℝ) ^ (C + 2 + W + (l + 1) * A + B) := by
  have hD : 0 < 7 * ((Nat.log 2 n : ℝ) + 1) + 1 := by positivity
  have hw1 : 0 < wt + 1 := by linarith
  have hx : 0 < a ^ (l + 1) * (ξ / (4 * (wt + 1))) := by positivity
  have hinv : 1 / (a ^ (l + 1) * (ξ / (4 * (wt + 1)))) ≤ (2 : ℝ) ^ (2 + W + (l + 1) * A + B) := by
    have e : 1 / (a ^ (l + 1) * (ξ / (4 * (wt + 1)))) = (1 / a) ^ (l + 1) * (4 * (wt + 1)) * (1 / ξ) := by
      rw [one_div_pow]; field_simp
    rw [e]
    have h1 : (1 / a) ^ (l + 1) ≤ ((2 : ℝ) ^ A) ^ (l + 1) := pow_le_pow_left₀ (by positivity) hA _
    have h2 : 4 * (wt + 1) ≤ 2 ^ (2 + W) := by rw [pow_add]; nlinarith
    calc (1 / a) ^ (l + 1) * (4 * (wt + 1)) * (1 / ξ)
        ≤ ((2 : ℝ) ^ A) ^ (l + 1) * 2 ^ (2 + W) * 2 ^ B :=
          mul_le_mul (mul_le_mul h1 h2 (by positivity) (by positivity)) hB (by positivity)
            (by positivity)
      _ = _ := by rw [← pow_mul, ← pow_add, ← pow_add]; ring_nf
  have hm : 1 / min 1 (a ^ (l + 1) * (ξ / (4 * (wt + 1)))) ≤ (2 : ℝ) ^ (2 + W + (l + 1) * A + B) := by
    rcases min_choice 1 (a ^ (l + 1) * (ξ / (4 * (wt + 1)))) with h | h
    · rw [h]; simp only [div_one]
      exact one_le_pow₀ (by norm_num)
    · rw [h]; exact hinv
  have hmpos : 0 < min 1 (a ^ (l + 1) * (ξ / (4 * (wt + 1)))) := lt_min one_pos hx
  rw [one_div_div, div_eq_mul_one_div]
  calc _ ≤ (2 : ℝ) ^ C * (2 : ℝ) ^ (2 + W + (l + 1) * A + B) :=
        mul_le_mul hC hm (by positivity) (by positivity)
    _ = _ := by rw [← pow_add]; ring_nf

/-- **Ops of one `IsL53Table`**: a table of Phase 1 has leaf lists whose ops, at every shift `y` and
every order `l ≤ S`, are at most `(7(log₂ n0+1)+2) · nearCostEnvelope(10^5 (S+1)^3)`. -/
theorem isL53Table_ops (n0 : ℕ) (a0 αG b0 h w z : ℝ) (i : ℕ) (η : ℝ) (c S L : ℕ) (hLS : L ≤ S)
    (T : ℝ → ℕ → ℂ) (hT : IsL53Table n0 a0 αG b0 h w z i η c T)
    (hR2 : |(-(αG / 2 ^ i))| * (|w| + |z|) ≤ 2) (hw : |w| ≤ 2) (hz : |z| ≤ 2) (hwz : w ≤ z)
    (hzw : z - w ≤ 1) (hη : 0 < η) (hα : 0 < -(αG / 2 ^ i)) (hα1 : -(αG / 2 ^ i) ≤ 1) (hcS : c ≤ S) (hn : n0 ≤ 2 ^ S)
    (hηS : ∀ l ≤ L, 1 / (min 1 (|(-(αG / 2 ^ i))| ^ (l + 1) * η) /
        (7 * ((Nat.log 2 n0 : ℝ) + 1) + 1)) ≤ (2 : ℝ) ^ S) :
    ∃ (fl : ℝ → ℕ → List FarLeaf) (nl : ℝ → ℕ → Option NearLeaf),
      (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * h) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w)
          ((-(αG / 2 ^ i)) * z) l (fl y l) (nl y l)) ∧
      ∀ y, ∀ l ≤ L, l53Ops l c (fl y l) (nl y l) ≤
        (7 * (Nat.log 2 n0 + 1) + 2) * nearCostEnvelope (100000 * (S + 1) ^ 3) := by
  obtain ⟨fl, nl, hval, hb⟩ := hT
  refine ⟨fl, nl, hval, fun y l hl => ?_⟩
  have hη0 : 0 < min 1 (|(-(αG / 2 ^ i))| ^ (l + 1) * η) / (7 * ((Nat.log 2 n0 : ℝ) + 1) + 1) := by
    have : 0 < 7 * ((Nat.log 2 n0 : ℝ) + 1) + 1 := by positivity
    exact div_pos (lt_min one_pos (by positivity)) this
  have hR0 : 0 ≤ |(-(αG / 2 ^ i))| * (|w| + |z|) := by positivity
  have hαa : 0 < |(-(αG / 2 ^ i))| := abs_pos.2 hα.ne'
  have hab : |(-(αG / 2 ^ i))| = -(αG / 2 ^ i) := abs_of_pos hα
  have hw' : |(-(αG / 2 ^ i)) * w| ≤ 2 := by
    rw [abs_mul, hab]; nlinarith [abs_nonneg w]
  have hz' : |(-(αG / 2 ^ i)) * z| ≤ 2 := by
    rw [abs_mul, hab]; nlinarith [abs_nonneg z]
  have hwz' : (-(αG / 2 ^ i)) * w ≤ (-(αG / 2 ^ i)) * z := mul_le_mul_of_nonneg_left hwz hα.le
  have hzw' : (-(αG / 2 ^ i)) * z - (-(αG / 2 ^ i)) * w ≤ 1 := by
    rw [← mul_sub]; nlinarith
  exact l53Ops_poly _ _ (((-(αG / 2 ^ i))) * w) (((-(αG / 2 ^ i))) * z) _ n0 l c S (fl y l) (nl y l)
    hR0 hR2 hw' hz' hwz' hzw' hη0 (hηS l hl) (hl.trans hLS) hcS hn (hb y l)

end ThreeTen
end DirichletDivisor
