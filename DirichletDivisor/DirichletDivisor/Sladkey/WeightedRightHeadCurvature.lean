import DirichletDivisor.Sladkey.WeightedHeadCurvature
import DirichletDivisor.Sladkey.SurvBlockRight
import DirichletDivisor.Sladkey.RightLineage

set_option linter.style.whitespace false

/-!
# Sladkey (weighted): `5/12`-curvature of a branching right child with a wide right child (WP1 (a))

Closes the case "head = right child `R'` of a right child `P`" at curvature `k = 5/12`, i.e.
`144 D³ ≤ 25 n`, which is all the weighted entry bounds need (`eps ≤ 6 ≤ 13/2`).

Why not `2/5`: the two available facts are the right-block inequality (`right_block_node`) and
`1560 q D² ≤ n` (`right_child_B`).  The first is strong for `D ≥ ~430 q`, the second for `D ≤ 249.6 q`;
in between they only give `n/D³ ≳ 5.99 < 6.25`.  Both give `≥ 5.76` everywhere, hence `5/12`.

Block part (`D ≥ 270 q`).  With `a = √p`, `d = √D`, the block inequality reads `2 < √n · E / (a d)`,
`E = d (K - 2p) + 2 a (p - q)`.  Rationalizing, `E · Q = 3p - q - K` with
`Q = 2 a (p - q) + d (2p - K) > 0`, which removes the cancellation.  Together with
`a d ≥ p + (K-1)/2` this reduces to the sqrt-free polynomial inequality `rightBand_poly`.
-/

namespace DirichletDivisor
namespace Sladkey

/-- `D ≥ 270 q` forces `p ≥ 200 q`. -/
theorem rightBand_p_big (p q K D : ℝ) (hq1 : 1 ≤ q) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K) (h270 : 270 * q ≤ D) :
    200 * q ≤ p := by
  by_contra hc
  push_neg at hc
  have hq0 : 0 < q := by linarith
  have hK69 : 69 * q < K := by rw [hD] at h270; linarith
  have h1 := mul_self_lt_mul_self (by linarith : (0 : ℝ) ≤ 69 * q) hK69
  have h2 := mul_lt_mul_of_pos_right hc hq0
  have hq2 : 1 ≤ q * q := by nlinarith
  nlinarith [h1, h2, hq2, hK]

/-- `K ≤ p/7 + 1` once `p ≥ 200 q`. -/
theorem rightBand_K_le (p q K : ℝ) (hq1 : 1 ≤ q) (hp200 : 200 * q ≤ p) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) : K ≤ p / 7 + 1 := by
  have hp0 : 0 < p := by linarith
  have hpq : p * (200 * q) ≤ p * p := mul_le_mul_of_nonneg_left hp200 hp0.le
  by_contra hc
  push_neg at hc
  have h1 := mul_self_lt_mul_self (by linarith : (0 : ℝ) ≤ p / 7 + 1) hc
  nlinarith [h1, hpq, hK, sq_nonneg p, hp0]

/-- Sqrt-free core of the band: `w` stands for `√p · √D`. -/
theorem rightBand_poly (p q K D w : ℝ) (hq1 : 1 ≤ q) (hK0 : 0 ≤ K)
    (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K) (h270 : 270 * q ≤ D)
    (hw : p + K / 2 - 1 / 2 ≤ w) :
    6 * D * (3 * p - q - K) < 10 * p * (p - q) + 5 * (2 * p - K) * w := by
  have hp200 := rightBand_p_big p q K D hq1 hK0 hK hD h270
  have hp2 : 200 ≤ p := by linarith
  have hp0 : 0 < p := by linarith
  have hq0 : 0 < q := by linarith
  have hK7 := rightBand_K_le p q K hq1 hp200 hK0 hK
  have h2pK : 0 ≤ 2 * p - K := by linarith
  have hmul := mul_le_mul_of_nonneg_left hw h2pK
  have hpq : p * (200 * q) ≤ p * p := mul_le_mul_of_nonneg_left hp200 hp0.le
  have hpK : p * K ≤ p * (p / 7 + 1) := mul_le_mul_of_nonneg_left hK7 hp0.le
  have hqK : 0 ≤ q * K := mul_nonneg hq0.le hK0
  have hq2 : 0 ≤ q * q := mul_nonneg hq0.le hq0.le
  have hpp : 200 * p ≤ p * p := by nlinarith [mul_nonneg hp0.le (sub_nonneg.2 hp2)]
  subst hD
  nlinarith [hmul, hpq, hpK, hqK, hq2, hpp, hK, hK0, hp2]

/-- **Right block, quantitative, for `270 q ≤ D`** (real-number form): `(144/25) D³ < n`. -/
theorem rightBand_kappa_real (n p q K D : ℝ) (hn : 0 < n) (hq1 : 1 ≤ q)
    (hK0 : 0 ≤ K) (hK : K ^ 2 = 4 * p * q + 1) (hD : D = p + q + K)
    (h270 : 270 * q ≤ D)
    (hY : 2 < ((K * Real.sqrt (n / p) - (K + 2 * q) * Real.sqrt (n / D)) +
        ((K + 2 * p) * Real.sqrt (n / D) - 2 * Real.sqrt (p * n)))) :
    144 / 25 * D ^ 3 < n := by
  by_contra hc
  push_neg at hc
  have hp200 := rightBand_p_big p q K D hq1 hK0 hK hD h270
  have hp0 : 0 < p := by linarith
  have hq0 : 0 < q := by linarith
  have hD0 : 0 < D := by linarith
  have hK7 := rightBand_K_le p q K hq1 hp200 hK0 hK
  have hs0 : 0 < Real.sqrt n := Real.sqrt_pos.2 hn
  have ha0 : 0 < Real.sqrt p := Real.sqrt_pos.2 hp0
  have hd0 : 0 < Real.sqrt D := Real.sqrt_pos.2 hD0
  have hs2 : Real.sqrt n ^ 2 = n := Real.sq_sqrt hn.le
  have ha2 : Real.sqrt p ^ 2 = p := Real.sq_sqrt hp0.le
  have hd2 : Real.sqrt D ^ 2 = D := Real.sq_sqrt hD0.le
  rw [Real.sqrt_div hn.le, Real.sqrt_div hn.le, Real.sqrt_mul hp0.le] at hY
  generalize Real.sqrt n = s at hY hs0 hs2
  generalize Real.sqrt p = a at hY ha0 ha2
  generalize Real.sqrt D = d at hY hd0 hd2
  -- clear denominators: `2 a d < s (K d + 2 (p - q) a - 2 a² d)`
  have e1 : a * d * ((K * (s / a) - (K + 2 * q) * (s / d)) +
      ((K + 2 * p) * (s / d) - 2 * (a * s))) =
      s * (K * d + 2 * (p - q) * a - 2 * a ^ 2 * d) := by
    field_simp
    ring
  have hY2 : 2 * (a * d) < s * (K * d + 2 * (p - q) * a - 2 * a ^ 2 * d) := by
    have h := mul_lt_mul_of_pos_left hY (mul_pos ha0 hd0)
    rw [e1] at h
    linarith
  rw [ha2] at hY2
  -- rationalize
  obtain ⟨Q, hQdef⟩ : ∃ Q : ℝ, Q = 2 * a * (p - q) + d * (2 * p - K) := ⟨_, rfl⟩
  have h2pK : 0 ≤ 2 * p - K := by linarith
  have hpq : 0 < p - q := by linarith
  have hQ0 : 0 < Q := by
    rw [hQdef]
    exact add_pos_of_pos_of_nonneg (mul_pos (by linarith) hpq) (mul_nonneg hd0.le h2pK)
  have hEQ : (K * d + 2 * (p - q) * a - 2 * p * d) * Q = 3 * p - q - K := by
    rw [hQdef]
    linear_combination (4 * (p - q) ^ 2) * ha2 + (-(K - 2 * p) ^ 2) * hd2 +
      (-(K - 2 * p) ^ 2) * hD + (-K + 3 * p - q) * hK
  have h3pos : 0 < 3 * p - q - K := by linarith
  have hlt := mul_lt_mul_of_pos_right hY2 hQ0
  have hlt2 : 2 * (a * d) * Q < s * (3 * p - q - K) := by
    have e : s * (K * d + 2 * (p - q) * a - 2 * p * d) * Q =
        s * ((K * d + 2 * (p - q) * a - 2 * p * d) * Q) := by ring
    rw [e, hEQ] at hlt
    exact hlt
  -- `s ≤ (12/5) d³`
  have hd6 : d ^ 6 = D ^ 3 := by rw [← hd2]; ring
  have hs_le : s ≤ 12 / 5 * d ^ 3 := by
    by_contra hcon
    push_neg at hcon
    have hd3 := pow_pos hd0 3
    have h1 := mul_self_lt_mul_self (by linarith : (0 : ℝ) ≤ 12 / 5 * d ^ 3) hcon
    have h6 : (12 / 5 * d ^ 3) * (12 / 5 * d ^ 3) = 144 / 25 * D ^ 3 := by
      rw [← hd6]; ring
    nlinarith [h1, h6, hs2, hc]
  have hle := mul_le_mul_of_nonneg_right hs_le h3pos.le
  have key : d * (2 * a * Q) < d * (12 / 5 * D * (3 * p - q - K)) := by
    have e2 : d * (12 / 5 * D * (3 * p - q - K)) = 12 / 5 * d ^ 3 * (3 * p - q - K) := by
      rw [← hd2]; ring
    have e3 : d * (2 * a * Q) = 2 * (a * d) * Q := by ring
    rw [e2, e3]
    exact lt_of_lt_of_le hlt2 hle
  have h5 : 2 * a * Q < 12 / 5 * D * (3 * p - q - K) := lt_of_mul_lt_mul_left key hd0.le
  -- `a d ≥ p + (K - 1)/2`
  have hadsq : a * d * (a * d) = p * D := by
    have e : a * d * (a * d) = a ^ 2 * d ^ 2 := by ring
    rw [e, ha2, hd2]
  have hw : p + K / 2 - 1 / 2 ≤ a * d := by
    by_contra hcon
    push_neg at hcon
    have h1 := mul_self_lt_mul_self (mul_pos ha0 hd0).le hcon
    have e' : p * D = p * (p + q + K) := by rw [hD]
    nlinarith [h1, hadsq, e', hK]
  have hpoly := rightBand_poly p q K D (a * d) hq1 hK0 hK hD h270 hw
  have eaQ : a * Q = 2 * p * (p - q) + (a * d) * (2 * p - K) := by
    rw [hQdef]
    linear_combination (2 * (p - q)) * ha2
  linarith [h5, eaQ, hpoly]

/-- Node form of `rightBand_kappa_real` (same hypotheses as `right_block_kappa`, with `270 q ≤ D`
replacing `1000 q ≤ D` and `400 ≤ D`; conclusion `(144/25) D³ < n` instead of `(25/4) D³ < n`). -/
theorem right_block_kappa_band (n C : ℕ) (N2 L R : Node) (w : ℕ) (hI : OffInv n N2)
    (hp : 0 < N2.F.p) (hq : 0 < N2.F.q) (hn : 0 < n) (hg : gOf n N2 < eps1 n N2 - 1)
    (h270 : 270 * N2.F.q ≤ N2.F.D)
    (h : stepCore n C N2 = .branch w L R) : 144 / 25 * (N2.F.D : ℝ) ^ 3 < n := by
  have hY := right_block_node n C N2 L R w hI hp hn hg h
  have hKR : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.q : ℝ) + 1 := by
    exact_mod_cast N2.F.K_sq
  have hDR : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by
    exact_mod_cast N2.F.D_eq
  have h270R : 270 * (N2.F.q : ℝ) ≤ (N2.F.D : ℝ) := by exact_mod_cast h270
  have hq1 : (1 : ℝ) ≤ (N2.F.q : ℝ) := by exact Nat.one_le_cast.mpr hq
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  exact rightBand_kappa_real (n : ℝ) (N2.F.p : ℝ) (N2.F.q : ℝ) (N2.F.K : ℝ) (N2.F.D : ℝ)
    hnR hq1 (Nat.cast_nonneg _) hKR hDR h270R hY

/-- **Right child survival, in terms of the parent.**  If `R` is the right child of the branch `P`
and `R.h ≥ 11`, then `1560 · q_P · D_P² ≤ n` (`right_child_K_small` with `C = 10`,
`K_R² = 4 D_P q_P + 1`). -/
theorem right_child_B (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p) (hq : 0 < P.F.q)
    (hbox : BoxAt n (postStrip n P)) (hn6 : 1000000 ≤ n) (hR11 : 10 + 1 ≤ R.h) :
    1560 * (P.F.q : ℝ) * (P.F.D : ℝ) ^ 2 ≤ (n : ℝ) := by
  have hn : 0 < n := by omega
  have hRF := (step_branch_F n 10 P L R w hP).2
  have hRp : R.F.p = P.F.D := by simp [hRF, Farey.rightChild_p]
  have hRq : R.F.q = P.F.q := by simp [hRF]
  have hqn : 1000000 ≤ P.F.q * n := by
    have h1 : 1 * n ≤ P.F.q * n := Nat.mul_le_mul (Nat.succ_le_of_lt hq) le_rfl
    omega
  have key := right_child_K_small n 10 hn P L R w hP hp hI hbox 10 hR11 le_rfl hqn
  have hq0 : (0 : ℝ) < (P.F.q : ℝ) := by exact_mod_cast hq
  have hD0 : (0 : ℝ) < (P.F.D : ℝ) := by
    have : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    exact_mod_cast this
  have hRpR : (R.F.p : ℝ) = (P.F.D : ℝ) := by exact_mod_cast hRp
  have hRqR : (R.F.q : ℝ) = (P.F.q : ℝ) := by exact_mod_cast hRq
  have hKR : (R.F.K : ℝ) ^ 2 = 4 * (R.F.p : ℝ) * (R.F.q : ℝ) + 1 := by
    exact_mod_cast R.F.K_sq
  rw [hRpR, hRqR] at hKR
  push_cast at key
  have h4 : (R.F.K : ℝ) ^ 4 = (4 * (P.F.D : ℝ) * (P.F.q : ℝ) + 1) ^ 2 := by
    rw [show (R.F.K : ℝ) ^ 4 = ((R.F.K : ℝ) ^ 2) ^ 2 by ring, hKR]
  have h5 : 16 * (P.F.D : ℝ) ^ 2 * (P.F.q : ℝ) ^ 2 ≤ (R.F.K : ℝ) ^ 4 := by
    rw [h4]
    nlinarith [mul_pos hD0 hq0]
  by_contra hc
  push_neg at hc
  have h6 := mul_lt_mul_of_pos_left hc hq0
  nlinarith [h5, key, h6]

/-- **`5/12`-curvature of a branching right child `P` whose right child `R` is wide** (`11 ≤ R.h`):
the right-of-right case of WP1 (a).  `hg` is the right-child hypothesis `g < ε₁ - 1` for the
post-strip node, as required by `right_block_node`. -/
theorem right_head_curvature_five_twelfths (n : ℕ) (P L R : Node) (w : ℕ)
    (hP : step n 10 P = .branch w L R) (hI : OffInv n P) (hp : 0 < P.F.p) (hq : 0 < P.F.q)
    (hbox : BoxAt n (postStrip n P)) (hn6 : 1000000 ≤ n) (hR11 : 10 + 1 ≤ R.h)
    (hg : gOf n (postStrip n P) < eps1 n (postStrip n P) - 1) :
    (P.F.D : ℝ) ≤ (5 / 12 : ℝ) * Real.sqrt ((n : ℝ) / (P.F.D : ℝ)) := by
  have hn : 0 < n := by omega
  have hB := right_child_B n P L R w hP hI hp hq hbox hn6 hR11
  have hdim := step_branch_dims n 10 P L R w hP
  have hcore : stepCore n 10 (postStrip n P) = .branch w L R := by
    rw [← step_eq_core n 10 P hdim.1 hdim.2]
    exact hP
  have hq0 : (0 : ℝ) < (P.F.q : ℝ) := by exact_mod_cast hq
  have hDpos : (0 : ℝ) < (P.F.D : ℝ) := by
    have : 0 < P.F.D := lt_of_lt_of_le hp P.F.p_lt_D.le
    exact_mod_cast this
  have hnpos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hcube : (P.F.D : ℝ) ^ 3 ≤ (5 / 12 : ℝ) ^ 2 * (n : ℝ) := by
    by_cases hc : 270 * P.F.q ≤ P.F.D
    · have hblock := right_block_kappa_band n 10 (postStrip n P) L R w (postStrip_inv n P hI)
        (by rw [postStrip_F]; exact hp) (by rw [postStrip_F]; exact hq) hn hg
        (by rw [postStrip_F]; exact hc) hcore
      rw [postStrip_F] at hblock
      nlinarith [hblock]
    · push_neg at hc
      have hcR : (P.F.D : ℝ) < 270 * (P.F.q : ℝ) := by exact_mod_cast hc
      have h1 : (P.F.D : ℝ) * (P.F.D : ℝ) ^ 2 ≤ 270 * (P.F.q : ℝ) * (P.F.D : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_right hcR.le (sq_nonneg _)
      nlinarith [h1, hB, mul_pos hq0 (pow_pos hDpos 2)]
  exact hk_of_cube (P.F.D : ℝ) (n : ℝ) (5 / 12) hDpos hnpos (by norm_num) hcube

end Sladkey
end DirichletDivisor
