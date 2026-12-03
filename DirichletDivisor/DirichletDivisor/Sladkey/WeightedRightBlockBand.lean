import DirichletDivisor.Sladkey.SurvBlockRight

set_option linter.style.whitespace false

/-!
# Sladkey (weighted): right-block inequality for `270 q ≤ D`  (WP1 (a), right-of-right)

Provides `right_block_kappa_band`: `(144/25) D³ < n` for a right-child branch with `270 q ≤ D`,
used by `right_head_curvature_of_right_parent` (`WeightedHeadCurvature.lean`) at curvature `k = 5/12`.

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

end Sladkey
end DirichletDivisor
