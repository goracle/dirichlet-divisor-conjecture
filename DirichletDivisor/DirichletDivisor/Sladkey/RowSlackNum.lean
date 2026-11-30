import DirichletDivisor.Sladkey.RowSlack

set_option linter.style.whitespace false

/-!
# Sladkey: numerical bounds for `r_q`  (right_chain_strips Lemma 2)

`r_q(ε) = √(Q(ε+1)+(ε+1)²) − √(Qε+ε²)` is decreasing, and for `Q = Q_q ≥ 4000`
(`qn ≥ 10⁶`), with `√Q = 2 (qn)^{1/4}`:

* `Rq_ge_041`  : `r_q(ε) ≥ 0.41 √Q`  for `0 ≤ ε ≤ 1`      (`r_q(1) ≥ 0.82 (qn)^{1/4}`);
* `Rq_ge_0779` : `r_q(ε) ≥ 0.779 √Q` for `0 ≤ ε ≤ 0.0635`  (`≥ 1.558 (qn)^{1/4}`);
* `Rq_ge_066`  : `r_q(ε) ≥ 0.66 √Q`  for `0 ≤ ε ≤ 0.1815`  (`≥ 1.32 (qn)^{1/4}`).

Proof: `r_q(ε)(A + B) = Q + 2ε + 1 ≥ Q` with `A + B ≤ (c₁ + c₀)√Q` by monotonicity in `ε`
(compare at `ε₀`), then `√Q ≤ (c₁ + c₀) r_q`.  No derivative is used.
-/

namespace DirichletDivisor
namespace Sladkey

theorem Rq_aux (Q e c c1 c0 s A B : ℝ) (hs : 0 < s) (hs2 : s ^ 2 = Q) (he : 0 ≤ e)
    (hA2 : A ^ 2 = Q * (e + 1) + (e + 1) ^ 2) (hB2 : B ^ 2 = Q * e + e ^ 2)
    (hBA : B ≤ A) (hAs : A ≤ c1 * s) (hBs : B ≤ c0 * s) (hcp : 0 ≤ c)
    (hc : c * (c1 + c0) ≤ 1) : c * s ≤ A - B := by
  have hd : (A - B) * (A + B) = Q + 2 * e + 1 := by linear_combination hA2 - hB2
  have h1 : s ^ 2 ≤ (A - B) * ((c1 + c0) * s) := by
    have hAB : A + B ≤ (c1 + c0) * s := by linarith
    have := mul_le_mul_of_nonneg_left hAB (sub_nonneg.2 hBA)
    nlinarith [this, hd, hs2, he]
  have h2 : s ≤ (A - B) * (c1 + c0) := by
    have : s * s ≤ ((A - B) * (c1 + c0)) * s := by nlinarith [h1]
    exact le_of_mul_le_mul_right this hs
  have h3 : 0 ≤ A - B := sub_nonneg.2 hBA
  nlinarith [mul_le_mul_of_nonneg_left h2 hcp, mul_le_mul_of_nonneg_right hc h3]

theorem Rq_ge_gen (Q e e0 c1 c0 c : ℝ) (hQ : 0 < Q) (he : 0 ≤ e) (hee : e ≤ e0)
    (hc1 : Q * (e0 + 1) + (e0 + 1) ^ 2 ≤ c1 ^ 2 * Q) (hc0 : Q * e0 + e0 ^ 2 ≤ c0 ^ 2 * Q)
    (hc1p : 0 ≤ c1) (hc0p : 0 ≤ c0) (hcp : 0 ≤ c) (hc : c * (c1 + c0) ≤ 1) :
    c * Real.sqrt Q ≤ Rq Q e := by
  have he0 : 0 ≤ e0 := le_trans he hee
  have hs : 0 < Real.sqrt Q := Real.sqrt_pos.2 hQ
  have hs2 : Real.sqrt Q ^ 2 = Q := Real.sq_sqrt hQ.le
  have hA2 : Real.sqrt (Q * (e + 1) + (e + 1) ^ 2) ^ 2 = Q * (e + 1) + (e + 1) ^ 2 :=
    Real.sq_sqrt (by positivity)
  have hB2 : Real.sqrt (Q * e + e ^ 2) ^ 2 = Q * e + e ^ 2 := Real.sq_sqrt (by positivity)
  have hBA : Real.sqrt (Q * e + e ^ 2) ≤ Real.sqrt (Q * (e + 1) + (e + 1) ^ 2) :=
    Real.sqrt_le_sqrt (by nlinarith)
  have hA : Real.sqrt (Q * (e + 1) + (e + 1) ^ 2) ≤ Real.sqrt (Q * (e0 + 1) + (e0 + 1) ^ 2) :=
    Real.sqrt_le_sqrt (by nlinarith)
  have hB : Real.sqrt (Q * e + e ^ 2) ≤ Real.sqrt (Q * e0 + e0 ^ 2) :=
    Real.sqrt_le_sqrt (by nlinarith)
  have hA0 : Real.sqrt (Q * (e0 + 1) + (e0 + 1) ^ 2) ≤ c1 * Real.sqrt Q :=
    Real.sqrt_le_iff.2 ⟨mul_nonneg hc1p hs.le, by rw [mul_pow, hs2]; exact hc1⟩
  have hB0 : Real.sqrt (Q * e0 + e0 ^ 2) ≤ c0 * Real.sqrt Q :=
    Real.sqrt_le_iff.2 ⟨mul_nonneg hc0p hs.le, by rw [mul_pow, hs2]; exact hc0⟩
  exact Rq_aux Q e c c1 c0 (Real.sqrt Q) _ _ hs hs2 he hA2 hB2 hBA (le_trans hA hA0)
    (le_trans hB hB0) hcp hc

theorem Rq_ge_041 (Q e : ℝ) (hQ : 4000 ≤ Q) (he : 0 ≤ e) (he1 : e ≤ 1) :
    41 / 100 * Real.sqrt Q ≤ Rq Q e :=
  Rq_ge_gen Q e 1 (1415 / 1000) (10002 / 10000) (41 / 100) (by linarith) he he1
    (by nlinarith [hQ]) (by nlinarith [hQ]) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)

theorem Rq_ge_0779 (Q e : ℝ) (hQ : 4000 ≤ Q) (he : 0 ≤ e) (he1 : e ≤ 127 / 2000) :
    779 / 1000 * Real.sqrt Q ≤ Rq Q e :=
  Rq_ge_gen Q e (127 / 2000) (10315 / 10000) (252 / 1000) (779 / 1000) (by linarith) he he1
    (by nlinarith [hQ]) (by nlinarith [hQ]) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)

theorem Rq_ge_066 (Q e : ℝ) (hQ : 4000 ≤ Q) (he : 0 ≤ e) (he1 : e ≤ 363 / 2000) :
    66 / 100 * Real.sqrt Q ≤ Rq Q e :=
  Rq_ge_gen Q e (363 / 2000) (10875 / 10000) (4263 / 10000) (66 / 100) (by linarith) he he1
    (by nlinarith [hQ]) (by nlinarith [hQ]) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num)

end Sladkey
end DirichletDivisor
