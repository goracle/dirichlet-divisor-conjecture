import DirichletDivisor.Sladkey.SurvSpineNode
import DirichletDivisor.Sladkey.SurvLam
import DirichletDivisor.Sladkey.Prop6Final
import DirichletDivisor.Sladkey.Prop6Left
import DirichletDivisor.Sladkey.Prop6RightH
import DirichletDivisor.Sladkey.DLSpine

set_option linter.style.whitespace false

/-!
# Sladkey: non-terminality at the endpoint of a spine in `A`

`C < w` and `C < h` after `postStrip` at the endpoint `N (i+1)` of a spine (`C ≤ 31`).  No ratio
hypotheses (`h400`, `hmo`): `Λ > 40` comes from `lam_gt_forty_small`, the parent curvature `hk`
from `dl_left_spine_curvature_of_endpoint`, and the `ε` post-strip bound from `left_node_inputs`.

* `left_endpoint_dims`  : `Λ − 15/2 < w` (`left_width_succ`), `Λ − 9 < h` (`left_height_final`);
* `right_endpoint_dims` : `Λ − 9 < w` (`right_width_final`), `Λ − 17/2 < h` (`right_height_succ`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_endpoint_dims (n C : ℕ) (hn : 0 < n) (hC : C ≤ 31) (N : ℕ → Node) {i : ℕ}
    (S : IsLeftSpine n N (i + 1)) (R : Node) (w : ℕ)
    (hs : step n C (N i) = .branch w (N (i + 1)) R)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ i + 1 → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ i + 1 →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ i + 1 → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000)
    (hpq : (N (i + 1)).F.p < (N (i + 1)).F.q)
    (hmEnd : ((N (i + 1)).F.m : ℝ) ≤ c * t) (hDEnd : ((N (i + 1)).F.D : ℝ) ≤ 9 * c * t) :
    C < (postStrip n (N (i + 1))).w ∧ C < (postStrip n (N (i + 1))).h := by
  have hcurv := dl_left_spine_curvature_of_endpoint n N S t c ht ht3 hc0 hc hmEnd hDEnd
  have hp : 0 < (N (i + 1)).F.p := S.hp (i + 1) le_rfl
  have hq : 0 < (N (i + 1)).F.q := lt_trans hp hpq
  have hD0 : 0 < (N (i + 1)).F.D := lt_of_lt_of_le hp (N (i + 1)).F.p_lt_D.le
  have hmeq : (N (i + 1)).F.m = (N (i + 1)).F.p := by
    unfold Farey.m
    exact Nat.min_eq_left hpq.le
  have hmp : ((N (i + 1)).F.p : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((N (i + 1)).F.p : ℕ) : ℝ) (((N (i + 1)).F.q : ℕ) : ℝ)
      (((N (i + 1)).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hp) (by exact_mod_cast hq)
      (by exact_mod_cast hD0) ht ht3 hc hmp hDEnd
  obtain ⟨hε, -⟩ := left_node_inputs n hn N S e0 g0 hup hK hA (i + 1) le_rfl
  have hB : eps1 n (postStrip n (N (i + 1))) ≤ 15 / 2 := by linarith
  have hw := left_width_succ n C hn (N i) (N (i + 1)) R w hs (S.hp i (by omega)) (15 / 2)
    (by linarith) hB
  have hh := left_height_final n C hn N S g0 i le_rfl R w hs (hcurv i (by omega)).2.2 hpq.le
    (by linarith)
  have hw' : (31 : ℝ) < ((postStrip n (N (i + 1))).w : ℝ) := by linarith
  have hh' : (31 : ℝ) < ((postStrip n (N (i + 1))).h : ℝ) := by linarith
  have hw'' : 31 < (postStrip n (N (i + 1))).w := by exact_mod_cast hw'
  have hh'' : 31 < (postStrip n (N (i + 1))).h := by exact_mod_cast hh'
  exact ⟨by omega, by omega⟩

theorem right_endpoint_dims (n C : ℕ) (hn : 0 < n) (hC : C ≤ 31) (N : ℕ → Node) {i : ℕ}
    (S : IsRightSpine n N (i + 1)) (L : Node) (w : ℕ)
    (hs : step n C (N i) = .branch w L (N (i + 1))) (hpi : 0 < (N i).F.p)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ i + 1 → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ i + 1 →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ i + 1 → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ)))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3) (hc0 : 0 ≤ c) (hc : c ≤ 1 / 10000)
    (hqp : (N (i + 1)).F.q < (N (i + 1)).F.p)
    (hmEnd : ((N (i + 1)).F.m : ℝ) ≤ c * t) (hDEnd : ((N (i + 1)).F.D : ℝ) ≤ 9 * c * t) :
    C < (postStrip n (N (i + 1))).w ∧ C < (postStrip n (N (i + 1))).h := by
  have hcurv := dl_right_spine_curvature_of_endpoint n N S t c ht ht3 hc0 hc hmEnd hDEnd
  have hq : 0 < (N (i + 1)).F.q := S.hq (i + 1) le_rfl
  have hp : 0 < (N (i + 1)).F.p := lt_trans hq hqp
  have hqi : 0 < (N i).F.q := S.hq i (by omega)
  have hD0 : 0 < (N (i + 1)).F.D := lt_of_lt_of_le hp (N (i + 1)).F.p_lt_D.le
  have hmeq : (N (i + 1)).F.m = (N (i + 1)).F.q := by
    unfold Farey.m
    exact Nat.min_eq_right hqp.le
  have hmq : ((N (i + 1)).F.q : ℝ) ≤ c * t := by
    rw [hmeq] at hmEnd
    exact hmEnd
  have hΛ : 40 < LamOf n (((N (i + 1)).F.q : ℕ) : ℝ) (((N (i + 1)).F.p : ℕ) : ℝ)
      (((N (i + 1)).F.D : ℕ) : ℝ) :=
    lam_gt_forty_small n _ _ _ t c (by exact_mod_cast hq) (by exact_mod_cast hp)
      (by exact_mod_cast hD0) ht ht3 hc hmq hDEnd
  obtain ⟨hε, -⟩ := right_node_inputs n hn N S e0 g0 hup hK hA (i + 1) le_rfl
  have hB : eps2 n (postStrip n (N (i + 1))) ≤ 15 / 2 := by linarith
  have hh := right_height_succ n C hn (N i) L (N (i + 1)) w hs (S.inv i (by omega)) hpi hqi
    (15 / 2) (by linarith) hB
  have hw := right_width_final n C hn N S g0 i le_rfl L w hs hpi (hcurv i (by omega)).2.2 hqp.le
    (by linarith)
  have hw' : (31 : ℝ) < ((postStrip n (N (i + 1))).w : ℝ) := by linarith
  have hh' : (31 : ℝ) < ((postStrip n (N (i + 1))).h : ℝ) := by linarith
  have hw'' : 31 < (postStrip n (N (i + 1))).w := by exact_mod_cast hw'
  have hh'' : 31 < (postStrip n (N (i + 1))).h := by exact_mod_cast hh'
  exact ⟨by omega, by omega⟩

end Sladkey
end DirichletDivisor
