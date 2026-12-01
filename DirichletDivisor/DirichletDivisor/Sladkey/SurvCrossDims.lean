import DirichletDivisor.Sladkey.SurvPath
import DirichletDivisor.Sladkey.SurvCrossSize

set_option linter.style.whitespace false

/-!
# Sladkey: post-strip dimensions of a spine endpoint, from a bound on `Λ`

`left_node_dims` / `right_node_dims` derive `Λ > 40` from `D ≤ 9ct` (`lam_gt_forty_small`), which is
false at the crossing endpoint (`D ≈ t/2`).  These versions take `40 ≤ Λ` as a hypothesis (supplied
by `lam_ge_forty_cross`) and also return the quantitative bound

  `Λ − 21/2 < w`  and  `Λ − 21/2 < h`   (for `postStrip n (N m)`),

which is the size input for `hwork` (`work = 1 + min w h`, `stepCore_fallback`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem left_node_dims_of_lam (n C : ℕ) (hn : 0 < n) (hC : C ≤ 29) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (P R : Node) (w : ℕ) (hs : step n C P = .branch w (N m) R)
    (hpP : 0 < P.F.p)
    (e0 : eps1 n (N 0) ≤ 13 / 2) (g0 : -3 < gOf n (N 0))
    (hup : ∀ j, j ≤ m → FireCol n (N j) → UpperOK n (strip1 n (N j)))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) / ((N j).F.p : ℝ)))
    (hpq : (N m).F.p < (N m).F.q)
    (hΛ : 40 ≤ LamOf n (((N m).F.p : ℕ) : ℝ) (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ))
    (he2 : eps2 n (postStrip n (N m)) ≤ 15 / 2) :
    (C < (postStrip n (N m)).w ∧ C < (postStrip n (N m)).h) ∧
      LamOf n (((N m).F.p : ℕ) : ℝ) (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) - 21 / 2 <
        ((postStrip n (N m)).w : ℝ) ∧
      LamOf n (((N m).F.p : ℕ) : ℝ) (((N m).F.q : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) - 21 / 2 <
        ((postStrip n (N m)).h : ℝ) := by
  obtain ⟨hε, -⟩ := left_node_inputs n hn N S e0 g0 hup hK hA m le_rfl
  have hB : eps1 n (postStrip n (N m)) ≤ 15 / 2 := by linarith
  have hw := left_width_succ n C hn P (N m) R w hs hpP (15 / 2) (by linarith) hB
  have hh := left_height n hn N S g0 (15 / 2) m le_rfl hpq.le (by linarith) he2
  have hw' : (29 : ℝ) < ((postStrip n (N m)).w : ℝ) := by linarith
  have hh' : (29 : ℝ) < ((postStrip n (N m)).h : ℝ) := by linarith
  have hw'' : 29 < (postStrip n (N m)).w := by exact_mod_cast hw'
  have hh'' : 29 < (postStrip n (N m)).h := by exact_mod_cast hh'
  exact ⟨⟨by omega, by omega⟩, by linarith, by linarith⟩

theorem right_node_dims_of_lam (n C : ℕ) (hn : 0 < n) (hC : C ≤ 29) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (P L : Node) (w : ℕ) (hs : step n C P = .branch w L (N m))
    (hI : OffInv n P) (hpP : 0 < P.F.p) (hqP : 0 < P.F.q)
    (e0 : eps2 n (N 0) ≤ 13 / 2) (g0 : -3 < gwOf n (N 0))
    (hup : ∀ j, j ≤ m → FireRow n (N j) → UpperOKRow n (N j))
    (hK : ∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤ 39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)))
    (hA : ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 * (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) / ((N j).F.q : ℝ)))
    (hqp : (N m).F.q < (N m).F.p)
    (hΛ : 40 ≤ LamOf n (((N m).F.q : ℕ) : ℝ) (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ))
    (he1 : eps1 n (postStrip n (N m)) ≤ 15 / 2) :
    (C < (postStrip n (N m)).w ∧ C < (postStrip n (N m)).h) ∧
      LamOf n (((N m).F.q : ℕ) : ℝ) (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) - 21 / 2 <
        ((postStrip n (N m)).w : ℝ) ∧
      LamOf n (((N m).F.q : ℕ) : ℝ) (((N m).F.p : ℕ) : ℝ) (((N m).F.D : ℕ) : ℝ) - 21 / 2 <
        ((postStrip n (N m)).h : ℝ) := by
  obtain ⟨hε, -⟩ := right_node_inputs n hn N S e0 g0 hup hK hA m le_rfl
  have hB : eps2 n (postStrip n (N m)) ≤ 15 / 2 := by linarith
  have hh := right_height_succ n C hn P L (N m) w hs hI hpP hqP (15 / 2) (by linarith) hB
  have hw := right_width n hn N S g0 (15 / 2) m le_rfl hqp.le (by linarith) he1
  have hw' : (29 : ℝ) < ((postStrip n (N m)).w : ℝ) := by linarith
  have hh' : (29 : ℝ) < ((postStrip n (N m)).h : ℝ) := by linarith
  have hw'' : 29 < (postStrip n (N m)).w := by exact_mod_cast hw'
  have hh'' : 29 < (postStrip n (N m)).h := by exact_mod_cast hh'
  exact ⟨⟨by omega, by omega⟩, by linarith, by linarith⟩

end Sladkey
end DirichletDivisor
