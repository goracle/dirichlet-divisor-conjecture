import DirichletDivisor.Sladkey.DL
import DirichletDivisor.Sladkey.SpineBridge
import DirichletDivisor.Sladkey.SpineEps
import DirichletDivisor.Sladkey.SurvSpineHKA

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Along repeated children in one direction, both `m` and `D` are nondecreasing. -/
theorem dl_chain_mono
    (G : ℕ → Farey) (m : ℕ) (side : Bool)
    (hstep : ∀ j, j < m → G (j + 1) = (G j).child side) :
    ∀ j k, j ≤ k → k ≤ m →
      (G j).m ≤ (G k).m ∧ (G j).D ≤ (G k).D := by
  intro j k
  induction k with
  | zero =>
      intro hj hk
      have hj0 : j = 0 := by omega
      subst j
      exact ⟨le_rfl, le_rfl⟩
  | succ k ih =>
      intro hj hk
      by_cases hjk : j ≤ k
      · have hprev := ih hjk (by omega)
        have hnext :
            (G k).m ≤ (G (k + 1)).m ∧
            (G k).D ≤ (G (k + 1)).D := by
          rw [hstep k (by omega)]
          exact dl_farey_child_mono (G k) side
        exact ⟨hprev.1.trans hnext.1, hprev.2.trans hnext.2⟩
      · have hjEq : j = k + 1 := by omega
        subst j
        exact ⟨le_rfl, le_rfl⟩

/--
Small `(m,D)` at the endpoint of a one-direction Farey chain
propagates to every preceding node, including the curvature bound.
-/
theorem dl_chain_small_curvature
    (n : ℕ) (t c : ℝ) (G : ℕ → Farey) (m : ℕ) (side : Bool)
    (hstep : ∀ j, j < m → G (j + 1) = (G j).child side)
    (hDpos : ∀ j, j ≤ m → 0 < (G j).D)
    (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hmEnd : ((G m).m : ℝ) ≤ c * t)
    (hDEnd : ((G m).D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((G j).m : ℝ) ≤ c * t ∧
      ((G j).D : ℝ) ≤ 9 * c * t ∧
      ((G j).D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((G j).D : ℝ)) := by
  intro j hj
  have hmono := dl_chain_mono G m side hstep j m hj le_rfl
  have hmcast : ((G j).m : ℝ) ≤ ((G m).m : ℝ) := by
    exact_mod_cast hmono.1
  have hDcast : ((G j).D : ℝ) ≤ ((G m).D : ℝ) := by
    exact_mod_cast hmono.2
  have hmj : ((G j).m : ℝ) ≤ c * t := hmcast.trans hmEnd
  have hDj : ((G j).D : ℝ) ≤ 9 * c * t := hDcast.trans hDEnd
  have hcurv := small_D_curvature n t c (G j).D
    ht hn hc0 hc_small (hDpos j hj) hDj
  exact ⟨hmj, hDj, hcurv⟩

/-- Farey data of consecutive nodes on a left spine follow left children. -/
theorem dl_left_spine_F_step
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) :
    ∀ j, j < m →
      (N (j + 1)).F = (N j).F.leftChild := by
  intro j hj
  obtain ⟨u, v, hv, hN⟩ := S.step j hj
  rw [hN]
  simp [Node.child1, postStrip_F]

/-- Farey data of consecutive nodes on a right spine follow right children. -/
theorem dl_right_spine_F_step
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) :
    ∀ j, j < m →
      (N (j + 1)).F = (N j).F.rightChild := by
  intro j hj
  obtain ⟨u, v, hu, hN⟩ := S.step j hj
  rw [hN]
  simp [Node.child2, postStrip_F]

/-- Small `(m,D)` at the end of a left spine gives curvature at every spine node. -/
theorem dl_left_spine_curvature_of_endpoint
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((N j).F.m : ℝ) ≤ c * t ∧
      ((N j).F.D : ℝ) ≤ 9 * c * t ∧
      ((N j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)) := by
  have hstep :
      ∀ j, j < m →
        (N (j + 1)).F = (N j).F.child false := by
    intro j hj
    rw [dl_left_spine_F_step n N S j hj]
    rfl
  have hDpos : ∀ j, j ≤ m → 0 < (N j).F.D := by
    intro j hj
    exact lt_of_lt_of_le (S.hp j hj) ((N j).F.p_lt_D.le)
  exact dl_chain_small_curvature n t c
    (fun j => (N j).F) m false hstep hDpos
    ht hn hc0 hc_small hmEnd hDEnd

/-- Small `(m,D)` at the end of a right spine gives curvature at every spine node. -/
theorem dl_right_spine_curvature_of_endpoint
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((N j).F.m : ℝ) ≤ c * t ∧
      ((N j).F.D : ℝ) ≤ 9 * c * t ∧
      ((N j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)) := by
  have hstep :
      ∀ j, j < m →
        (N (j + 1)).F = (N j).F.child true := by
    intro j hj
    rw [dl_right_spine_F_step n N S j hj]
    rfl
  have hDpos : ∀ j, j ≤ m → 0 < (N j).F.D := by
    intro j hj
    exact lt_of_lt_of_le (S.hq j hj) ((N j).F.q_lt_D.le)
  exact dl_chain_small_curvature n t c
    (fun j => (N j).F) m true hstep hDpos
    ht hn hc0 hc_small hmEnd hDEnd

/--
Left-spine H1R entry estimates, with curvature supplied by the endpoint
small-`D` bound. The endpoint orientation identifies `m` with `p`.
-/
theorem dl_left_spine_hKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hpconst : ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        rw [hF, Farey.leftChild_p]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.p : ℝ) = ((N m).F.p : ℝ) := by
        exact_mod_cast (hpconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_left_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  exact left_hKA_entry n hn_pos N S t ht ht3 hpt0 hmo0
    (fun j hj => (hcurv j hj).2.2)

/--
Right-spine H1R entry estimates, with curvature supplied by the endpoint
small-`D` bound. The endpoint orientation identifies `m` with `q`.
-/
theorem dl_right_spine_hKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hqconst : ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        rw [hF, Farey.rightChild_q]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.q : ℝ) = ((N m).F.q : ℝ) := by
        exact_mod_cast (hqconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_right_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  exact right_hKA_entry n hn_pos N S t ht ht3 hqt0 hmo0
    (fun j hj => (hcurv j hj).2.2)
    



/-- A sufficiently small endpoint determinant gives a strict cubic
curvature margin, not merely the weak 2/5 curvature inequality. -/
theorem dl_small_D_cube_strict
    (n : ℕ) (t c : ℝ) (D : ℕ)
    (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hD : (D : ℝ) ≤ 9 * c * t) :
    (D : ℝ) ^ 3 < (4 / 25 : ℝ) * (n : ℝ) := by
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hc9 : 0 ≤ 9 * c := by positivity
  have hc9le : 9 * c ≤ (9 / 10000 : ℝ) := by
    nlinarith [hc_small]
  have hDpow := pow_le_pow_left₀ hD0 hD 3
  have hcoef : (9 * c) ^ 3 < (4 / 25 : ℝ) := by
    calc
      (9 * c) ^ 3 ≤ (9 / 10000 : ℝ) ^ 3 :=
        pow_le_pow_left₀ hc9 hc9le 3
      _ < 4 / 25 := by norm_num
  calc
    (D : ℝ) ^ 3 ≤ (9 * c * t) ^ 3 := hDpow
    _ = (9 * c) ^ 3 * t ^ 3 := by ring
    _ < (4 / 25 : ℝ) * t ^ 3 :=
      mul_lt_mul_of_pos_right hcoef (pow_pos ht 3)
    _ = (4 / 25 : ℝ) * (n : ℝ) := by rw [← hn]

/--
Left-spine weighted HKA with the sharp 4/5 depth constant, obtained from
small endpoint (m,D) data. The endpoint gives strict curvature at every
parent, so the cross-survival estimate applies all the way to the endpoint.
-/
theorem dl_left_spine_hKA_of_endpoint_four_fifths
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hpconst : ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        rw [hF, Farey.leftChild_p]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.p : ℝ) = ((N m).F.p : ℝ) := by
        exact_mod_cast (hpconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_left_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  have hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n := by
    intro j hj
    have hDj := (hcurv j (by omega)).2.1
    have hcube := dl_small_D_cube_strict n t c (N j).F.D
      ht ht3 hc0 hc_small hDj
    have hcubeR : (25 : ℝ) * ((N j).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
      nlinarith [hcube]
    exact_mod_cast hcubeR
  have hD0 := (hcurv 0 (Nat.zero_le _)).2.1
  have hDcube0 := dl_small_D_cube_strict n t c (N 0).F.D
    ht ht3 hc0 hc_small hD0
  have hqD : (N 0).F.q ≤ (N 0).F.D :=
    (N 0).F.q_lt_D.le
  have hqD' : ((N 0).F.q : ℝ) ≤ ((N 0).F.D : ℝ) := by
    exact_mod_cast hqD
  have hqcube : ((N 0).F.q : ℝ) ^ 3 ≤
      ((N 0).F.D : ℝ) ^ 3 := by
    exact pow_le_pow_left₀ (Nat.cast_nonneg _) hqD' 3
  have hq0 : ((N 0).F.q : ℝ) ^ 3 ≤ (4 / 25 : ℝ) * (n : ℝ) :=
    hqcube.trans hDcube0.le
  exact left_hKA_entry_cross_survival n hn_pos N S t ht ht3
    hpt0 hmo0 (by
      have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
      nlinarith [hq0, hnR]) hDpar

/-- Right-spine mirror of the sharp 4/5 endpoint HKA estimate. -/
theorem dl_right_spine_hKA_of_endpoint_four_fifths
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hqconst : ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        rw [hF, Farey.rightChild_q]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.q : ℝ) = ((N m).F.q : ℝ) := by
        exact_mod_cast (hqconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_right_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  have hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n := by
    intro j hj
    have hDj := (hcurv j (by omega)).2.1
    have hcube := dl_small_D_cube_strict n t c (N j).F.D
      ht ht3 hc0 hc_small hDj
    have hcubeR : (25 : ℝ) * ((N j).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
      nlinarith [hcube]
    exact_mod_cast hcubeR
  have hD0 := (hcurv 0 (Nat.zero_le _)).2.1
  have hDcube0 := dl_small_D_cube_strict n t c (N 0).F.D
    ht ht3 hc0 hc_small hD0
  have hpD : (N 0).F.p ≤ (N 0).F.D :=
    (N 0).F.p_lt_D.le
  have hpD' : ((N 0).F.p : ℝ) ≤ ((N 0).F.D : ℝ) := by
    exact_mod_cast hpD
  have hpcube : ((N 0).F.p : ℝ) ^ 3 ≤
      ((N 0).F.D : ℝ) ^ 3 := by
    exact pow_le_pow_left₀ (Nat.cast_nonneg _) hpD' 3
  have hp0 : ((N 0).F.p : ℝ) ^ 3 ≤ (4 / 25 : ℝ) * (n : ℝ) :=
    hpcube.trans hDcube0.le
  exact right_hKA_entry_cross_survival n hn_pos N S t ht ht3
    hqt0 hmo0 (by
      have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
      nlinarith [hp0, hnR]) hDpar

/--
A left-spine entry two generations below an ancestor has
entry product at least 50. The path is right, then left.
-/
theorem dl_left_two_child_product (F : Farey)
    (hD : 6 ≤ F.D) (hq : 1 ≤ F.q) :
    50 ≤
      (F.rightChild.leftChild.p *
        F.rightChild.leftChild.q) := by
  have hDstep :
      F.rightChild.D = F.D + F.K + 3 * F.q := by
    rw [F.rightChild_D, F.D_eq]
    omega
  have hK := F.K_pos
  have hDnext : 10 ≤ F.rightChild.D := by
    rw [hDstep]
    omega
  have hpEq :
      F.rightChild.leftChild.p = F.D :=
    (Farey.leftChild_p F.rightChild).trans
      (Farey.rightChild_p F)
  have hqEq :
      F.rightChild.leftChild.q = F.rightChild.D :=
    Farey.leftChild_q F.rightChild
  rw [hpEq, hqEq]
  calc
    50 ≤ 6 * 10 := by norm_num
    _ ≤ F.D * 10 :=
      Nat.mul_le_mul_right 10 hD
    _ ≤ F.D * F.rightChild.D :=
      Nat.mul_le_mul_left F.D hDnext

/--
A right-spine entry two generations below an ancestor has
entry product at least 50. The path is left, then right.
-/
theorem dl_right_two_child_product (F : Farey)
    (hD : 6 ≤ F.D) (hp : 1 ≤ F.p) :
    50 ≤
      (F.leftChild.rightChild.p *
        F.leftChild.rightChild.q) := by
  have hDstep :
      F.leftChild.D = F.D + F.K + 3 * F.p := by
    rw [F.leftChild_D, F.D_eq]
    omega
  have hK := F.K_pos
  have hDnext : 10 ≤ F.leftChild.D := by
    rw [hDstep]
    omega
  have hpEq :
      F.leftChild.rightChild.p = F.leftChild.D :=
    Farey.rightChild_p F.leftChild
  have hqEq :
      F.leftChild.rightChild.q = F.D := by
    rw [Farey.rightChild_q, Farey.leftChild_q]
  rw [hpEq, hqEq]
  calc
    50 ≤ 6 * 10 := by norm_num
    _ ≤ F.D * 10 :=
      Nat.mul_le_mul_right 10 hD
    _ ≤ F.D * F.leftChild.D :=
      Nat.mul_le_mul_left F.D hDnext
    _ = F.leftChild.D * F.D :=
      Nat.mul_comm _ _      

/--
Sharp left-spine HKA two generations below an ancestor. The parent need only
satisfy the standard D≥6 and positive-coordinate hypotheses.
-/
theorem dl_left_spine_hKA_of_two_generation_entry_four_fifths
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L P0 R0 : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (hD : 6 ≤ P.F.D) (hq : 1 ≤ P.F.q)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hP0F : P0.F = P.F.rightChild :=
    (step_branch_F n C P L P0 w1 hP).2
  have hN0F : (N 0).F = P0.F.leftChild :=
    (step_branch_F n C P0 (N 0) R0 w2 hP0).1
  have hmoNat := dl_left_two_child_product P.F hD hq
  have hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat
  exact dl_left_spine_hKA_of_endpoint_four_fifths n hn_pos N S
    t c ht ht3 hc0 hc_small hpqEnd hmEnd hDEnd hmo0

/--
Sharp right-spine HKA two generations below an ancestor. The parent need only
satisfy the standard D≥6 and positive-coordinate hypotheses.
-/
theorem dl_right_spine_hKA_of_two_generation_entry_four_fifths
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L0 P0 R : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (hD : 6 ≤ P.F.D) (hp : 1 ≤ P.F.p)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hP0F : P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F : (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat := dl_right_two_child_product P.F hD hp
  have hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    have hmoNat' := hmoNat
    rw [mul_comm] at hmoNat'
    exact_mod_cast hmoNat'
  exact dl_right_spine_hKA_of_endpoint_four_fifths n hn_pos N S
    t c ht ht3 hc0 hc_small hqpEnd hmEnd hDEnd hmo0



/--
Left-spine HKA from endpoint bounds and a non-root entry:
the two-generation entry product supplies `hmo0`.
-/
theorem dl_left_spine_hKA_of_two_generation_entry
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (hD : 6 ≤ P.F.D) (hq : 1 ≤ P.F.q)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hP0F :
      P0.F = P.F.rightChild :=
    (step_branch_F n C P L P0 w1 hP).2
  have hN0F :
      (N 0).F = P0.F.leftChild :=
    (step_branch_F n C P0 (N 0) R0 w2 hP0).1
  have hmoNat :=
    dl_left_two_child_product P.F hD hq
  have hmo0 :
      50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat
  exact dl_left_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hpqEnd hmEnd hDEnd hmo0

/--
Right-spine HKA from endpoint bounds and a non-root entry:
the two-generation entry product supplies `hmo0`.
-/
theorem dl_right_spine_hKA_of_two_generation_entry
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ) (P L P0 R0 : Node)   
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (hD : 6 ≤ P.F.D) (hp : 1 ≤ P.F.p)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hP0F :
      P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F :
      (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat :=
    dl_right_two_child_product P.F hD hp
  have hmo0 :
      50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    have hmoNat' := hmoNat
    rw [mul_comm] at hmoNat'
    exact_mod_cast hmoNat'
  exact dl_right_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hqpEnd hmEnd hDEnd hmo0
    

/--
Every node in a root tree with root index s ≥ 1 has
D ≥ 6 and both Farey products positive.
-/
theorem dl_nodeF_root_bounds
    (s : ℕ) (l : List Bool) (hs : 1 ≤ s) :
    6 ≤ (nodeF (s, l)).D ∧
    0 < (nodeF (s, l)).p ∧
    0 < (nodeF (s, l)).q := by
  have hwalk := dl_farey_walk_mono (rootS s) l
  have hDroot : 6 ≤ (rootS s).D := by
    simp [rootS, Farey.D]
    omega
  have hDwalk :
      (rootS s).D ≤ (nodeF (s, l)).D := by
    simpa [nodeF] using hwalk.2
  rcases nodeF_inv (s, l) with
    ⟨ha1, -, ha2, -, hb1, hb2⟩
  have hb1pos : 0 < (nodeF (s, l)).b1 := by
    omega
  have hb2pos : 0 < (nodeF (s, l)).b2 := by
    omega
  have ha1pos : 0 < (nodeF (s, l)).a1 := by
    have hprod : 0 < s * (nodeF (s, l)).b1 :=
      Nat.mul_pos (by omega) hb1pos
    exact lt_of_lt_of_le hprod ha1
  have ha2pos : 0 < (nodeF (s, l)).a2 := by
    have hprod : 0 < s * (nodeF (s, l)).b2 :=
      Nat.mul_pos (by omega) hb2pos
    exact lt_of_lt_of_le hprod ha2
  have hp : 0 < (nodeF (s, l)).p := by
    simpa [Farey.p] using Nat.mul_pos ha1pos hb1pos
  have hq : 0 < (nodeF (s, l)).q := by
    simpa [Farey.q] using Nat.mul_pos ha2pos hb2pos
  exact ⟨hDroot.trans hDwalk, hp, hq⟩


/--
Transfer the root-tree bounds to an actual recursion node,
using its path from the root.
-/
theorem dl_pathNode_root_bounds
    (n C : ℕ) (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (s : ℕ) (l : List Bool) (P : Node)
    (hs : 1 ≤ s)
    (hpath : pathNode n C (root s) l = some P) :
    6 ≤ P.F.D ∧
    0 < P.F.p ∧
    0 < P.F.q := by
  have hF : P.F = nodeF (s, l) :=
    pathNode_nodeF n C root hroot (s, l) P hpath
  rw [hF]
  exact dl_nodeF_root_bounds s l hs
  

set_option maxHeartbeats 800000 in
/--
Left-spine HKA with the ancestor bounds obtained from the
actual root-to-ancestor path.
-/
theorem dl_left_spine_hKA_from_root_path
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (s : ℕ) (l : List Bool) (hs : 1 ≤ s)
    (P L P0 R0 : Node)
    (hpath : pathNode n C (root s) l = some P)
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hbounds :
      6 ≤ P.F.D ∧ 0 < P.F.p ∧ 0 < P.F.q :=
    dl_pathNode_root_bounds n C root hroot s l P hs hpath
  have hq : 1 ≤ P.F.q :=
    Nat.succ_le_of_lt hbounds.2.2
  exact dl_left_spine_hKA_of_two_generation_entry
    (n := n) (hn_pos := hn_pos) (C := C)
    (P := P) (L := L) (P0 := P0) (R0 := R0)
    (w1 := w1) (w2 := w2) (N := N) (S := S)
    (hP := hP) (hP0 := hP0)
    (hD := hbounds.1) (hq := hq)
    (t := t) (c := c) (ht := ht) (ht3 := ht3)
    (hc0 := hc0) (hc_small := hc_small)
    (hpqEnd := hpqEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
    

set_option maxHeartbeats 800000 in
/--
Right-spine HKA with the ancestor bounds obtained from the
actual root-to-ancestor path.
-/
theorem dl_right_spine_hKA_from_root_path
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (root : ℕ → Node)
    (hroot : ∀ s, (root s).F = rootS s)
    (s : ℕ) (l : List Bool) (hs : 1 ≤ s)
    (P L0 P0 R : Node)
    (hpath : pathNode n C (root s) l = some P)
    (w1 w2 : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hbounds :
      6 ≤ P.F.D ∧ 0 < P.F.p ∧ 0 < P.F.q :=
    dl_pathNode_root_bounds n C root hroot s l P hs hpath
  have hp : 1 ≤ P.F.p :=
    Nat.succ_le_of_lt hbounds.2.1
  have hP0F :
      P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F :
      (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat :=
    dl_right_two_child_product P.F hbounds.1 hp
  have hmoNat' :
      50 ≤ P.F.leftChild.rightChild.q *
        P.F.leftChild.rightChild.p := by
    calc
      50 ≤ P.F.leftChild.rightChild.p *
        P.F.leftChild.rightChild.q := hmoNat
      _ = P.F.leftChild.rightChild.q *
        P.F.leftChild.rightChild.p := Nat.mul_comm _ _
  have hmo0 :
      50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat'
  exact dl_right_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hqpEnd hmEnd hDEnd hmo0


/--
Left-spine HKA when the spine starts at a root with index s ≥ 7.
The root's initial product supplies the required lower bound 50.
-/
theorem dl_left_root_spine_hKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (hs : 7 ≤ s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hsR : (7 : ℝ) ≤ s := by
    exact_mod_cast hs
  have hmo0 :
      50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hroot0]
    simp only [rootS, Farey.p, Farey.q]
    push_cast
    nlinarith
  exact dl_left_spine_hKA_of_endpoint
    n hn_pos N S t c ht ht3 hc0 hc_small
    hpqEnd hmEnd hDEnd hmo0
    


/-- The first Farey product is constant along a left spine. -/
theorem dl_left_spine_p_constant
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) :
    ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
  intro j
  induction j with
  | zero =>
      intro hj
      rfl
  | succ j ih =>
      intro hj
      have hF := dl_left_spine_F_step n N S j (by omega)
      rw [hF, Farey.leftChild_p]
      exact ih (by omega)

/-- The second Farey product along a left spine, in closed form. -/
theorem dl_left_spine_q_formula
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) :
    ∀ j, j ≤ m →
      (N j).F.q =
        (N 0).F.q + j * (N 0).F.K + j ^ 2 * (N 0).F.p := by
  have hpconst := dl_left_spine_p_constant n N S
  have hKformula :
      ∀ j, j ≤ m →
        (N j).F.K = (N 0).F.K + 2 * j * (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        simp
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        rw [hF, Farey.leftChild_K, ih (by omega),
          hpconst j (by omega)]
        ring
  intro j
  induction j with
  | zero =>
      intro hj
      simp
  | succ j ih =>
      intro hj
      have hF := dl_left_spine_F_step n N S j (by omega)
      calc
        (N (j + 1)).F.q = (N j).F.D := by
          rw [hF, Farey.leftChild_q]
        _ = (N j).F.p + (N j).F.q + (N j).F.K := by
            exact Farey.D_eq ((N j).F)
        _ = (N 0).F.q + (j + 1) * (N 0).F.K +
              (j + 1) ^ 2 * (N 0).F.p := by
          rw [hpconst j (by omega), ih (by omega),
            hKformula j (by omega)]
          ring

/-- `K` is nondecreasing along a left spine. -/
theorem dl_left_spine_K_mono
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) :
    ∀ j k, j ≤ k → k ≤ m →
      (N j).F.K ≤ (N k).F.K := by
  intro j k
  induction k with
  | zero =>
      intro hj hk
      have : j = 0 := by omega
      subst j
      exact le_rfl
  | succ k ih =>
      intro hj hk
      by_cases hjk : j ≤ k
      · have hprev := ih hjk (by omega)
        have hF := dl_left_spine_F_step n N S k (by omega)
        have hnext : (N k).F.K ≤ (N (k + 1)).F.K := by
          rw [hF, Farey.leftChild_K]
          omega
        exact hprev.trans hnext
      · have : j = k + 1 := by omega
        subst j
        exact le_rfl

/-- The second Farey product is constant along a right spine. -/
theorem dl_right_spine_q_constant
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) :
    ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
  intro j
  induction j with
  | zero =>
      intro hj
      rfl
  | succ j ih =>
      intro hj
      have hF := dl_right_spine_F_step n N S j (by omega)
      rw [hF, Farey.rightChild_q]
      exact ih (by omega)

/-- The first Farey product along a right spine, in closed form. -/
theorem dl_right_spine_p_formula
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) :
    ∀ j, j ≤ m →
      (N j).F.p =
        (N 0).F.p + j * (N 0).F.K + j ^ 2 * (N 0).F.q := by
  have hqconst := dl_right_spine_q_constant n N S
  have hKformula :
      ∀ j, j ≤ m →
        (N j).F.K = (N 0).F.K + 2 * j * (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        simp
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        rw [hF, Farey.rightChild_K, ih (by omega),
          hqconst j (by omega)]
        ring
  intro j
  induction j with
  | zero =>
      intro hj
      simp
  | succ j ih =>
      intro hj
      have hF := dl_right_spine_F_step n N S j (by omega)
      calc
        (N (j + 1)).F.p = (N j).F.D := by
          rw [hF, Farey.rightChild_p]
        _ = (N j).F.p + (N j).F.q + (N j).F.K := by
          exact Farey.D_eq ((N j).F)
        _ = (N 0).F.p + (j + 1) * (N 0).F.K +
              (j + 1) ^ 2 * (N 0).F.q := by
          rw [hqconst j (by omega), ih (by omega),
            hKformula j (by omega)]
          ring

/-- `K` is nondecreasing along a right spine. -/
theorem dl_right_spine_K_mono
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) :
    ∀ j k, j ≤ k → k ≤ m →
      (N j).F.K ≤ (N k).F.K := by
  intro j k
  induction k with
  | zero =>
      intro hj hk
      have : j = 0 := by omega
      subst j
      exact le_rfl
  | succ k ih =>
      intro hj hk
      by_cases hjk : j ≤ k
      · have hprev := ih hjk (by omega)
        have hF := dl_right_spine_F_step n N S k (by omega)
        have hnext : (N k).F.K ≤ (N (k + 1)).F.K := by
          rw [hF, Farey.rightChild_K]
          omega
        exact hprev.trans hnext
      · have : j = k + 1 := by omega
        subst j
        exact le_rfl

set_option maxHeartbeats 800000 in
/--
Left-spine HKA when the product threshold is reached at an arbitrary
interior entry `N k`, rather than necessarily at `N 0`.

The `K` estimate propagates backwards by monotonicity. The `A` estimate
is then proved using the original absolute spine index.
-/
theorem dl_left_spine_hKA_from_late_entry
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (k : ℕ) (hk : k ≤ m)
    (hmoK :
      50 ≤ ((N k).F.p : ℝ) * ((N k).F.q : ℝ))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
  have hlast : k + (m - k) = m := by omega
  have S' : IsLeftSpine n Ns (m - k) := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      obtain ⟨u, v, hv, hN⟩ := S.step (k + j) (by omega)
      refine ⟨u, v, hv, ?_⟩
      simpa [Ns, Nat.add_assoc] using hN
    · intro j hj
      exact S.inv (k + j) (by omega)
    · intro j hj
      exact S.hpos (k + j) (by omega)
    · intro j hj
      exact S.hp (k + j) (by omega)
  have hmoK' :
      50 ≤ ((Ns 0).F.p : ℝ) * ((Ns 0).F.q : ℝ) := by
    simpa [Ns] using hmoK
  have hpqEnd' : (Ns (m - k)).F.p ≤ (Ns (m - k)).F.q := by
    simpa [Ns, hlast] using hpqEnd
  have hmEnd' : ((Ns (m - k)).F.m : ℝ) ≤ c * t := by
    simpa [Ns, hlast] using hmEnd
  have hDEnd' : ((Ns (m - k)).F.D : ℝ) ≤ 9 * c * t := by
    simpa [Ns, hlast] using hDEnd
  have hKA :=
    dl_left_spine_hKA_of_endpoint n hn_pos Ns S' t c ht ht3
      hc0 hc_small hpqEnd' hmEnd' hDEnd' hmoK'
  have hK :
      ∀ j : ℕ, j ≤ m →
        ((N j).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj
    by_cases hkj : k ≤ j
    · have hrel : k + (j - k) = j := by omega
      have hsub : j - k ≤ m - k := by omega
      have h := hKA.1 (j - k) hsub
      simpa [Ns, hrel] using h
    · have hjk : j ≤ k := by omega
      have hmono := dl_left_spine_K_mono n N S j k hjk hk
      have hpEq : (N j).F.p = (N k).F.p := by
        calc
          (N j).F.p = (N 0).F.p :=
            dl_left_spine_p_constant n N S j hj
          _ = (N k).F.p :=
            (dl_left_spine_p_constant n N S k hk).symm
      have hAtK0 := hKA.1 0 (by omega)
      have hAtK : ((N k).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N k).F.p : ℝ) * n)) := by
        simpa [Ns] using hAtK0
      rw [← hpEq] at hAtK
      have hmonoR : ((N j).F.K : ℝ) ≤ ((N k).F.K : ℝ) := by
        exact_mod_cast hmono
      exact hmonoR.trans hAtK
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.p : ℝ) = ((N m).F.p : ℝ) := by
        exact_mod_cast
          (dl_left_spine_p_constant n N S m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hpt : ∀ j : ℕ, j ≤ m → ((N j).F.p : ℝ) ≤ t / 10000 := by
    intro j hj
    rw [dl_left_spine_p_constant n N S j hj]
    exact hpt0
  have hA :
      ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
        92 / 100 *
          (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
            ((N j).F.p : ℝ)) := by
    intro j hj
    have hpR : (0 : ℝ) < (N j).F.p := by
      exact_mod_cast S.hp j hj
    have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
      exact_mod_cast left_two_p_j_le n N S j hj
    have h :=
      hA_core ((N j).F.p : ℝ) ((N j).F.K : ℝ)
        (j : ℝ) t (n : ℝ) hpR ht ht3
        (hpt j hj) hjj (hK j hj)
    rwa [mul_div_assoc] at h
  exact ⟨hK, hA⟩

set_option maxHeartbeats 800000 in
/--
Right-spine HKA when the product threshold is reached at an arbitrary
interior entry `N k`, rather than necessarily at `N 0`.
-/
theorem dl_right_spine_hKA_from_late_entry
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (k : ℕ) (hk : k ≤ m)
    (hmoK :
      50 ≤ ((N k).F.q : ℝ) * ((N k).F.p : ℝ))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
  have hlast : k + (m - k) = m := by omega
  have S' : IsRightSpine n Ns (m - k) := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      obtain ⟨u, v, hu, hN⟩ := S.step (k + j) (by omega)
      refine ⟨u, v, hu, ?_⟩
      simpa [Ns, Nat.add_assoc] using hN
    · intro j hj
      exact S.inv (k + j) (by omega)
    · intro j hj
      exact S.hpos (k + j) (by omega)
    · intro j hj
      exact S.hq (k + j) (by omega)
  have hmoK' :
      50 ≤ ((Ns 0).F.q : ℝ) * ((Ns 0).F.p : ℝ) := by
    simpa [Ns] using hmoK
  have hqpEnd' : (Ns (m - k)).F.q ≤ (Ns (m - k)).F.p := by
    simpa [Ns, hlast] using hqpEnd
  have hmEnd' : ((Ns (m - k)).F.m : ℝ) ≤ c * t := by
    simpa [Ns, hlast] using hmEnd
  have hDEnd' : ((Ns (m - k)).F.D : ℝ) ≤ 9 * c * t := by
    simpa [Ns, hlast] using hDEnd
  have hKA :=
    dl_right_spine_hKA_of_endpoint n hn_pos Ns S' t c ht ht3
      hc0 hc_small hqpEnd' hmEnd' hDEnd' hmoK'
  have hK :
      ∀ j : ℕ, j ≤ m →
        ((N j).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj
    by_cases hkj : k ≤ j
    · have hrel : k + (j - k) = j := by omega
      have hsub : j - k ≤ m - k := by omega
      have h := hKA.1 (j - k) hsub
      simpa [Ns, hrel] using h
    · have hjk : j ≤ k := by omega
      have hmono := dl_right_spine_K_mono n N S j k hjk hk
      have hqEq : (N j).F.q = (N k).F.q := by
        calc
          (N j).F.q = (N 0).F.q :=
            dl_right_spine_q_constant n N S j hj
          _ = (N k).F.q :=
            (dl_right_spine_q_constant n N S k hk).symm
      have hAtK0 := hKA.1 0 (by omega)
      have hAtK : ((N k).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N k).F.q : ℝ) * n)) := by
        simpa [Ns] using hAtK0
      rw [← hqEq] at hAtK
      have hmonoR : ((N j).F.K : ℝ) ≤ ((N k).F.K : ℝ) := by
        exact_mod_cast hmono
      exact hmonoR.trans hAtK
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.q : ℝ) = ((N m).F.q : ℝ) := by
        exact_mod_cast
          (dl_right_spine_q_constant n N S m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by
        exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hqt : ∀ j : ℕ, j ≤ m → ((N j).F.q : ℝ) ≤ t / 10000 := by
    intro j hj
    rw [dl_right_spine_q_constant n N S j hj]
    exact hqt0
  have hA :
      ∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
        92 / 100 *
          (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
            ((N j).F.q : ℝ)) := by
    intro j hj
    have hqR : (0 : ℝ) < (N j).F.q := by
      exact_mod_cast S.hq j hj
    have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
      exact_mod_cast right_two_q_j_le n N S j hj
    have h :=
      hA_core ((N j).F.q : ℝ) ((N j).F.K : ℝ)
        (j : ℝ) t (n : ℝ) hqR ht ht3
        (hqt j hj) hjj (hK j hj)
    rwa [mul_div_assoc] at h
  exact ⟨hK, hA⟩
  


/-- A crude fourth-root lower bound used for the finite root prefixes. -/
theorem dl_fourth_root_ge_1500 (x n : ℝ)
    (hx : 1 ≤ x) (hn : (1500 : ℝ) ^ 4 ≤ n) :
    1500 ≤ Real.sqrt (Real.sqrt (x * n)) := by
  have hnpos : 0 < n := by nlinarith
  have hxnpos : 0 < x * n :=
    mul_pos (by linarith) hnpos
  have hxnlo : (1500 : ℝ) ^ 4 ≤ x * n := by
    calc
      (1500 : ℝ) ^ 4 ≤ n := hn
      _ = 1 * n := by ring
      _ ≤ x * n :=
        mul_le_mul_of_nonneg_right hx (le_of_lt hnpos)
  let y := Real.sqrt (Real.sqrt (x * n))
  have hy2 : y ^ 2 = Real.sqrt (x * n) := by
    dsimp [y]
    exact Real.sq_sqrt (Real.sqrt_nonneg _)
  have hy4 : y ^ 4 = x * n := by
    calc
      y ^ 4 = (y ^ 2) ^ 2 := by ring
      _ = (Real.sqrt (x * n)) ^ 2 := by rw [hy2]
      _ = x * n := Real.sq_sqrt (le_of_lt hxnpos)
  by_contra h
  have hylt : y < 1500 := lt_of_not_ge h
  have hpow := pow_lt_pow_left₀ hylt
    (Real.sqrt_nonneg _) (by norm_num : (4 : ℕ) ≠ 0)
  rw [hy4] at hpow
  linarith


set_option maxHeartbeats 800000 in
/--
The first three nodes of a small-root left spine satisfy HKA directly.
For `s ≤ 6`, the spine coordinate `p` is at most `7` and `K` is at most `41`
through index `2`.
-/
theorem dl_left_root_prefix_hKA
    (n s : ℕ) (hs : 1 ≤ s) (hs6 : s ≤ 6)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t : ℝ) (ht3 : (n : ℝ) = t ^ 3)
    (ht20000 : 20000 ≤ t) :
    (∀ j : ℕ, j ≤ m → j ≤ 2 →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → j ≤ 2 →
      3 + (j : ℝ) <
        92 / 100 *
          (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
            ((N j).F.p : ℝ))) := by
  have hp0 : (N 0).F.p = s + 1 := by
    rw [hroot0]
    simp [rootS, Farey.p]
  have hK0 : (N 0).F.K = 2 * s + 1 := by
    rw [hroot0]
    simp [rootS, Farey.K]
    omega
  have hKformula : ∀ j, j ≤ m →
      (N j).F.K = (N 0).F.K + 2 * j * (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        simp
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        calc
          (N (j + 1)).F.K =
              (N j).F.K + 2 * (N j).F.p := by
            rw [hF, Farey.leftChild_K]
          _ = (N 0).F.K + 2 * (j + 1) * (N 0).F.p := by
            rw [ih (by omega),
              dl_left_spine_p_constant n N S j (by omega)]
            ring
  have hn1500 : (1500 : ℝ) ^ 4 ≤ (n : ℝ) := by
    have ht3lo : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht20000 3
    rw [ht3]
    nlinarith [ht3lo]
  have hKbounds : ∀ j, j ≤ m → j ≤ 2 →
      (N j).F.K ≤ 41 := by
    intro j hj hj2
    have hKj :
        (N j).F.K = 2 * s + 1 + 2 * j * (s + 1) := by
      rw [hKformula j hj, hK0, hp0]
    have hsK : 2 * s + 1 ≤ 13 := by omega
    have hsP : s + 1 ≤ 7 := by omega
    have hmul : j * (s + 1) ≤ 2 * 7 :=
      Nat.mul_le_mul hj2 hsP
    have hterm : 2 * j * (s + 1) ≤ 28 := by
      calc
        2 * j * (s + 1) = 2 * (j * (s + 1)) := by ring
        _ ≤ 2 * (2 * 7) := Nat.mul_le_mul_left 2 hmul
        _ = 28 := by norm_num
    rw [hKj]
    exact (Nat.add_le_add hsK hterm).trans (by norm_num)
  have hK :
      ∀ j : ℕ, j ≤ m → j ≤ 2 →
        ((N j).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
    intro j hj hj2
    have hpPos : 0 < (N j).F.p := S.hp j hj
    have hpR : (1 : ℝ) ≤ ((N j).F.p : ℝ) := by
      exact_mod_cast (Nat.succ_le_of_lt hpPos)
    have hy := dl_fourth_root_ge_1500
      ((N j).F.p : ℝ) (n : ℝ) hpR hn1500
    have hKsmall : ((N j).F.K : ℝ) ≤ 41 := by
      exact_mod_cast hKbounds j hj hj2
    have hLarge :
        (234 : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
      calc
        234 = (39 / 250 : ℝ) * 1500 := by norm_num
        _ ≤ 39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    exact (le_trans hKsmall (by norm_num : (41 : ℝ) ≤ 234)).trans hLarge
  have hA :
      ∀ j : ℕ, j ≤ m → j ≤ 2 →
        3 + (j : ℝ) <
          92 / 100 *
            (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
              ((N j).F.p : ℝ)) := by
    intro j hj hj2
    have hpPos : 0 < (N j).F.p := S.hp j hj
    have hpR : 0 < ((N j).F.p : ℝ) := by exact_mod_cast hpPos
    have hpNat : (N j).F.p ≤ 7 := by
      rw [dl_left_spine_p_constant n N S j hj, hp0]
      omega
    have hpUpper : ((N j).F.p : ℝ) ≤ 7 := by
      exact_mod_cast hpNat
    have hjR : (j : ℝ) ≤ 2 := by exact_mod_cast hj2
    have hjUpper : 3 + (j : ℝ) ≤ 5 := by linarith
    have hprod :
        (3 + (j : ℝ)) * ((N j).F.p : ℝ) ≤ 35 := by
      calc
        (3 + (j : ℝ)) * ((N j).F.p : ℝ) ≤
            5 * ((N j).F.p : ℝ) :=
          mul_le_mul_of_nonneg_right hjUpper (by positivity)
        _ ≤ 5 * 7 := by nlinarith
        _ = 35 := by norm_num
    have hy := dl_fourth_root_ge_1500
      ((N j).F.p : ℝ) (n : ℝ)
      (by exact_mod_cast (Nat.succ_le_of_lt hpPos)) hn1500
    have hLarge :
        (1380 : ℝ) ≤
          92 / 100 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
      calc
        1380 = (92 / 100 : ℝ) * 1500 := by norm_num
        _ ≤ 92 / 100 *
            Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    rw [← mul_div_assoc, lt_div_iff₀ hpR]
    nlinarith [hprod, hLarge]
  exact ⟨hK, hA⟩


set_option maxHeartbeats 800000 in
/--
The first six nodes of a small-root right spine satisfy HKA directly.
For `s ≤ 6`, the spine coordinate `q` is at most `6` and `K` is at most `73`
through index `5`.
-/
theorem dl_right_root_prefix_hKA
    (n s : ℕ) (hs : 1 ≤ s) (hs6 : s ≤ 6)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t : ℝ) (ht3 : (n : ℝ) = t ^ 3)
    (ht20000 : 20000 ≤ t) :
    (∀ j : ℕ, j ≤ m → j ≤ 5 →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → j ≤ 5 →
      3 + (j : ℝ) <
        92 / 100 *
          (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
            ((N j).F.q : ℝ))) := by
  have hq0 : (N 0).F.q = s := by
    rw [hroot0]
    simp [rootS, Farey.q]
  have hK0 : (N 0).F.K = 2 * s + 1 := by
    rw [hroot0]
    simp [rootS, Farey.K]
    omega
  have hKformula : ∀ j, j ≤ m →
      (N j).F.K = (N 0).F.K + 2 * j * (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        simp
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        calc
          (N (j + 1)).F.K =
              (N j).F.K + 2 * (N j).F.q := by
            rw [hF, Farey.rightChild_K]
          _ = (N 0).F.K + 2 * (j + 1) * (N 0).F.q := by
            rw [ih (by omega),
              dl_right_spine_q_constant n N S j (by omega)]
            ring
  have hn1500 : (1500 : ℝ) ^ 4 ≤ (n : ℝ) := by
    have ht3lo : (20000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht20000 3
    rw [ht3]
    nlinarith [ht3lo]
  have hKbounds : ∀ j, j ≤ m → j ≤ 5 →
      (N j).F.K ≤ 73 := by
    intro j hj hj5
    have hKj :
        (N j).F.K = 2 * s + 1 + 2 * j * s := by
      rw [hKformula j hj, hK0, hq0]
    have hsK : 2 * s + 1 ≤ 13 := by omega
    have hmul : j * s ≤ 5 * 6 :=
      Nat.mul_le_mul hj5 hs6
    have hterm : 2 * j * s ≤ 60 := by
      calc
        2 * j * s = 2 * (j * s) := by ring
        _ ≤ 2 * (5 * 6) := Nat.mul_le_mul_left 2 hmul
        _ = 60 := by norm_num
    rw [hKj]
    exact (Nat.add_le_add hsK hterm).trans (by norm_num)
  have hK :
      ∀ j : ℕ, j ≤ m → j ≤ 5 →
        ((N j).F.K : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
    intro j hj hj5
    have hqPos : 0 < (N j).F.q := S.hq j hj
    have hqR : (1 : ℝ) ≤ ((N j).F.q : ℝ) := by
      exact_mod_cast (Nat.succ_le_of_lt hqPos)
    have hy := dl_fourth_root_ge_1500
      ((N j).F.q : ℝ) (n : ℝ) hqR hn1500
    have hKsmall : ((N j).F.K : ℝ) ≤ 73 := by
      exact_mod_cast hKbounds j hj hj5
    have hLarge :
        (234 : ℝ) ≤
          39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
      calc
        234 = (39 / 250 : ℝ) * 1500 := by norm_num
        _ ≤ 39 / 250 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    exact (le_trans hKsmall (by norm_num : (73 : ℝ) ≤ 234)).trans hLarge
  have hA :
      ∀ j : ℕ, j ≤ m → j ≤ 5 →
        3 + (j : ℝ) <
          92 / 100 *
            (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
              ((N j).F.q : ℝ)) := by
    intro j hj hj5
    have hqPos : 0 < (N j).F.q := S.hq j hj
    have hqR : 0 < ((N j).F.q : ℝ) := by exact_mod_cast hqPos
    have hqNat : (N j).F.q ≤ 6 := by
      rw [dl_right_spine_q_constant n N S j hj, hq0]
      exact hs6
    have hqUpper : ((N j).F.q : ℝ) ≤ 6 := by
      exact_mod_cast hqNat
    have hjR : (j : ℝ) ≤ 5 := by exact_mod_cast hj5
    have hjUpper : 3 + (j : ℝ) ≤ 8 := by linarith
    have hprod :
        (3 + (j : ℝ)) * ((N j).F.q : ℝ) ≤ 48 := by
      calc
        (3 + (j : ℝ)) * ((N j).F.q : ℝ) ≤
            8 * ((N j).F.q : ℝ) :=
          mul_le_mul_of_nonneg_right hjUpper (by positivity)
        _ ≤ 8 * 6 := by nlinarith
        _ = 48 := by norm_num
    have hy := dl_fourth_root_ge_1500
      ((N j).F.q : ℝ) (n : ℝ)
      (by exact_mod_cast (Nat.succ_le_of_lt hqPos)) hn1500
    have hLarge :
        (1380 : ℝ) ≤
          92 / 100 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
      calc
        1380 = (92 / 100 : ℝ) * 1500 := by norm_num
        _ ≤ 92 / 100 *
            Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) :=
          mul_le_mul_of_nonneg_left hy (by norm_num)
    rw [← mul_div_assoc, lt_div_iff₀ hqR]
    nlinarith [hprod, hLarge]
  exact ⟨hK, hA⟩


set_option maxHeartbeats 800000 in
/--
Left-spine HKA for every root index `s ≥ 1`.
For `s ≥ 7` the root itself has product at least `50`; for smaller roots
we use the index-`3` entry and the direct prefix estimate.
-/
theorem dl_left_root_spine_hKA_of_endpoint_all
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  by_cases hs7 : 7 ≤ s
  · exact dl_left_root_spine_hKA_of_endpoint
      n hn_pos s N S hroot0 hs7 t c ht ht3 hc0 hc_small
      hpqEnd hmEnd hDEnd
  · have hs6 : s ≤ 6 := by omega
    have hsR : (2 : ℝ) ≤ (s : ℝ) + 1 := by
      exact_mod_cast (show 2 ≤ s + 1 by omega)
    have ht20000 : 20000 ≤ t := by
      nlinarith [hst, hsR]
    have hPrefix :=
      dl_left_root_prefix_hKA n s hs hs6 N S hroot0 t ht3 ht20000
    by_cases hm3 : 3 ≤ m
    · have hp3 : (N 3).F.p = s + 1 := by
        rw [dl_left_spine_p_constant n N S 3 hm3, hroot0]
        simp [rootS, Farey.p]
      have hq3 : (N 3).F.q = 16 * s + 12 := by
        rw [dl_left_spine_q_formula n N S 3 hm3, hroot0]
        simp [rootS, Farey.q, Farey.K, Farey.p]
        ring
      have hA : 2 ≤ s + 1 := by omega
      have hB : 28 ≤ 16 * s + 12 := by omega
      have hprod : 2 * 28 ≤ (s + 1) * (16 * s + 12) :=
        Nat.mul_le_mul hA hB
      have hmoNat :
          50 ≤ (s + 1) * (16 * s + 12) := by omega
      have hmoK :
          50 ≤ ((N 3).F.p : ℝ) * ((N 3).F.q : ℝ) := by
        rw [hp3, hq3]
        exact_mod_cast hmoNat
      have hLate :=
        dl_left_spine_hKA_from_late_entry
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 3) (hk := hm3) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hpqEnd := hpqEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj2 : j ≤ 2
        · exact hPrefix.1 j hj hj2
        · exact hLate.1 j hj
      · intro j hj
        by_cases hj2 : j ≤ 2
        · exact hPrefix.2 j hj hj2
        · exact hLate.2 j hj
    · have hm2 : m ≤ 2 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        exact hPrefix.1 j hj (by omega)
      · intro j hj
        exact hPrefix.2 j hj (by omega)


set_option maxHeartbeats 800000 in
/--
Right-spine HKA for every root index `s ≥ 1`.
For `s ≥ 7` the root itself has product at least `50`; for smaller roots
we use the index-`6` entry and the direct prefix estimate.
-/
theorem dl_right_root_spine_hKA_of_endpoint_all
    (n : ℕ) (hn_pos : 0 < n) (s : ℕ) (hs : 1 ≤ s)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hroot0 : (N 0).F = rootS s)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hst : (s : ℝ) + 1 ≤ t / 10000)
    (hc0 : 0 ≤ c)
    (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 *
          Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      92 / 100 *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  by_cases hs7 : 7 ≤ s
  · have hA : 7 ≤ s := hs7
    have hB : 8 ≤ s + 1 := by omega
    have hprod : 7 * 8 ≤ s * (s + 1) :=
      Nat.mul_le_mul hA hB
    have hmoNat : 50 ≤ s * (s + 1) := by omega
    have hmo0 :
        50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
      rw [hroot0]
      simp only [rootS, Farey.q, Farey.p]
      have hmoR : (50 : ℝ) ≤ (s : ℝ) * ((s : ℝ) + 1) := by
        exact_mod_cast hmoNat
      push_cast
      nlinarith [hmoR]
    exact dl_right_spine_hKA_of_endpoint
      n hn_pos N S t c ht ht3 hc0 hc_small
      hqpEnd hmEnd hDEnd hmo0
  · have hs6 : s ≤ 6 := by omega
    have hsR : (2 : ℝ) ≤ (s : ℝ) + 1 := by
      exact_mod_cast (show 2 ≤ s + 1 by omega)
    have ht20000 : 20000 ≤ t := by
      nlinarith [hst, hsR]
    have hPrefix :=
      dl_right_root_prefix_hKA n s hs hs6 N S hroot0 t ht3 ht20000
    by_cases hm6 : 6 ≤ m
    · have hq6 : (N 6).F.q = s := by
        rw [dl_right_spine_q_constant n N S 6 hm6, hroot0]
        simp [rootS, Farey.q]
      have hp6 : (N 6).F.p = 49 * s + 7 := by
        rw [dl_right_spine_p_formula n N S 6 hm6, hroot0]
        simp [rootS, Farey.p, Farey.K, Farey.q]
        ring
      have hB : 56 ≤ 49 * s + 7 := by omega
      have hprod : 1 * 56 ≤ s * (49 * s + 7) :=
        Nat.mul_le_mul hs hB
      have hmoNat : 50 ≤ s * (49 * s + 7) := by omega
      have hmoK :
          50 ≤ ((N 6).F.q : ℝ) * ((N 6).F.p : ℝ) := by
        rw [hq6, hp6]
        exact_mod_cast hmoNat
      have hLate :=
        dl_right_spine_hKA_from_late_entry
          (n := n) (hn_pos := hn_pos) (N := N) (S := S)
          (k := 6) (hk := hm6) (hmoK := hmoK)
          (t := t) (c := c) (ht := ht) (ht3 := ht3)
          (hc0 := hc0) (hc_small := hc_small)
          (hqpEnd := hqpEnd) (hmEnd := hmEnd) (hDEnd := hDEnd)
      refine ⟨?_, ?_⟩
      · intro j hj
        by_cases hj5 : j ≤ 5
        · exact hPrefix.1 j hj hj5
        · exact hLate.1 j hj
      · intro j hj
        by_cases hj5 : j ≤ 5
        · exact hPrefix.2 j hj hj5
        · exact hLate.2 j hj
    · have hm5 : m ≤ 5 := by omega
      refine ⟨?_, ?_⟩
      · intro j hj
        exact hPrefix.1 j hj (by omega)
      · intro j hj
        exact hPrefix.2 j hj (by omega)


/--
Weighted left-spine HKA bounds from a small oriented endpoint.  This is the
4/5-depth counterpart of dl_left_spine_hKA_of_endpoint; it leaves the
original 92/100 theorem intact for the source survival pipeline.
-/
theorem dl_left_spine_weightedHKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hpconst : ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
    intro j
    induction j with
    | zero => intro hj; rfl
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        rw [hF, Farey.leftChild_p]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.p : ℝ) = ((N m).F.p : ℝ) := by
        exact_mod_cast (hpconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_left_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  exact left_hKA_entry_survival n hn_pos N S t ht ht3 hpt0 hmo0
    (fun j hj => (hcurv j hj).2.2)

/-- Weighted right-spine HKA bounds from a small oriented endpoint. -/
theorem dl_right_spine_weightedHKA_of_endpoint
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hqconst : ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
    intro j
    induction j with
    | zero => intro hj; rfl
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        rw [hF, Farey.rightChild_q]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    calc
      ((N 0).F.q : ℝ) = ((N m).F.q : ℝ) := by
        exact_mod_cast (hqconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 10000 := hct
  have hcurv := dl_right_spine_curvature_of_endpoint
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  exact right_hKA_entry_survival n hn_pos N S t ht ht3 hqt0 hmo0
    (fun j hj => (hcurv j hj).2.2)

/--
The weighted left-spine endpoint estimate for a spine whose head is two
generations below a known ancestor (right child, then left child).
-/
theorem dl_left_spine_weightedHKA_of_two_generation_entry
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L P0 R0 : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (hD : 6 ≤ P.F.D) (hq : 1 ≤ P.F.q)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hP0F : P0.F = P.F.rightChild :=
    (step_branch_F n C P L P0 w1 hP).2
  have hN0F : (N 0).F = P0.F.leftChild :=
    (step_branch_F n C P0 (N 0) R0 w2 hP0).1
  have hmoNat := dl_left_two_child_product P.F hD hq
  have hmo0 :
      50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat
  exact dl_left_spine_weightedHKA_of_endpoint n hn_pos N S t c
    ht ht3 hc0 hc_small hpqEnd hmEnd hDEnd hmo0

/--
The weighted right-spine endpoint estimate for a spine whose head is two
generations below a known ancestor (left child, then right child).
-/
theorem dl_right_spine_weightedHKA_of_two_generation_entry
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L0 P0 R : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (hD : 6 ≤ P.F.D) (hp : 1 ≤ P.F.p)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hP0F : P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F : (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat := dl_right_two_child_product P.F hD hp
  have hmo0 :
      50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    have hmoNat' := hmoNat
    rw [mul_comm] at hmoNat'
    exact_mod_cast hmoNat'
  exact dl_right_spine_weightedHKA_of_endpoint n hn_pos N S t c
    ht ht3 hc0 hc_small hqpEnd hmEnd hDEnd hmo0


/-!
## Weighted HKA at a first curvature crossing

The endpoint-only wrappers above are useful when the endpoint itself is
still small.  For an actual first crossing, the final *parent* is the last
node at which the strict curvature estimate is available.  Monotonicity of
the Farey denominator propagates that estimate to every earlier parent;
the crossing lemmas in `SurvSpineHKA` then supply the weighted 4/5-depth
bound at the crossing node as well.
-/

/-- If the last parent is below the curvature threshold, every parent is. -/
theorem dl_left_spine_parent_curvature_of_last
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m) (hm : 0 < m)
    (hLast : 25 * (N (m - 1)).F.D ^ 3 < 4 * n) :
    ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n := by
  have hstep :
      ∀ j, j < m →
        (N (j + 1)).F = (N j).F.child false := by
    intro j hj
    rw [dl_left_spine_F_step n N S j hj]
    rfl
  have hmono :=
    dl_chain_mono (fun j => (N j).F) m false hstep
  intro j hj
  have hDle :
      (N j).F.D ≤ (N (m - 1)).F.D :=
    (hmono j (m - 1) (by omega) (by omega)).2
  have hcube :
      (N j).F.D ^ 3 ≤ (N (m - 1)).F.D ^ 3 :=
    Nat.pow_le_pow_left hDle 3
  exact lt_of_le_of_lt (Nat.mul_le_mul_left 25 hcube) hLast

/-- The mirrored parent-curvature propagation on a right spine. -/
theorem dl_right_spine_parent_curvature_of_last
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m) (hm : 0 < m)
    (hLast : 25 * (N (m - 1)).F.D ^ 3 < 4 * n) :
    ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n := by
  have hstep :
      ∀ j, j < m →
        (N (j + 1)).F = (N j).F.child true := by
    intro j hj
    rw [dl_right_spine_F_step n N S j hj]
    rfl
  have hmono :=
    dl_chain_mono (fun j => (N j).F) m true hstep
  intro j hj
  have hDle :
      (N j).F.D ≤ (N (m - 1)).F.D :=
    (hmono j (m - 1) (by omega) (by omega)).2
  have hcube :
      (N j).F.D ^ 3 ≤ (N (m - 1)).F.D ^ 3 :=
    Nat.pow_le_pow_left hDle 3
  exact lt_of_le_of_lt (Nat.mul_le_mul_left 25 hcube) hLast

/--
Weighted 4/5-depth HKA along a left spine ending at its first curvature
crossing.  The input curvature bound is needed only at the final parent.
-/
theorem dl_left_spine_weightedHKA_of_crossing
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ))
    (hm : 0 < m)
    (hLast : 25 * (N (m - 1)).F.D ^ 3 < 4 * n)
    (hCross : 4 * n ≤ 25 * (N m).F.D ^ 3) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hDpar :=
    dl_left_spine_parent_curvature_of_last n N S hm hLast
  have hq0 :
      ((N 0).F.q : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
    exact cube_le_of_le_D n (N 0).F.q (N 0).F.D
      (N 0).F.q_lt_D.le (hDpar 0 (by omega))
  have _hCrossingEndpoint := hCross
  exact left_hKA_entry_cross_survival n hn_pos N S t ht ht3
    hpt0 hmo0 (by
      have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
      nlinarith [hq0, hnR]) hDpar

/-- Weighted right-spine HKA at the first curvature crossing. -/
theorem dl_right_spine_weightedHKA_of_crossing
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ))
    (hm : 0 < m)
    (hLast : 25 * (N (m - 1)).F.D ^ 3 < 4 * n)
    (hCross : 4 * n ≤ 25 * (N m).F.D ^ 3) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hDpar :=
    dl_right_spine_parent_curvature_of_last n N S hm hLast
  have hp0 :
      ((N 0).F.p : ℝ) ^ 3 ≤ 4 / 25 * (n : ℝ) := by
    exact cube_le_of_le_D n (N 0).F.p (N 0).F.D
      (N 0).F.p_lt_D.le (hDpar 0 (by omega))
  have _hCrossingEndpoint := hCross
  exact right_hKA_entry_cross_survival n hn_pos N S t ht ht3
    hqt0 hmo0 (by
      have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
      nlinarith [hp0, hnR]) hDpar

/--
Non-root left-spine crossing wrapper.  The two-generation entry supplies
the product lower bound 50, while the ancestor's small D supplies the
entry's small p-coordinate.
-/
theorem dl_left_spine_weightedHKA_of_two_generation_crossing
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L P0 R0 : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (hD : 6 ≤ P.F.D) (hq : 1 ≤ P.F.q)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hPsmall : (P.F.D : ℝ) ≤ t / 10000)
    (hm : 0 < m)
    (hLast : 25 * (N (m - 1)).F.D ^ 3 < 4 * n)
    (hCross : 4 * n ≤ 25 * (N m).F.D ^ 3) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hP0F : P0.F = P.F.rightChild :=
    (step_branch_F n C P L P0 w1 hP).2
  have hN0F : (N 0).F = P0.F.leftChild :=
    (step_branch_F n C P0 (N 0) R0 w2 hP0).1
  have hN0p : (N 0).F.p = P.F.D := by
    rw [hN0F, hP0F]
    exact
      (Farey.leftChild_p (P.F.rightChild)).trans (Farey.rightChild_p P.F)
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 10000 := by
    have hN0pR : ((N 0).F.p : ℝ) = (P.F.D : ℝ) := by
      exact_mod_cast hN0p
    rw [hN0pR]
    exact hPsmall
  have hmoNat := dl_left_two_child_product P.F hD hq
  have hmo0 :
      50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat
  exact dl_left_spine_weightedHKA_of_crossing n hn_pos N S t ht ht3
    hpt0 hmo0 hm hLast hCross

/-- Mirrored non-root right-spine crossing wrapper. -/
theorem dl_right_spine_weightedHKA_of_two_generation_crossing
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L0 P0 R : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (hD : 6 ≤ P.F.D) (hp : 1 ≤ P.F.p)
    (t : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hPsmall : (P.F.D : ℝ) ≤ t / 10000)
    (hm : 0 < m)
    (hLast : 25 * (N (m - 1)).F.D ^ 3 < 4 * n)
    (hCross : 4 * n ≤ 25 * (N m).F.D ^ 3) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hP0F : P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F : (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hN0q : (N 0).F.q = P.F.D := by
    rw [hN0F, hP0F]
    exact
      (Farey.rightChild_q (P.F.leftChild)).trans (Farey.leftChild_q P.F)
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 10000 := by
    have hN0qR : ((N 0).F.q : ℝ) = (P.F.D : ℝ) := by
      exact_mod_cast hN0q
    rw [hN0qR]
    exact hPsmall
  have hmoNat := dl_right_two_child_product P.F hD hp
  have hmoNat' : 50 ≤ P.F.leftChild.D * P.F.D := by
    simpa only [Farey.rightChild_p, Farey.rightChild_q, Farey.leftChild_q] using hmoNat
  have hN0p : (N 0).F.p = P.F.leftChild.D := by
    rw [hN0F, hP0F]
    exact Farey.rightChild_p _
  have hmoNat'' : 50 ≤ P.F.D * P.F.leftChild.D := by
    calc
      50 ≤ P.F.leftChild.D * P.F.D := hmoNat'
      _ = P.F.D * P.F.leftChild.D := Nat.mul_comm _ _
  have hmo0 :
      50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0q, hN0p]
    exact_mod_cast hmoNat''
  exact dl_right_spine_weightedHKA_of_crossing n hn_pos N S t ht ht3
    hqt0 hmo0 hm hLast hCross


/--
Sharp HKA after an arbitrary interior entry whose product has reached 50.
Only estimates at and after that entry are asserted; a finite initial prefix
can be handled separately when a root starts below the product threshold.
-/
theorem dl_left_spine_hKA_from_late_entry_four_fifths
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (k : ℕ) (hk : k ≤ m)
    (hmoK : 50 ≤ ((N k).F.p : ℝ) * ((N k).F.q : ℝ))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, k ≤ j → j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, k ≤ j → j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
  have hlast : k + (m - k) = m := by omega
  have S' : IsLeftSpine n Ns (m - k) := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      obtain ⟨u, v, hv, hN⟩ := S.step (k + j) (by omega)
      refine ⟨u, v, hv, ?_⟩
      simpa [Ns, Nat.add_assoc] using hN
    · intro j hj
      exact S.inv (k + j) (by omega)
    · intro j hj
      exact S.hpos (k + j) (by omega)
    · intro j hj
      exact S.hp (k + j) (by omega)
  have hmoK' : 50 ≤ ((Ns 0).F.p : ℝ) * ((Ns 0).F.q : ℝ) := by
    simpa [Ns] using hmoK
  have hpqEnd' : (Ns (m - k)).F.p ≤ (Ns (m - k)).F.q := by
    simpa [Ns, hlast] using hpqEnd
  have hmEnd' : ((Ns (m - k)).F.m : ℝ) ≤ c * t := by
    simpa [Ns, hlast] using hmEnd
  have hDEnd' : ((Ns (m - k)).F.D : ℝ) ≤ 9 * c * t := by
    simpa [Ns, hlast] using hDEnd
  have hKA := dl_left_spine_hKA_of_endpoint_four_fifths
    n hn_pos Ns S' t c ht ht3 hc0 hc_small
    hpqEnd' hmEnd' hDEnd' hmoK'
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  refine ⟨?_, ?_⟩
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have h := hKA.1 (j - k) hsub
    simpa [Ns, hrel] using h
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have hKlocal := hKA.1 (j - k) hsub
    have hKj :
        ((N j).F.K : ℝ) ≤
          39 / 250 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) := by
      simpa [Ns, hrel] using hKlocal
    have hpR : 0 < ((N j).F.p : ℝ) := by
      exact_mod_cast S.hp j hj
    have hpEq : (N j).F.p = (N m).F.p := by
      calc
        (N j).F.p = (N 0).F.p :=
          dl_left_spine_p_constant n N S j hj
        _ = (N m).F.p :=
          (dl_left_spine_p_constant n N S m le_rfl).symm
    have hptj : ((N j).F.p : ℝ) ≤ t / 10000 := by
      calc
        ((N j).F.p : ℝ) = ((N m).F.p : ℝ) := by exact_mod_cast hpEq
        _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
        _ ≤ c * t := hmEnd
        _ ≤ t / 10000 := hct
    have hjj : 2 * ((N j).F.p : ℝ) * j ≤ (N j).F.K := by
      exact_mod_cast left_two_p_j_le n N S j hj
    have hA := hA_core_survival
      ((N j).F.p : ℝ) ((N j).F.K : ℝ) (j : ℝ) t (n : ℝ)
      hpR ht ht3 hptj hjj hKj
    rwa [mul_div_assoc] at hA

/-- Right-spine counterpart of sharp HKA after an arbitrary interior entry. -/
theorem dl_right_spine_hKA_from_late_entry_four_fifths
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (k : ℕ) (hk : k ≤ m)
    (hmoK : 50 ≤ ((N k).F.q : ℝ) * ((N k).F.p : ℝ))
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 10000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, k ≤ j → j ≤ m →
      ((N j).F.K : ℝ) ≤
        39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, k ≤ j → j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  let Ns : ℕ → Node := fun j => N (k + j)
  have hlast : k + (m - k) = m := by omega
  have S' : IsRightSpine n Ns (m - k) := by
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro j hj
      obtain ⟨u, v, hu, hN⟩ := S.step (k + j) (by omega)
      refine ⟨u, v, hu, ?_⟩
      simpa [Ns, Nat.add_assoc] using hN
    · intro j hj
      exact S.inv (k + j) (by omega)
    · intro j hj
      exact S.hpos (k + j) (by omega)
    · intro j hj
      exact S.hq (k + j) (by omega)
  have hmoK' : 50 ≤ ((Ns 0).F.q : ℝ) * ((Ns 0).F.p : ℝ) := by
    simpa [Ns] using hmoK
  have hqpEnd' : (Ns (m - k)).F.q ≤ (Ns (m - k)).F.p := by
    simpa [Ns, hlast] using hqpEnd
  have hmEnd' : ((Ns (m - k)).F.m : ℝ) ≤ c * t := by
    simpa [Ns, hlast] using hmEnd
  have hDEnd' : ((Ns (m - k)).F.D : ℝ) ≤ 9 * c * t := by
    simpa [Ns, hlast] using hDEnd
  have hKA := dl_right_spine_hKA_of_endpoint_four_fifths
    n hn_pos Ns S' t c ht ht3 hc0 hc_small
    hqpEnd' hmEnd' hDEnd' hmoK'
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 10000 := by
    nlinarith [hc_small, ht]
  refine ⟨?_, ?_⟩
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have h := hKA.1 (j - k) hsub
    simpa [Ns, hrel] using h
  · intro j hjk hj
    have hrel : k + (j - k) = j := by omega
    have hsub : j - k ≤ m - k := by omega
    have hKlocal := hKA.1 (j - k) hsub
    have hKj :
        ((N j).F.K : ℝ) ≤
          39 / 250 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) := by
      simpa [Ns, hrel] using hKlocal
    have hqR : 0 < ((N j).F.q : ℝ) := by
      exact_mod_cast S.hq j hj
    have hqEq : (N j).F.q = (N m).F.q := by
      calc
        (N j).F.q = (N 0).F.q :=
          dl_right_spine_q_constant n N S j hj
        _ = (N m).F.q :=
          (dl_right_spine_q_constant n N S m le_rfl).symm
    have hqtj : ((N j).F.q : ℝ) ≤ t / 10000 := by
      calc
        ((N j).F.q : ℝ) = ((N m).F.q : ℝ) := by exact_mod_cast hqEq
        _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
        _ ≤ c * t := hmEnd
        _ ≤ t / 10000 := hct
    have hjj : 2 * ((N j).F.q : ℝ) * j ≤ (N j).F.K := by
      exact_mod_cast right_two_q_j_le n N S j hj
    have hA := hA_core_survival
      ((N j).F.q : ℝ) ((N j).F.K : ℝ) (j : ℝ) t (n : ℝ)
      hqR ht ht3 hqtj hjj hKj
    rwa [mul_div_assoc] at hA


/-! Wide-window endpoint HKA: the short Farey side may now reach t/4000. -/

/-- The endpoint scale D ≤ 9ct with c ≤ 1/4000 gives a strict cubic
curvature margin, uniformly along a monotone Farey spine. -/
theorem dl_small_D_cube_strict_survival_wide
    (n : ℕ) (t c : ℝ) (D : ℕ)
    (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hD : (D : ℝ) ≤ 9 * c * t) :
    (D : ℝ) ^ 3 < (4 / 25 : ℝ) * (n : ℝ) := by
  have hD0 : (0 : ℝ) ≤ (D : ℝ) := Nat.cast_nonneg _
  have hc9 : 0 ≤ 9 * c := by positivity
  have hc9le : 9 * c ≤ (9 / 4000 : ℝ) := by nlinarith [hc_small]
  have hDpow := pow_le_pow_left₀ hD0 hD 3
  have hcoef : (9 * c) ^ 3 < (4 / 25 : ℝ) := by
    calc
      (9 * c) ^ 3 ≤ (9 / 4000 : ℝ) ^ 3 :=
        pow_le_pow_left₀ hc9 hc9le 3
      _ < 4 / 25 := by norm_num
  calc
    (D : ℝ) ^ 3 ≤ (9 * c * t) ^ 3 := hDpow
    _ = (9 * c) ^ 3 * t ^ 3 := by ring
    _ < (4 / 25 : ℝ) * t ^ 3 :=
      mul_lt_mul_of_pos_right hcoef (pow_pos ht 3)
    _ = (4 / 25 : ℝ) * (n : ℝ) := by rw [← hn]

/-- Small endpoint data propagate the curvature estimate along a left
spine in the t/4000 window. -/
theorem dl_left_spine_curvature_of_endpoint_survival_wide
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((N j).F.m : ℝ) ≤ c * t ∧
      ((N j).F.D : ℝ) ≤ 9 * c * t ∧
      ((N j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)) := by
  have hstep : ∀ j, j < m →
      (N (j + 1)).F = (N j).F.child false := by
    intro j hj
    rw [dl_left_spine_F_step n N S j hj]
    rfl
  have hDpos : ∀ j, j ≤ m → 0 < (N j).F.D := by
    intro j hj
    exact lt_of_lt_of_le (S.hp j hj) ((N j).F.p_lt_D.le)
  intro j hj
  have hmono := dl_chain_mono (fun j => (N j).F) m false hstep j m hj le_rfl
  have hmcast : ((N j).F.m : ℝ) ≤ ((N m).F.m : ℝ) := by exact_mod_cast hmono.1
  have hDcast : ((N j).F.D : ℝ) ≤ ((N m).F.D : ℝ) := by exact_mod_cast hmono.2
  have hmj : ((N j).F.m : ℝ) ≤ c * t := hmcast.trans hmEnd
  have hDj : ((N j).F.D : ℝ) ≤ 9 * c * t := hDcast.trans hDEnd
  have hcube := dl_small_D_cube_strict_survival_wide n t c (N j).F.D
    ht hn hc0 hc_small hDj
  have hnR : (0 : ℝ) < (n : ℝ) := by rw [hn]; positivity
  have hcurv := hk_of_cube ((N j).F.D : ℝ) (n : ℝ) (2 / 5)
    (by exact_mod_cast hDpos j hj) hnR (by norm_num) (by nlinarith [hcube])
  exact ⟨hmj, hDj, hcurv⟩

/-- The right-spine mirror of the t/4000 curvature propagation. -/
theorem dl_right_spine_curvature_of_endpoint_survival_wide
    (n : ℕ) (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (hn : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    ∀ j, j ≤ m →
      ((N j).F.m : ℝ) ≤ c * t ∧
      ((N j).F.D : ℝ) ≤ 9 * c * t ∧
      ((N j).F.D : ℝ) ≤
        (2 / 5 : ℝ) * Real.sqrt ((n : ℝ) / ((N j).F.D : ℝ)) := by
  have hstep : ∀ j, j < m →
      (N (j + 1)).F = (N j).F.child true := by
    intro j hj
    rw [dl_right_spine_F_step n N S j hj]
    rfl
  have hDpos : ∀ j, j ≤ m → 0 < (N j).F.D := by
    intro j hj
    exact lt_of_lt_of_le (S.hq j hj) ((N j).F.q_lt_D.le)
  intro j hj
  have hmono := dl_chain_mono (fun j => (N j).F) m true hstep j m hj le_rfl
  have hmcast : ((N j).F.m : ℝ) ≤ ((N m).F.m : ℝ) := by exact_mod_cast hmono.1
  have hDcast : ((N j).F.D : ℝ) ≤ ((N m).F.D : ℝ) := by exact_mod_cast hmono.2
  have hmj : ((N j).F.m : ℝ) ≤ c * t := hmcast.trans hmEnd
  have hDj : ((N j).F.D : ℝ) ≤ 9 * c * t := hDcast.trans hDEnd
  have hcube := dl_small_D_cube_strict_survival_wide n t c (N j).F.D
    ht hn hc0 hc_small hDj
  have hnR : (0 : ℝ) < (n : ℝ) := by rw [hn]; positivity
  have hcurv := hk_of_cube ((N j).F.D : ℝ) (n : ℝ) (2 / 5)
    (by exact_mod_cast hDpos j hj) hnR (by norm_num) (by nlinarith [hcube])
  exact ⟨hmj, hDj, hcurv⟩

/-- Wide-window left-spine HKA from the endpoint data and a product-50 entry. -/
theorem dl_left_spine_hKA_of_endpoint_survival_wide
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsLeftSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hpconst : ∀ j, j ≤ m → (N j).F.p = (N 0).F.p := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_left_spine_F_step n N S j (by omega)
        rw [hF, Farey.leftChild_p]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.p := by
    unfold Farey.m
    exact min_eq_left hpqEnd
  have hct : c * t ≤ t / 4000 := by nlinarith [hc_small, ht]
  have hpt0 : ((N 0).F.p : ℝ) ≤ t / 4000 := by
    calc
      ((N 0).F.p : ℝ) = ((N m).F.p : ℝ) := by
        exact_mod_cast (hpconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 4000 := hct
  have hcurv := dl_left_spine_curvature_of_endpoint_survival_wide
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  have hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n := by
    intro j hj
    have hDj := (hcurv j (by omega)).2.1
    have hcube := dl_small_D_cube_strict_survival_wide n t c (N j).F.D
      ht ht3 hc0 hc_small hDj
    have hcubeR : (25 : ℝ) * ((N j).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
      nlinarith [hcube]
    exact_mod_cast hcubeR
  have hD0 := (hcurv 0 (Nat.zero_le _)).2.1
  have hDcube0 := dl_small_D_cube_strict_survival_wide n t c (N 0).F.D
    ht ht3 hc0 hc_small hD0
  have hqD : (N 0).F.q ≤ (N 0).F.D := (N 0).F.q_lt_D.le
  have hqD' : ((N 0).F.q : ℝ) ≤ ((N 0).F.D : ℝ) := by exact_mod_cast hqD
  have hqcube : ((N 0).F.q : ℝ) ^ 3 ≤ ((N 0).F.D : ℝ) ^ 3 := by
    exact pow_le_pow_left₀ (Nat.cast_nonneg _) hqD' 3
  have hq0 : ((N 0).F.q : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
    have hqsmall : ((N 0).F.q : ℝ) ^ 3 < 4 / 25 * (n : ℝ) :=
      lt_of_le_of_lt hqcube hDcube0
    nlinarith [hqsmall, (show 0 < (n : ℝ) by exact_mod_cast hn_pos)]
  exact left_hKA_entry_cross_survival_wide n hn_pos N S t ht ht3
    hpt0 hmo0 hq0 hDpar

/-- Wide-window right-spine HKA from the endpoint data and a product-50 entry. -/
theorem dl_right_spine_hKA_of_endpoint_survival_wide
    (n : ℕ) (hn_pos : 0 < n)
    (N : ℕ → Node) {m : ℕ} (S : IsRightSpine n N m)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t)
    (hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ)) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hqconst : ∀ j, j ≤ m → (N j).F.q = (N 0).F.q := by
    intro j
    induction j with
    | zero =>
        intro hj
        rfl
    | succ j ih =>
        intro hj
        have hF := dl_right_spine_F_step n N S j (by omega)
        rw [hF, Farey.rightChild_q]
        exact ih (by omega)
  have hmEq : (N m).F.m = (N m).F.q := by
    unfold Farey.m
    exact min_eq_right hqpEnd
  have hct : c * t ≤ t / 4000 := by nlinarith [hc_small, ht]
  have hqt0 : ((N 0).F.q : ℝ) ≤ t / 4000 := by
    calc
      ((N 0).F.q : ℝ) = ((N m).F.q : ℝ) := by
        exact_mod_cast (hqconst m le_rfl).symm
      _ = ((N m).F.m : ℝ) := by exact_mod_cast hmEq.symm
      _ ≤ c * t := hmEnd
      _ ≤ t / 4000 := hct
  have hcurv := dl_right_spine_curvature_of_endpoint_survival_wide
    n N S t c ht ht3 hc0 hc_small hmEnd hDEnd
  have hDpar : ∀ j, j < m → 25 * (N j).F.D ^ 3 < 4 * n := by
    intro j hj
    have hDj := (hcurv j (by omega)).2.1
    have hcube := dl_small_D_cube_strict_survival_wide n t c (N j).F.D
      ht ht3 hc0 hc_small hDj
    have hcubeR : (25 : ℝ) * ((N j).F.D : ℝ) ^ 3 < 4 * (n : ℝ) := by
      nlinarith [hcube]
    exact_mod_cast hcubeR
  have hD0 := (hcurv 0 (Nat.zero_le _)).2.1
  have hDcube0 := dl_small_D_cube_strict_survival_wide n t c (N 0).F.D
    ht ht3 hc0 hc_small hD0
  have hpD : (N 0).F.p ≤ (N 0).F.D := (N 0).F.p_lt_D.le
  have hpD' : ((N 0).F.p : ℝ) ≤ ((N 0).F.D : ℝ) := by exact_mod_cast hpD
  have hpcube : ((N 0).F.p : ℝ) ^ 3 ≤ ((N 0).F.D : ℝ) ^ 3 := by
    exact pow_le_pow_left₀ (Nat.cast_nonneg _) hpD' 3
  have hp0 : ((N 0).F.p : ℝ) ^ 3 ≤ 25 / 144 * (n : ℝ) := by
    have hpsmall : ((N 0).F.p : ℝ) ^ 3 < 4 / 25 * (n : ℝ) :=
      lt_of_le_of_lt hpcube hDcube0
    nlinarith [hpsmall, (show 0 < (n : ℝ) by exact_mod_cast hn_pos)]
  exact right_hKA_entry_cross_survival_wide n hn_pos N S t ht ht3
    hqt0 hmo0 hp0 hDpar

/-- Two-generation left-spine entry at the wider t/4000 scale. -/
theorem dl_left_spine_hKA_of_two_generation_entry_survival_wide
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L P0 R0 : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ}
    (S : IsLeftSpine n N m)
    (hP : step n C P = .branch w1 L P0)
    (hP0 : step n C P0 = .branch w2 (N 0) R0)
    (hD : 6 ≤ P.F.D) (hq : 1 ≤ P.F.q)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hpqEnd : (N m).F.p ≤ (N m).F.q)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.p : ℝ) * n)) /
          ((N j).F.p : ℝ))) := by
  have hP0F : P0.F = P.F.rightChild :=
    (step_branch_F n C P L P0 w1 hP).2
  have hN0F : (N 0).F = P0.F.leftChild :=
    (step_branch_F n C P0 (N 0) R0 w2 hP0).1
  have hmoNat := dl_left_two_child_product P.F hD hq
  have hmo0 : 50 ≤ ((N 0).F.p : ℝ) * ((N 0).F.q : ℝ) := by
    rw [hN0F, hP0F]
    exact_mod_cast hmoNat
  exact dl_left_spine_hKA_of_endpoint_survival_wide n hn_pos N S
    t c ht ht3 hc0 hc_small hpqEnd hmEnd hDEnd hmo0

/-- Two-generation right-spine entry at the wider t/4000 scale. -/
theorem dl_right_spine_hKA_of_two_generation_entry_survival_wide
    (n : ℕ) (hn_pos : 0 < n) (C : ℕ)
    (P L0 P0 R : Node) (w1 w2 : ℕ)
    (N : ℕ → Node) {m : ℕ}
    (S : IsRightSpine n N m)
    (hP : step n C P = .branch w1 P0 R)
    (hP0 : step n C P0 = .branch w2 L0 (N 0))
    (hD : 6 ≤ P.F.D) (hp : 1 ≤ P.F.p)
    (t c : ℝ) (ht : 0 < t) (ht3 : (n : ℝ) = t ^ 3)
    (hc0 : 0 ≤ c) (hc_small : c ≤ (1 / 4000 : ℝ))
    (hqpEnd : (N m).F.q ≤ (N m).F.p)
    (hmEnd : ((N m).F.m : ℝ) ≤ c * t)
    (hDEnd : ((N m).F.D : ℝ) ≤ 9 * c * t) :
    (∀ j : ℕ, j ≤ m →
      ((N j).F.K : ℝ) ≤
        23 / 100 * Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n))) ∧
    (∀ j : ℕ, j ≤ m → 3 + (j : ℝ) <
      (4 / 5 : ℝ) *
        (Real.sqrt (Real.sqrt (((N j).F.q : ℝ) * n)) /
          ((N j).F.q : ℝ))) := by
  have hP0F : P0.F = P.F.leftChild :=
    (step_branch_F n C P P0 R w1 hP).1
  have hN0F : (N 0).F = P0.F.rightChild :=
    (step_branch_F n C P0 L0 (N 0) w2 hP0).2
  have hmoNat := dl_right_two_child_product P.F hD hp
  have hmo0 : 50 ≤ ((N 0).F.q : ℝ) * ((N 0).F.p : ℝ) := by
    rw [hN0F, hP0F]
    have hmoNat' := hmoNat
    rw [mul_comm] at hmoNat'
    exact_mod_cast hmoNat'
  exact dl_right_spine_hKA_of_endpoint_survival_wide n hn_pos N S
    t c ht ht3 hc0 hc_small hqpEnd hmEnd hDEnd hmo0

end Sladkey
end DirichletDivisor
