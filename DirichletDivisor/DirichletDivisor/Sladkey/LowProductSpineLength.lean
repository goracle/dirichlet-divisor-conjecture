import DirichletDivisor.Sladkey.LowProductCharge
import DirichletDivisor.Sladkey.SurvSpineIterRight

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Along a left spine, the square root of the growing product gains
strictly more than sqrt(p) at every step. -/
theorem spineW_left_sqrt_linear_growth (F : Farey)
    (hp : 0 < F.p) (hq : 0 < F.q) :
    ∀ k : ℕ,
      (k : ℝ) * Real.sqrt (F.p : ℝ) <
        Real.sqrt ((spineW F false k).q : ℝ) := by
  intro k
  induction k with
  | zero =>
      change (0 : ℝ) * Real.sqrt (F.p : ℝ) < Real.sqrt (F.q : ℝ)
      simp only [zero_mul]
      exact Real.sqrt_pos.mpr (by exact_mod_cast hq)
  | succ k ih =>
      have hp' := (spineW_left_pq F k).1
      have hpCast : ((spineW F false k).p : ℝ) = (F.p : ℝ) := by
        exact_mod_cast hp'
      have hgrowth := spineW_left_sqrt_growth F k
      rw [hpCast] at hgrowth
      calc
        ((k + 1 : ℕ) : ℝ) * Real.sqrt (F.p : ℝ) =
            (k : ℝ) * Real.sqrt (F.p : ℝ) +
              Real.sqrt (F.p : ℝ) := by
                push_cast
                ring
        _ < Real.sqrt ((spineW F false k).q : ℝ) +
              Real.sqrt (F.p : ℝ) := by
                linarith [ih]
        _ < Real.sqrt ((spineW F false (k + 1)).q : ℝ) := hgrowth

/-- Right-spine mirror of spineW_left_sqrt_linear_growth. -/
theorem spineW_right_sqrt_linear_growth (F : Farey)
    (hp : 0 < F.p) (hq : 0 < F.q) :
    ∀ k : ℕ,
      (k : ℝ) * Real.sqrt (F.q : ℝ) <
        Real.sqrt ((spineW F true k).p : ℝ) := by
  intro k
  induction k with
  | zero =>
      change (0 : ℝ) * Real.sqrt (F.q : ℝ) < Real.sqrt (F.p : ℝ)
      simp only [zero_mul]
      exact Real.sqrt_pos.mpr (by exact_mod_cast hp)
  | succ k ih =>
      have hq' := (spineW_right_pq F k).1
      have hqCast : ((spineW F true k).q : ℝ) = (F.q : ℝ) := by
        exact_mod_cast hq'
      have hgrowth := spineW_right_sqrt_growth F k
      rw [hqCast] at hgrowth
      calc
        ((k + 1 : ℕ) : ℝ) * Real.sqrt (F.q : ℝ) =
            (k : ℝ) * Real.sqrt (F.q : ℝ) +
              Real.sqrt (F.q : ℝ) := by
                push_cast
                ring
        _ < Real.sqrt ((spineW F true k).p : ℝ) +
              Real.sqrt (F.q : ℝ) := by
                linarith [ih]
        _ < Real.sqrt ((spineW F true (k + 1)).p : ℝ) := hgrowth

/-- The smaller product is constant on a left smaller-product spine. -/
theorem spineW_left_m_eq (F : Farey) (hsmall : F.p ≤ F.q) (k : ℕ) :
    (spineW F false k).m = F.m := by
  change min (spineW F false k).p (spineW F false k).q = min F.p F.q
  rw [(spineW_left_pq F k).1,
    min_eq_left (hsmall.trans (spineW_left_pq F k).2),
    min_eq_left hsmall]

/-- The smaller product is constant on a right smaller-product spine. -/
theorem spineW_right_m_eq (F : Farey) (hsmall : F.q ≤ F.p) (k : ℕ) :
    (spineW F true k).m = F.m := by
  change min (spineW F true k).p (spineW F true k).q = min F.p F.q
  rw [(spineW_right_pq F k).1,
    min_eq_right (hsmall.trans (spineW_right_pq F k).2),
    min_eq_right hsmall]

/-- The path length on a left spine is strictly smaller than
sqrt(D_endpoint / p). -/
theorem spineW_left_length_lt_sqrtD (F : Farey)
    (hp : 0 < F.p) (hq : 0 < F.q) (k : ℕ) :
    (k : ℝ) * Real.sqrt (F.p : ℝ) <
      Real.sqrt ((spineW F false k).D : ℝ) := by
  have hgrowth := spineW_left_sqrt_linear_growth F hp hq k
  have hqD : (spineW F false k).q < (spineW F false k).D :=
    (spineW F false k).q_lt_D
  have hqDReal :
      ((spineW F false k).q : ℝ) < ((spineW F false k).D : ℝ) := by
    exact_mod_cast hqD
  have hsqrt := Real.sqrt_lt_sqrt (by positivity) hqDReal
  exact hgrowth.trans hsqrt

/-- Right-spine mirror of spineW_left_length_lt_sqrtD. -/
theorem spineW_right_length_lt_sqrtD (F : Farey)
    (hp : 0 < F.p) (hq : 0 < F.q) (k : ℕ) :
    (k : ℝ) * Real.sqrt (F.q : ℝ) <
      Real.sqrt ((spineW F true k).D : ℝ) := by
  have hgrowth := spineW_right_sqrt_linear_growth F hp hq k
  have hpD : (spineW F true k).p < (spineW F true k).D :=
    (spineW F true k).p_lt_D
  have hpDReal :
      ((spineW F true k).p : ℝ) < ((spineW F true k).D : ℝ) := by
    exact_mod_cast hpD
  have hsqrt := Real.sqrt_lt_sqrt (by positivity) hpDReal
  exact hgrowth.trans hsqrt

/--
A certified left-spine endpoint with D <= 0.62 t has fewer than
sqrt(t/m) branch steps.  Since 0.62 < 1, the constant is absorbed.
-/
theorem spineW_left_length_bound (F : Farey)
    (hp : 0 < F.p) (hq : 0 < F.q) (hsmall : F.p ≤ F.q)
    (k : ℕ) (t : ℝ) (ht : 0 < t)
    (hD : ((spineW F false k).D : ℝ) ≤ 62 / 100 * t) :
    (k : ℝ) < Real.sqrt t / Real.sqrt (F.m : ℝ) := by
  have hDlt : ((spineW F false k).D : ℝ) < t := by
    nlinarith
  have hsqrtD := Real.sqrt_lt_sqrt (by positivity) hDlt
  have hprod :
      (k : ℝ) * Real.sqrt (F.p : ℝ) < Real.sqrt t :=
    (spineW_left_length_lt_sqrtD F hp hq k).trans hsqrtD
  have hm : F.m = F.p := by
    unfold Farey.m
    exact min_eq_left hsmall
  rw [hm]
  have hpReal : (0 : ℝ) < (F.p : ℝ) := by exact_mod_cast hp
  have hpSqrt : 0 < Real.sqrt (F.p : ℝ) := Real.sqrt_pos.mpr hpReal
  exact (lt_div_iff₀ hpSqrt).2 hprod

/-- Right-spine mirror of spineW_left_length_bound. -/
theorem spineW_right_length_bound (F : Farey)
    (hp : 0 < F.p) (hq : 0 < F.q) (hsmall : F.q ≤ F.p)
    (k : ℕ) (t : ℝ) (ht : 0 < t)
    (hD : ((spineW F true k).D : ℝ) ≤ 62 / 100 * t) :
    (k : ℝ) < Real.sqrt t / Real.sqrt (F.m : ℝ) := by
  have hDlt : ((spineW F true k).D : ℝ) < t := by
    nlinarith
  have hsqrtD := Real.sqrt_lt_sqrt (by positivity) hDlt
  have hprod :
      (k : ℝ) * Real.sqrt (F.q : ℝ) < Real.sqrt t :=
    (spineW_right_length_lt_sqrtD F hp hq k).trans hsqrtD
  have hm : F.m = F.q := by
    unfold Farey.m
    exact min_eq_right hsmall
  rw [hm]
  have hqReal : (0 : ℝ) < (F.q : ℝ) := by exact_mod_cast hq
  have hqSqrt : 0 < Real.sqrt (F.q : ℝ) := Real.sqrt_pos.mpr hqReal
  exact (lt_div_iff₀ hqSqrt).2 hprod

/--
The geometric endpoint form of the low-side spine charge.  Every fallback
endpoint is assigned to its maximal smaller-product spine; the endpoint
node is the corresponding spineW iterate, and its determinant is at most
0.62 t.  The preceding lemmas discharge the per-spine length estimate,
and LowProductCharge sums those lengths over the divisor-pair frontier.
-/
theorem lowProductFallback_spineLength_charge_of_endpoints
    (n C : ℕ) (root : ℕ → Node) (S : Finset (ℕ × List Bool)) (P : ℕ)
    (hLeaves : ∀ x ∈ S, ∃ M r w,
      pathNode n C (root x.1) x.2 = some M ∧
        step n C M = .leaf (.fallback r) w)
    (hs : ∀ x ∈ S, 1 ≤ x.1) (hP : 1 ≤ P)
    (t : ℝ) (ht : 0 < t)
    (length : (ℕ × List Bool) → ℕ)
    (hSpines : ∀ x ∈ lowProductFallbackSet P S,
      ∃ F k, length x = k ∧
        ((0 < F.p ∧ 0 < F.q ∧ F.p ≤ F.q ∧
            nodeF x = spineW F false k ∧
            ((spineW F false k).D : ℝ) ≤ 62 / 100 * t) ∨
         (0 < F.p ∧ 0 < F.q ∧ F.q ≤ F.p ∧
            nodeF x = spineW F true k ∧
            ((spineW F true k).D : ℝ) ≤ 62 / 100 * t))) :
    (∑ x ∈ lowProductFallbackSet P S, (length x : ℝ)) ≤
      4 * Real.sqrt t * Real.sqrt (P : ℝ) *
        (1 + Real.log P / 2) := by
  have hLength : ∀ x ∈ lowProductFallbackSet P S,
      (length x : ℝ) ≤
        Real.sqrt t / Real.sqrt ((nodeF x).m : ℝ) := by
    intro x hx
    obtain ⟨F, k, hlen, hspine⟩ := hSpines x hx
    rcases hspine with
      ⟨hp, hq, hsmall, hnode, hD⟩ |
      ⟨hp, hq, hsmall, hnode, hD⟩
    · have hgeom := spineW_left_length_bound F hp hq hsmall k t ht hD
      have hmNode : (nodeF x).m = F.m := by
        rw [hnode, spineW_left_m_eq F hsmall k]
      rw [hlen]
      rw [← hmNode] at hgeom
      exact hgeom.le
    · have hgeom := spineW_right_length_bound F hp hq hsmall k t ht hD
      have hmNode : (nodeF x).m = F.m := by
        rw [hnode, spineW_right_m_eq F hsmall k]
      rw [hlen]
      rw [← hmNode] at hgeom
      exact hgeom.le
  exact lowProductFallback_spineLength_charge
    n C root S P hLeaves hs hP t (le_of_lt ht) length hLength

end Sladkey
end DirichletDivisor
