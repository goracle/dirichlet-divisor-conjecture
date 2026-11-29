import DirichletDivisor.Sladkey.Span

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: leaf count `L √L ≤ A/2` from the span budget and the Farey measure

Per root of span `A = X(root)`: the frontier has `L` nodes with
* `∑ X(M) ≤ A`           (`frontier_span`),
* `X(M) ≥ b₁+b₂ ≥ 2√(b₁b₂)`  (positive dimensions),
* `∑ 1/(b₁b₂) ≤ 1`        (additivity of the Farey measure `1/(b₁b₂)`),
and the tangent-line inequality `2r³ − 3 s r² + s³ = (r−s)²(2r+s) ≥ 0` (Jensen for `r^(-2)`) gives
`L √L ≤ ∑ r_i ≤ A/2`, i.e. `L ≤ (A/2)^(2/3)`.
-/

namespace DirichletDivisor
namespace Sladkey

theorem step_branch_b (n C : ℕ) (N L R : Node) (w : ℕ) (h : step n C N = .branch w L R) :
    L.F.b1 = N.F.b1 ∧ L.F.b2 = N.F.b1 + N.F.b2 ∧
      R.F.b1 = N.F.b1 + N.F.b2 ∧ R.F.b2 = N.F.b2 := by
  obtain ⟨hL, hR⟩ := step_branch_F n C N L R w h
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [hL, Farey.leftChild]
  · simp [hL, Farey.leftChild]
  · simp [hR, Farey.rightChild]
  · simp [hR, Farey.rightChild]

theorem leaf_pos (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    (0 < N.w ∧ 0 < N.h ∧ 0 < N.F.b1 ∧ 0 < N.F.b2) →
    ∀ M ∈ leafNodes n C fuel N, 0 < M.w ∧ 0 < M.h ∧ 0 < M.F.b1 ∧ 0 < M.F.b2 := by
  intro fuel
  induction fuel with
  | zero => intro N hN M hM; simp [leafNodes] at hM; subst hM; exact hN
  | succ f ih =>
    intro N hN M hM
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp [leafNodes, hs] at hM; subst hM; exact hN
    · simp only [leafNodes, hs, List.mem_append] at hM
      obtain ⟨pL1, pL2, pR1, pR2⟩ := step_branch_pos n C N L R w hs
      obtain ⟨e1, e2, e3, e4⟩ := step_branch_b n C N L R w hs
      obtain ⟨_, _, hb1, hb2⟩ := hN
      rcases hM with hM | hM
      · exact ih L ⟨pL1, pL2, by omega, by omega⟩ M hM
      · exact ih R ⟨pR1, pR2, by omega, by omega⟩ M hM

theorem leaf_mu (n C : ℕ) : ∀ (fuel : ℕ) (N : Node), 0 < N.F.b1 → 0 < N.F.b2 →
    ((leafNodes n C fuel N).map (fun M => 1 / ((M.F.b1 : ℝ) * M.F.b2))).sum
      ≤ 1 / ((N.F.b1 : ℝ) * N.F.b2) := by
  intro fuel
  induction fuel with
  | zero => intro N _ _; simp [leafNodes]
  | succ f ih =>
    intro N hb1 hb2
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp [leafNodes, hs]
    · obtain ⟨e1, e2, e3, e4⟩ := step_branch_b n C N L R w hs
      have hL := ih L (by omega) (by omega)
      have hR := ih R (by omega) (by omega)
      simp only [leafNodes, hs, List.map_append, List.sum_append]
      have e : 1 / ((L.F.b1 : ℝ) * L.F.b2) + 1 / ((R.F.b1 : ℝ) * R.F.b2)
          = 1 / ((N.F.b1 : ℝ) * N.F.b2) := by
        rw [e1, e2, e3, e4]
        push_cast
        have p1 : (N.F.b1 : ℝ) ≠ 0 := by exact_mod_cast hb1.ne'
        have p2 : (N.F.b2 : ℝ) ≠ 0 := by exact_mod_cast hb2.ne'
        have p3 : (N.F.b1 : ℝ) + N.F.b2 ≠ 0 := by
          have : (0 : ℝ) < (N.F.b1 : ℝ) + N.F.b2 := by
            have a : (0 : ℝ) < N.F.b1 := by exact_mod_cast hb1
            have b : (0 : ℝ) < N.F.b2 := by exact_mod_cast hb2
            linarith
          exact this.ne'
        field_simp
        ring
      linarith

theorem list_tangent (s : ℝ) (hs : 0 ≤ s) : ∀ rs : List ℝ, (∀ r ∈ rs, 0 < r) →
    3 / 2 * s * (rs.length : ℝ) - s ^ 3 / 2 * (rs.map (fun r => 1 / r ^ 2)).sum ≤ rs.sum := by
  intro rs
  induction rs with
  | nil => intro _; simp
  | cons r rs ih =>
    intro hpos
    have hr : 0 < r := hpos r (by simp)
    have ih' := ih (fun x hx => hpos x (by simp [hx]))
    have key : 3 / 2 * s - s ^ 3 / 2 * (1 / r ^ 2) ≤ r := by
      have h0 : 0 ≤ (r - s) ^ 2 * (2 * r + s) := by positivity
      have h2 : 0 < r ^ 2 := by positivity
      have e : 3 / 2 * s - s ^ 3 / 2 * (1 / r ^ 2) = (3 * s * r ^ 2 - s ^ 3) / (2 * r ^ 2) := by
        field_simp
      rw [e, div_le_iff₀ (by positivity)]
      nlinarith [h0]
    simp only [List.length_cons, List.map_cons, List.sum_cons, Nat.cast_add, Nat.cast_one]
    nlinarith [ih', key]

theorem final_ineq (s L T S R : ℝ) (hs : 0 ≤ s) (hs2 : s * s = L)
    (htan : 3 / 2 * s * L - s ^ 3 / 2 * T ≤ R) (hT : T ≤ 1) (hR : R ≤ S / 2) :
    L * s ≤ S / 2 := by
  have h3 : s ^ 3 = s * L := by rw [← hs2]; ring
  have h4 : s ^ 3 / 2 * T ≤ s ^ 3 / 2 := mul_le_of_le_one_right (by positivity) hT
  nlinarith [htan, h4, h3]

theorem sum_le_aux (l : List Node) (f : Node → ℝ) (g : Node → ℕ)
    (h : ∀ M ∈ l, 2 * f M ≤ (g M : ℝ)) :
    2 * (l.map f).sum ≤ (((l.map g).sum : ℕ) : ℝ) := by
  induction l with
  | nil => simp
  | cons M l ih =>
    simp only [List.map_cons, List.sum_cons, Nat.cast_add]
    have h1 := h M (by simp)
    have h2 := ih (fun x hx => h x (by simp [hx]))
    linarith

theorem leaf_count (n C : ℕ) (fuel : ℕ) (N : Node) (hT : TreeMono n C fuel N)
    (hN : 0 < N.w ∧ 0 < N.h ∧ 0 < N.F.b1 ∧ 0 < N.F.b2) :
    ((leafNodes n C fuel N).length : ℝ) * Real.sqrt ((leafNodes n C fuel N).length)
      ≤ (spanX N : ℝ) / 2 := by
  have hpos := leaf_pos n C fuel N hN
  have hmu := leaf_mu n C fuel N hN.2.2.1 hN.2.2.2
  have hsp := frontier_span n C fuel N hT
  have hrpos : ∀ r ∈ (leafNodes n C fuel N).map (fun M => Real.sqrt ((M.F.b1 : ℝ) * M.F.b2)),
      0 < r := by
    intro r hr
    rw [List.mem_map] at hr
    obtain ⟨M, hM, rfl⟩ := hr
    obtain ⟨_, _, h1, h2⟩ := hpos M hM
    exact Real.sqrt_pos.mpr (mul_pos (by exact_mod_cast h1) (by exact_mod_cast h2))
  have hmap : ((leafNodes n C fuel N).map (fun M => Real.sqrt ((M.F.b1 : ℝ) * M.F.b2))).map
        (fun r => 1 / r ^ 2)
      = (leafNodes n C fuel N).map (fun M => 1 / ((M.F.b1 : ℝ) * M.F.b2)) := by
    rw [List.map_map]
    apply List.map_congr_left
    intro M _
    simp only [Function.comp]
    rw [Real.sq_sqrt (by positivity)]
  have hb : (1 : ℝ) ≤ (N.F.b1 : ℝ) * N.F.b2 := by
    have h1 : (1 : ℝ) ≤ N.F.b1 := Nat.one_le_cast.mpr hN.2.2.1
    have h2 : (1 : ℝ) ≤ N.F.b2 := Nat.one_le_cast.mpr hN.2.2.2
    nlinarith
  have hsum : (((leafNodes n C fuel N).map (fun M => Real.sqrt ((M.F.b1 : ℝ) * M.F.b2))).map
        (fun r => 1 / r ^ 2)).sum ≤ 1 := by
    rw [hmap]
    refine hmu.trans ?_
    rw [div_le_one (by linarith)]
    exact hb
  have hlen : ((leafNodes n C fuel N).map
      (fun M => Real.sqrt ((M.F.b1 : ℝ) * M.F.b2))).length = (leafNodes n C fuel N).length := by
    simp
  have tang := list_tangent (Real.sqrt ((leafNodes n C fuel N).length : ℝ)) (Real.sqrt_nonneg _)
    _ hrpos
  rw [hlen] at tang
  have hbound := sum_le_aux (leafNodes n C fuel N)
    (fun M => Real.sqrt ((M.F.b1 : ℝ) * M.F.b2)) spanX (by
      intro M hM
      obtain ⟨hw, hh, h1, h2⟩ := hpos M hM
      have hsx : M.F.b1 + M.F.b2 ≤ spanX M := by
        unfold spanX
        nlinarith [Nat.mul_le_mul_left M.F.b2 hw, Nat.mul_le_mul_left M.F.b1 hh]
      have hsxR : (M.F.b1 : ℝ) + M.F.b2 ≤ (spanX M : ℝ) := by exact_mod_cast hsx
      have amgm : Real.sqrt ((M.F.b1 : ℝ) * M.F.b2) ≤ ((M.F.b1 : ℝ) + M.F.b2) / 2 :=
        Real.sqrt_le_iff.mpr ⟨by positivity, by nlinarith [sq_nonneg ((M.F.b1 : ℝ) - M.F.b2)]⟩
      show 2 * Real.sqrt ((M.F.b1 : ℝ) * M.F.b2) ≤ (spanX M : ℝ)
      linarith)
  have hsp' : ((leafNodes n C fuel N).map spanX).sum ≤ spanX N :=
    le_trans (Nat.le_add_right _ _) hsp
  have hspR : ((((leafNodes n C fuel N).map spanX).sum : ℕ) : ℝ) ≤ (spanX N : ℝ) := by
    exact_mod_cast hsp'
  exact final_ineq (Real.sqrt ((leafNodes n C fuel N).length : ℝ))
    ((leafNodes n C fuel N).length : ℝ) _ (spanX N : ℝ) _ (Real.sqrt_nonneg _)
    (Real.mul_self_sqrt (Nat.cast_nonneg _)) tang hsum (by linarith)

theorem leafNodes_length (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    (leafNodes n C fuel N).length = (run n C fuel N).leaves + stubs n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N; rfl
  | succ f ih =>
    intro N
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · rw [run_succ_leaf n C f N k w hs]
      simp [leafNodes, stubs, hs]
    · rw [run_succ_branch n C f N L R w hs]
      have h1 := ih L
      have h2 := ih R
      simp only [leafNodes, stubs, hs, List.length_append, Tally.add_leaves]
      show (leafNodes n C f L).length + (leafNodes n C f R).length =
        0 + (run n C f L).leaves + (run n C f R).leaves + (stubs n C f L + stubs n C f R)
      omega

/-- **Leaf count per root**: `L √L ≤ A/2`, i.e. `L ≤ (A/2)^(2/3)`. -/
theorem leaves_sqrt_bound (n C : ℕ) (fuel : ℕ) (N : Node) (hT : TreeMono n C fuel N)
    (hN : 0 < N.w ∧ 0 < N.h ∧ 0 < N.F.b1 ∧ 0 < N.F.b2) :
    ((run n C fuel N).leaves : ℝ) * Real.sqrt ((run n C fuel N).leaves : ℝ)
      ≤ (spanX N : ℝ) / 2 := by
  have h := leaf_count n C fuel N hT hN
  have hle : ((run n C fuel N).leaves : ℝ) ≤ ((leafNodes n C fuel N).length : ℝ) := by
    have := leafNodes_length n C fuel N
    exact_mod_cast (by omega : (run n C fuel N).leaves ≤ (leafNodes n C fuel N).length)
  have h0 : (0 : ℝ) ≤ ((run n C fuel N).leaves : ℝ) := Nat.cast_nonneg _
  have : ((run n C fuel N).leaves : ℝ) * Real.sqrt ((run n C fuel N).leaves : ℝ) ≤
      ((leafNodes n C fuel N).length : ℝ) * Real.sqrt ((leafNodes n C fuel N).length : ℝ) :=
    mul_le_mul hle (Real.sqrt_le_sqrt hle) (Real.sqrt_nonneg _) (Nat.cast_nonneg _)
  linarith

end Sladkey
end DirichletDivisor
