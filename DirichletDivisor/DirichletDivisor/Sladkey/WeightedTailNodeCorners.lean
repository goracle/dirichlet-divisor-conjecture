import DirichletDivisor.Sladkey.WeightedTailTerminal
import DirichletDivisor.Sladkey.WeightedTailTopLeftArith
import DirichletDivisor.Sladkey.WeightedTailBottomRightArith
import DirichletDivisor.Sladkey.WeightedTangentGeometry
import DirichletDivisor.Sladkey.SurvHexLoopRootSize

set_option linter.style.whitespace false

/-!
# WP2: node-level instantiation of the tail corner arithmetic

Closes WP2: `rootLoop_tail_weightedRunCertificate` and
`rootLoop_tail_weightedRun_eq_regionSpec` hold for every emitted tail root with no
corner hypotheses.

* strip bookkeeping (`tail_strip1_*`, `tail_strip2_*`),
* the shifted corners `H(2,h)`, `H(w,2)` of an emitted root,
* floor facts and `s ≤ X₂` for emitted roots,
* `rootLoop_tail_hVOutside` (top-left, from `tl_shifted_corner_outside`) and
  `rootLoop_tail_hUOutside` (bottom-right, from `br_shifted_corner_outside`).
-/

namespace DirichletDivisor
namespace Sladkey

/-! ### Strip bookkeeping -/

theorem tail_strip1_w (n : ℕ) (N : Node) : (strip1 n N).w = N.w := by
  unfold strip1
  split_ifs <;> rfl

theorem tail_strip1_h_fire (n : ℕ) (N : Node) (hfire : N.H N.w 1 ≤ (n : ℤ)) :
    (strip1 n N).h = N.h - 1 := by
  simp [strip1, hfire]

/-- Row strip leaves every `(u, top)` value of `H` unchanged. -/
theorem tail_strip1_topCol_H (n : ℕ) (N : Node) (u : ℕ) (hh : 1 ≤ N.h) :
    (strip1 n N).H u (strip1 n N).h = N.H u N.h := by
  unfold strip1
  split_ifs with hfire
  · simp only [Node.H, Node.tt, Node.ss]
    rw [Nat.cast_sub hh]
    push_cast
    ring
  · rfl

/-- When the row strip fires, row `v = 1` of the stripped node is row `v = 2` of the old one. -/
theorem tail_strip1_fire_H (n : ℕ) (N : Node) (hfire : N.H N.w 1 ≤ (n : ℤ)) (u : ℕ) :
    (strip1 n N).H u 1 = N.H u 2 := by
  unfold strip1
  rw [if_pos hfire]
  simp only [Node.H, Node.tt, Node.ss]
  push_cast
  ring

/-- When the column strip fires, column `u = 1` of the stripped node is column `u = 2`. -/
theorem tail_strip2_fire_topLeft_H (n : ℕ) (N1 : Node) (hfire : N1.H 1 N1.h ≤ (n : ℤ)) :
    (strip2 n N1).H 1 (strip2 n N1).h = N1.H 2 N1.h := by
  unfold strip2
  rw [if_pos hfire]
  simp only [Node.H, Node.tt, Node.ss]
  push_cast
  ring

/-- The right edge is unchanged by a column strip. -/
theorem tail_strip2_rightEdge_H (n : ℕ) (N : Node) (hw : 1 ≤ N.w) :
    (strip2 n N).H (strip2 n N).w 1 = N.H N.w 1 := by
  unfold strip2
  split_ifs with hfire
  · simp only [Node.H, Node.tt, Node.ss]
    rw [Nat.cast_sub (by omega : 1 ≤ N.w)]
    push_cast
    ring
  · rfl

theorem tail_postStrip_w_of_col (n : ℕ) (N : Node)
    (hcol : (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)) :
    (postStrip n N).w = N.w - 1 := by
  have h : (strip2 n (strip1 n N)).w = (strip1 n N).w - 1 := by
    simp [strip2, hcol]
  unfold postStrip
  rw [h, tail_strip1_w]

/-- A terminal step has non-empty pre-strip node and non-empty row-stripped node. -/
theorem tail_step_terminal_pre (n C : ℕ) (N : Node) (k : ℕ)
    (hstep : step n C N = .leaf .terminal k) :
    0 < N.w ∧ 0 < N.h ∧ 0 < (strip1 n N).h := by
  unfold step at hstep
  by_cases h0 : N.w = 0 ∨ N.h = 0
  · rw [if_pos h0] at hstep
    exact absurd hstep (by simp)
  · rw [if_neg h0] at hstep
    by_cases h1 : (strip1 n N).h = 0
    · rw [if_pos h1] at hstep
      exact absurd hstep (by simp)
    · exact ⟨Nat.pos_of_ne_zero (fun h => h0 (Or.inl h)),
        Nat.pos_of_ne_zero (fun h => h0 (Or.inr h)), Nat.pos_of_ne_zero h1⟩

/-! ### Shifted corners of an emitted root -/

/-- Post-column-strip top-left value `H(2, h)` of an emitted root. -/
theorem rootLoop_topLeft_H2
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)).H 2 (rootLoopH n s) =
      ((Nat.sqrt (n / (s + 1)) : ℤ) + 3) * ((rootLoopY5 n s : ℤ) - 2 * s) := by
  obtain ⟨_, hH⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  rw [mkRoot_H_xy, hH]
  simp only [rootLoopC1, rootLoopC2]
  push_cast
  ring

/-- Post-row-strip bottom-right value `H(w, 2)` of an emitted root. -/
theorem rootLoop_bottomRight_H2
    (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)).H (rootLoopW n s) 2 =
      ((rootLoopX2 n s : ℤ) - 2) * ((rootLoopY2 n s : ℤ) + 2 * ((s : ℤ) + 1)) := by
  obtain ⟨hW, _⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  rw [mkRoot_H_xy, hW]
  simp only [rootLoopC1, rootLoopC2]
  push_cast
  ring

/-! ### Floor facts and `s ≤ X₂` -/

theorem tail_floor_lo (n s : ℕ) (hs : 0 < s) :
    s * (Nat.sqrt (n / s) * Nat.sqrt (n / s)) ≤ n := by
  have hroot : Nat.sqrt (n / s) * Nat.sqrt (n / s) ≤ n / s := Nat.sqrt_le _
  have h := (Nat.le_div_iff_mul_le hs).1 hroot
  nlinarith [h]

theorem tail_floor_hi (n s : ℕ) (hs : 0 < s) :
    n < s * ((Nat.sqrt (n / s) + 1) * (Nat.sqrt (n / s) + 1)) := by
  have hdiv : n / s < (Nat.sqrt (n / s) + 1) * (Nat.sqrt (n / s) + 1) :=
    Nat.lt_succ_sqrt _
  have hsucc : n < s * (n / s + 1) := Nat.lt_mul_div_succ n hs
  have hquot := Nat.succ_le_of_lt hdiv
  have hmul : s * (n / s + 1) ≤ s * ((Nat.sqrt (n / s) + 1) * (Nat.sqrt (n / s) + 1)) :=
    Nat.mul_le_mul_left s hquot
  exact hsucc.trans_le hmul

/-- For an emitted root, `s + 1 < ⌊√(n/(s+1))⌋`: the loop cutoff `X ≥ (2n)^(1/3)` forces it. -/
theorem rootLoop_tail_s_lt_k (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    s + 1 < Nat.sqrt (n / (s + 1)) := by
  have hn9 : 9 ≤ n := by omega
  have hpass := rootLoop_candidate_emitted n (rootLoopXMin n) s hn9 hs hsR
  have hxmin : rootLoopXMin n = ceilCubeRoot (2 * n) :=
    rootLoopXMin_eq_ceilCubeRoot n hn16
  have hceil : ceilCubeRoot (2 * n) < Nat.sqrt (n / (s + 1)) := by
    rw [← hxmin]
    exact hpass.1
  have hcube : 2 * n ≤ ceilCubeRoot (2 * n) ^ 3 := ceilCubeRoot_spec _
  have hlo : (s + 1) * (Nat.sqrt (n / (s + 1)) * Nat.sqrt (n / (s + 1))) ≤ n :=
    tail_floor_lo n (s + 1) (by omega)
  by_contra hcon
  have hk : Nat.sqrt (n / (s + 1)) ≤ s + 1 := Nat.le_of_not_lt hcon
  have hm3 : ceilCubeRoot (2 * n) ^ 3 < Nat.sqrt (n / (s + 1)) ^ 3 :=
    Nat.pow_lt_pow_left hceil (by norm_num)
  have h1 : Nat.sqrt (n / (s + 1)) * (Nat.sqrt (n / (s + 1)) * Nat.sqrt (n / (s + 1))) ≤
      (s + 1) * (Nat.sqrt (n / (s + 1)) * Nat.sqrt (n / (s + 1))) :=
    Nat.mul_le_mul_right _ hk
  nlinarith [h1, hlo, hcube, hm3]

theorem rootLoop_tail_s_le_x2 (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    s ≤ rootLoopX2 n s := by
  have h1 := rootLoop_tail_s_lt_k n s hn16 hs hsR
  have h2 := rootLoop_x5_le_x2_of_emitted n s hn16 hs hsR
  unfold rootLoopX2
  omega

/-- All integer floor facts consumed by `tl_shifted_corner_outside` and
`br_shifted_corner_outside`, instantiated at an emitted root. -/
theorem rootLoop_tail_floor_facts (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (((Nat.sqrt (n / (s + 1)) : ℤ) + 1) * (rootLoopY5 n s : ℤ) ≤ n) ∧
    ((n : ℤ) < ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) * ((rootLoopY5 n s : ℤ) + 1)) ∧
    ((rootLoopX2 n s : ℤ) * (rootLoopY2 n s : ℤ) ≤ n) ∧
    ((n : ℤ) < (rootLoopX2 n s : ℤ) * ((rootLoopY2 n s : ℤ) + 1)) ∧
    ((s : ℤ) * (rootLoopX2 n s : ℤ) ^ 2 ≤ n) ∧
    ((n : ℤ) < (s : ℤ) * ((rootLoopX2 n s : ℤ) + 1) ^ 2) ∧
    (((s : ℤ) + 1) * (((Nat.sqrt (n / (s + 1)) : ℤ) + 1) - 1) ^ 2 ≤ n) ∧
    ((n : ℤ) < ((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) ^ 2) ∧
    ((s : ℤ) ≤ (rootLoopX2 n s : ℤ)) := by
  have hx5x2 := rootLoop_x5_le_x2_of_emitted n s hn16 hs hsR
  have hsb : s ≤ rootLoopX2 n s := rootLoop_tail_s_le_x2 n s hn16 hs hsR
  have hx5pos : 0 < Nat.sqrt (n / (s + 1)) + 1 := Nat.succ_pos _
  have hx2pos : 0 < rootLoopX2 n s := lt_of_lt_of_le hx5pos hx5x2
  have e2 : rootLoopY5 n s * (Nat.sqrt (n / (s + 1)) + 1) ≤ n :=
    Nat.div_mul_le_self n _
  have e3 : n < (Nat.sqrt (n / (s + 1)) + 1) * (rootLoopY5 n s + 1) :=
    Nat.lt_mul_div_succ n hx5pos
  have e4 : rootLoopY2 n s * rootLoopX2 n s ≤ n := Nat.div_mul_le_self n _
  have e5 : n < rootLoopX2 n s * (rootLoopY2 n s + 1) :=
    Nat.lt_mul_div_succ n hx2pos
  have e6 : s * (rootLoopX2 n s * rootLoopX2 n s) ≤ n :=
    tail_floor_lo n s (by omega)
  have e7 : n < s * ((rootLoopX2 n s + 1) * (rootLoopX2 n s + 1)) :=
    tail_floor_hi n s (by omega)
  have e8 : (s + 1) * (Nat.sqrt (n / (s + 1)) * Nat.sqrt (n / (s + 1))) ≤ n :=
    tail_floor_lo n (s + 1) (by omega)
  have e9 : n < (s + 1) * ((Nat.sqrt (n / (s + 1)) + 1) * (Nat.sqrt (n / (s + 1)) + 1)) :=
    tail_floor_hi n (s + 1) (by omega)
  have z2 : ((rootLoopY5 n s : ℤ)) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) ≤ n := by
    exact_mod_cast e2
  have z3 : (n : ℤ) < ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) * ((rootLoopY5 n s : ℤ) + 1) := by
    exact_mod_cast e3
  have z4 : (rootLoopY2 n s : ℤ) * (rootLoopX2 n s : ℤ) ≤ n := by exact_mod_cast e4
  have z5 : (n : ℤ) < (rootLoopX2 n s : ℤ) * ((rootLoopY2 n s : ℤ) + 1) := by
    exact_mod_cast e5
  have z6 : (s : ℤ) * ((rootLoopX2 n s : ℤ) * (rootLoopX2 n s : ℤ)) ≤ n := by
    exact_mod_cast e6
  have z7 : (n : ℤ) < (s : ℤ) * (((rootLoopX2 n s : ℤ) + 1) * ((rootLoopX2 n s : ℤ) + 1)) := by
    exact_mod_cast e7
  have z8 : ((s : ℤ) + 1) *
      ((Nat.sqrt (n / (s + 1)) : ℤ) * (Nat.sqrt (n / (s + 1)) : ℤ)) ≤ n := by
    exact_mod_cast e8
  have z9 : (n : ℤ) < ((s : ℤ) + 1) *
      (((Nat.sqrt (n / (s + 1)) : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) := by
    exact_mod_cast e9
  refine ⟨by linarith, z3, by linarith, z5, by nlinarith [z6], by nlinarith [z7],
    by nlinarith [z8], by nlinarith [z9], by exact_mod_cast hsb⟩

/-! ### The two corner exclusions -/

/-- Top-left outside corner, needed only at terminal steps. -/
theorem rootLoop_tail_hVOutside (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (∃ k, step n 10 (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .leaf .terminal k) →
    (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).w ≤ 10 →
    (n : ℤ) <
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H 1
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).h := by
  rintro ⟨k, hk⟩ _
  set N : Node := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s) with hN
  obtain ⟨hNw, hNh, hS1h⟩ := tail_step_terminal_pre n 10 N k hk
  obtain ⟨hpw, _⟩ := postStrip_pos_of_step_terminal n 10 N k hk
  by_cases hcol : (strip1 n N).H 1 (strip1 n N).h ≤ (n : ℤ)
  swap
  · exact weightedPostStrip_topOutside_of_noColumnStrip n N hcol
  obtain ⟨F2, F3, F4, F5, F6, F7, F8, F9, F10⟩ :=
    rootLoop_tail_floor_facts n s hn16 hs hsR
  obtain ⟨hW, hH⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  have hNh' : 0 < rootLoopH n s := hNh
  have hNw' : 0 < rootLoopW n s := hNw
  have hpwEq := tail_postStrip_w_of_col n N hcol
  have hw2 : 2 ≤ rootLoopW n s := by
    have h2 : 2 ≤ N.w := by omega
    exact h2
  have hHpos : (1 : ℤ) ≤ (rootLoopH n s : ℤ) := by omega
  have hWge : (2 : ℤ) ≤ (rootLoopW n s : ℤ) := by omega
  have hBR : N.H (rootLoopW n s) 1 =
      ((rootLoopX2 n s : ℤ) - 1) * ((rootLoopY2 n s : ℤ) + s + 1) :=
    rootLoop_bottomRight_H n s hn16 hs hsR
  have hTL2 : N.H 2 (rootLoopH n s) =
      ((Nat.sqrt (n / (s + 1)) : ℤ) + 3) * ((rootLoopY5 n s : ℤ) - 2 * s) :=
    rootLoop_topLeft_H2 n s hn16 hs hsR
  have hrow : (rootLoopY5 n s : ℤ) = (rootLoopY2 n s : ℤ) +
        (s : ℤ) * ((rootLoopX2 n s : ℤ) - ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)) + 1 →
      (n : ℤ) < ((rootLoopX2 n s : ℤ) - 1) * ((rootLoopY2 n s : ℤ) + (s : ℤ) + 1) := by
    intro hY
    have hh1 : (rootLoopH n s : ℤ) = 1 := by linarith
    have hh1' : rootLoopH n s = 1 := by exact_mod_cast hh1
    by_contra hno
    have hfire : N.H N.w 1 ≤ (n : ℤ) := by
      show N.H (rootLoopW n s) 1 ≤ (n : ℤ)
      rw [hBR]
      exact not_lt.mp hno
    have hh' := tail_strip1_h_fire n N hfire
    have hNh1 : N.h = 1 := hh1'
    omega
  have key := tl_shifted_corner_outside (n : ℤ) ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)
    (rootLoopX2 n s : ℤ) (rootLoopY2 n s : ℤ) (rootLoopY5 n s : ℤ) (s : ℤ)
    (by exact_mod_cast hs) (by positivity) F2 F3 F5 F6 F8
    (by linarith) (by linarith) hrow
  have hpost : (postStrip n N).H 1 (postStrip n N).h = (strip1 n N).H 2 (strip1 n N).h :=
    tail_strip2_fire_topLeft_H n (strip1 n N) hcol
  have hs1 : (strip1 n N).H 2 (strip1 n N).h = N.H 2 N.h :=
    tail_strip1_topCol_H n N 2 hNh
  have hTL2' : N.H 2 N.h =
      ((Nat.sqrt (n / (s + 1)) : ℤ) + 3) * ((rootLoopY5 n s : ℤ) - 2 * s) := hTL2
  rw [hpost, hs1, hTL2']
  nlinarith [key]

/-- Bottom-right outside corner, needed only at terminal steps. -/
theorem rootLoop_tail_hUOutside (n s : ℕ) (hn16 : 16 ≤ n) (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n)) :
    (∃ k, step n 10 (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) = .leaf .terminal k) →
    10 <
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).w →
    (n : ℤ) <
      (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).H
        (postStrip n (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s))).w 1 := by
  rintro ⟨k, hk⟩ _
  set N : Node := mkRoot s (rootLoopW n s) (rootLoopH n s)
    (rootLoopC1 n s) (rootLoopC2 n s) with hN
  obtain ⟨hNw, hNh, hS1h⟩ := tail_step_terminal_pre n 10 N k hk
  by_cases hrowfire : N.H N.w 1 ≤ (n : ℤ)
  swap
  · exact weightedPostStrip_rightOutside_of_noRowStrip n N hNw hrowfire
  obtain ⟨F2, F3, F4, F5, F6, F7, F8, F9, F10⟩ :=
    rootLoop_tail_floor_facts n s hn16 hs hsR
  obtain ⟨hW, hH⟩ := rootLoopSignedDimensions_of_emitted n s hn16 hs hsR
  have hNw' : 0 < rootLoopW n s := hNw
  have hh' := tail_strip1_h_fire n N hrowfire
  have hNh2 : 2 ≤ N.h := by omega
  have hNh2' : 2 ≤ rootLoopH n s := hNh2
  have hHge : (2 : ℤ) ≤ (rootLoopH n s : ℤ) := by omega
  have hWge : (1 : ℤ) ≤ (rootLoopW n s : ℤ) := by omega
  have hw1 : 1 ≤ (strip1 n N).w := by
    rw [tail_strip1_w]
    exact hNw
  have hedge : (postStrip n N).H (postStrip n N).w 1 =
      (strip1 n N).H (strip1 n N).w 1 :=
    tail_strip2_rightEdge_H n (strip1 n N) hw1
  have hs1 : (strip1 n N).H (strip1 n N).w 1 = N.H N.w 2 := by
    rw [tail_strip1_w]
    exact tail_strip1_fire_H n N hrowfire N.w
  have hBR2 : N.H (rootLoopW n s) 2 =
      ((rootLoopX2 n s : ℤ) - 2) * ((rootLoopY2 n s : ℤ) + 2 * ((s : ℤ) + 1)) :=
    rootLoop_bottomRight_H2 n s hn16 hs hsR
  have hBR2' : N.H N.w 2 =
      ((rootLoopX2 n s : ℤ) - 2) * ((rootLoopY2 n s : ℤ) + 2 * ((s : ℤ) + 1)) := hBR2
  have key := br_shifted_corner_outside (n : ℤ) ((Nat.sqrt (n / (s + 1)) : ℤ) + 1)
    (rootLoopX2 n s : ℤ) (rootLoopY2 n s : ℤ) (rootLoopY5 n s : ℤ) (s : ℤ)
    (by exact_mod_cast hs) (by positivity) F10 F2 F4 F5 F7 F9
    (by linarith) (by linarith)
  rw [hedge, hs1, hBR2']
  nlinarith [key]

/-! ### WP2 deliverable -/

/-- **WP2.** Every emitted tail root has a weighted run certificate; no corner hypotheses. -/
theorem rootLoop_tail_weightedRunCertificate
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1)
    (hw : 0 < rootLoopW n s) (hh : 0 < rootLoopH n s) :
    WeightedRunCertificate n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hn16 : 16 ≤ n := by
    have hcube : (132 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht132 3
    have hnR : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hcube]
    exact_mod_cast hnR
  exact rootLoop_tail_weightedRunCertificate_of_terminalCorners
    n s t hn ht ht132 hs hsR hsTail hw hh
    (rootLoop_tail_hVOutside n s hn16 hs hsR)
    (rootLoop_tail_hUOutside n s hn16 hs hsR)

/-- **WP2 exactness.** -/
theorem rootLoop_tail_weightedRun_eq_regionSpec
    (n s : ℕ) (t : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t) (ht132 : 132 ≤ t)
    (hs : 1 ≤ s)
    (hsR : s ≤ rootLoopLastRoot n (rootLoopXMin n))
    (hsTail : t / 11 < (s : ℝ) + 1) :
    weightedRun n 10 (Nat.sqrt n)
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) =
      Node.weightedRegionSpec n
        (mkRoot s (rootLoopW n s) (rootLoopH n s)
          (rootLoopC1 n s) (rootLoopC2 n s)) := by
  have hn16 : 16 ≤ n := by
    have hcube : (132 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht132 3
    have hnR : (16 : ℝ) ≤ (n : ℝ) := by
      rw [hn]
      nlinarith [hcube]
    exact_mod_cast hnR
  exact rootLoop_tail_weightedRun_eq_regionSpec_of_terminalCorners
    n s t hn ht ht132 hs hsR hsTail
    (rootLoop_tail_hVOutside n s hn16 hs hsR)
    (rootLoop_tail_hUOutside n s hn16 hs hsR)

end Sladkey
end DirichletDivisor
