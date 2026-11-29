import DirichletDivisor.Sladkey.HWH

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the offset invariant, and `TreeArith` from `TreeHq`

**Offset invariant** (research note, Lemma 3): at every reachable region
`(c₁ + 1)² > 4 p n` and `(c₂ + 1)² > 4 q n`   (i.e. `c₁ + 1 > 2√(pn)`, `c₂ + 1 > 2√(qn)`).

* roots: AM–GM on `c = a x + ⌊n/x⌋` (`amgm_nat`, `offInv_mkRoot`);
* strips only increase `c₁`, `c₂`;
* children: `c₂' = t + ⌊(K t − √(t² − 4pn))/(2p)⌋` (left) and `c₁' = (t+1) + ⌊…⌋` (right), and
  `t + (K t − √(t²−4pn))/(2p) ≥ 2√(nD)` by the real inequality `off_real`
  (`D(…)` form: `(D s − √(nD))² ≥ 0`), which gives `(c' + 1)² > 4 D n`.

Consequence: at a branch (`t = u₄ + c₁ ≥ c₁ + 1`), `4 p n ≤ t²` ("radicals real") is **proved**.
Only the second inequality `HqAt : q (t+1)² ≤ n K²` stays a hypothesis (`TreeHq`).
-/

namespace DirichletDivisor
namespace Sladkey

theorem off_real (p q K D n t z : ℝ) (hp : 0 < p) (hK0 : 0 ≤ K) (hK2 : K ^ 2 = 4 * p * q + 1)
    (hD : D = p + q + K) (hDpos : 0 < D) (hn : 0 ≤ n) (ht : 0 ≤ t) (hdisc : 4 * p * n ≤ t ^ 2)
    (hz : K * t < (z + 1) * (2 * p) + Real.sqrt (t ^ 2 - 4 * p * n)) :
    4 * D * n < (t + z + 1) ^ 2 := by
  set s := Real.sqrt (t ^ 2 - 4 * p * n) with hs
  have hs0 : 0 ≤ s := Real.sqrt_nonneg _
  have hs2 : s ^ 2 = t ^ 2 - 4 * p * n := Real.sq_sqrt (by linarith)
  set r := Real.sqrt (n * D) with hr
  have hr0 : 0 ≤ r := Real.sqrt_nonneg _
  have hr2 : r ^ 2 = n * D := Real.sq_sqrt (mul_nonneg hn hDpos.le)
  have hT : (K + 2 * p) ^ 2 = 4 * p * D + 1 := by rw [hD]; nlinarith [hK2]
  have h5 : 0 ≤ D * s ^ 2 - 2 * r * s + n := by
    have e : D * (D * s ^ 2 - 2 * r * s + n) = (D * s - r) ^ 2 := by
      linear_combination (-1 : ℝ) * hr2
    by_contra hneg
    push_neg at hneg
    have := mul_neg_of_pos_of_neg hDpos hneg
    nlinarith [sq_nonneg (D * s - r)]
  have hY : 4 * p * r + s ≤ t * (K + 2 * p) := by
    by_contra hlt
    push_neg at hlt
    have h0 : 0 ≤ t * (K + 2 * p) := mul_nonneg ht (by linarith)
    have hsq := mul_self_lt_mul_self h0 hlt
    have ht2 : t ^ 2 = s ^ 2 + 4 * p * n := by linarith
    have hL : (t * (K + 2 * p)) * (t * (K + 2 * p)) = (s ^ 2 + 4 * p * n) * (4 * p * D + 1) := by
      have : (t * (K + 2 * p)) * (t * (K + 2 * p)) = t ^ 2 * (K + 2 * p) ^ 2 := by ring
      rw [this, hT, ht2]
    have hpr : p ^ 2 * r ^ 2 = p ^ 2 * (n * D) := by rw [hr2]
    nlinarith [hsq, hL, mul_nonneg hp.le h5, hpr]
  have hz' : 4 * p * r < 2 * p * (t + z + 1) := by nlinarith [hz, hY]
  have h2r : 2 * r < t + z + 1 := by
    by_contra h
    push_neg at h
    nlinarith [mul_le_mul_of_nonneg_left h hp.le]
  have := mul_self_lt_mul_self (by linarith : 0 ≤ 2 * r) h2r
  nlinarith [hr2, this]

/-- The offset invariant. -/
def OffInv (n : ℕ) (N : Node) : Prop :=
  4 * N.F.p * n < (N.c1 + 1) ^ 2 ∧ 4 * N.F.q * n < (N.c2 + 1) ^ 2

theorem strip1_inv (n : ℕ) (N : Node) (h : OffInv n N) : OffInv n (strip1 n N) := by
  unfold strip1
  split_ifs
  · obtain ⟨h1, h2⟩ := h
    refine ⟨h1, lt_of_lt_of_le h2 ?_⟩
    show (N.c2 + 1) ^ 2 ≤ (N.c2 + 1 + 1) ^ 2
    exact Nat.pow_le_pow_left (by omega) 2
  · exact h

theorem strip2_inv (n : ℕ) (N : Node) (h : OffInv n N) : OffInv n (strip2 n N) := by
  unfold strip2
  split_ifs
  · obtain ⟨h1, h2⟩ := h
    refine ⟨lt_of_lt_of_le h1 ?_, h2⟩
    show (N.c1 + 1) ^ 2 ≤ (N.c1 + 1 + 1) ^ 2
    exact Nat.pow_le_pow_left (by omega) 2
  · exact h

theorem postStrip_inv (n : ℕ) (N : Node) (h : OffInv n N) : OffInv n (postStrip n N) :=
  strip2_inv n _ (strip1_inv n N h)

theorem child_inv_core (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v4 v5 : ℕ) (hu1 : 1 ≤ u4)
    (hv4 : (v4 : ℤ) = N2.Vfloor n u4) (hv5 : (v5 : ℤ) = N2.Vfloor n (u4 + 1)) :
    OffInv n (N2.child1 u4 (u4 + v4)) ∧ OffInv n (N2.child2 (u4 + 1 + v5) v5) := by
  obtain ⟨hI1, hI2⟩ := hI
  have hDe : N2.F.D = N2.F.p + N2.F.q + N2.F.K := N2.F.D_eq
  have hK2 : N2.F.K ^ 2 = 4 * N2.F.p * N2.F.q + 1 := N2.F.K_sq
  have hKpos : 0 < N2.F.K := farey_K_pos N2.F
  have hDpos : 0 < N2.F.D := by rw [hDe]; omega
  have ht1 : 4 * N2.F.p * n < (u4 + N2.c1) ^ 2 :=
    lt_of_lt_of_le hI1 (Nat.pow_le_pow_left (by omega) 2)
  have ht2 : 4 * N2.F.p * n < (u4 + 1 + N2.c1) ^ 2 :=
    lt_of_lt_of_le ht1 (Nat.pow_le_pow_left (by omega) 2)
  have hd0 : (0 : ℤ) ≤ ((u4 : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n := by
    have : (4 * N2.F.p * n : ℤ) < (((u4 + N2.c1 : ℕ)) : ℤ) ^ 2 := by exact_mod_cast ht1
    push_cast at this
    linarith
  have hd1 : (0 : ℤ) ≤ (((u4 : ℤ) + 1) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n := by
    have : (4 * N2.F.p * n : ℤ) < (((u4 + 1 + N2.c1 : ℕ)) : ℤ) ^ 2 := by exact_mod_cast ht2
    push_cast at this
    linarith
  have hpz : (0 : ℤ) < (N2.F.p : ℤ) := by exact_mod_cast hp
  have hden : (0 : ℤ) < 2 * (N2.F.p : ℤ) := by linarith
  have s0 := floorLinSqrt_spec ((N2.F.K : ℤ) * ((u4 : ℤ) + N2.c1))
    (((u4 : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) hd0 hden
  have s1 := floorLinSqrt_spec ((N2.F.K : ℤ) * (((u4 : ℤ) + 1) + N2.c1))
    ((((u4 : ℤ) + 1) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) hd1 hden
  simp only [Node.Vfloor, Node.tt] at hv4
  simp only [Node.Vfloor, Node.tt, Nat.cast_add, Nat.cast_one] at hv5
  have e0 : floorLinSqrt ((N2.F.K : ℤ) * ((u4 : ℤ) + N2.c1))
      (((u4 : ℤ) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) =
      (v4 : ℤ) + N2.c2 := by linarith [hv4]
  have e1 : floorLinSqrt ((N2.F.K : ℤ) * (((u4 : ℤ) + 1) + N2.c1))
      ((((u4 : ℤ) + 1) + N2.c1) ^ 2 - 4 * (N2.F.p : ℤ) * n) (2 * (N2.F.p : ℤ)) =
      (v5 : ℤ) + N2.c2 := by linarith [hv5]
  rw [e0] at s0
  rw [e1] at s1
  push_cast at s0 s1
  have hK2R : (N2.F.K : ℝ) ^ 2 = 4 * (N2.F.p : ℝ) * (N2.F.q : ℝ) + 1 := by exact_mod_cast hK2
  have hDR : (N2.F.D : ℝ) = (N2.F.p : ℝ) + (N2.F.q : ℝ) + (N2.F.K : ℝ) := by exact_mod_cast hDe
  have hDposR : (0 : ℝ) < (N2.F.D : ℝ) := by exact_mod_cast hDpos
  have hpR : (0 : ℝ) < (N2.F.p : ℝ) := by exact_mod_cast hp
  have hK0R : (0 : ℝ) ≤ (N2.F.K : ℝ) := Nat.cast_nonneg _
  have ht1R : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ ((u4 : ℝ) + (N2.c1 : ℝ)) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((u4 + N2.c1 : ℕ)) : ℝ) ^ 2 := by exact_mod_cast ht1
    push_cast at this
    linarith
  have ht2R : 4 * (N2.F.p : ℝ) * (n : ℝ) ≤ (((u4 : ℝ) + 1) + (N2.c1 : ℝ)) ^ 2 := by
    have : (4 * (N2.F.p : ℝ) * (n : ℝ)) < (((u4 + 1 + N2.c1 : ℕ)) : ℝ) ^ 2 := by
      exact_mod_cast ht2
    push_cast at this
    linarith
  have o1 := off_real (N2.F.p : ℝ) (N2.F.q : ℝ) (N2.F.K : ℝ) (N2.F.D : ℝ) (n : ℝ)
    ((u4 : ℝ) + (N2.c1 : ℝ)) ((v4 : ℝ) + (N2.c2 : ℝ)) hpR hK0R hK2R hDR hDposR (Nat.cast_nonneg _)
    (by positivity) ht1R s0.2
  have o2 := off_real (N2.F.p : ℝ) (N2.F.q : ℝ) (N2.F.K : ℝ) (N2.F.D : ℝ) (n : ℝ)
    (((u4 : ℝ) + 1) + (N2.c1 : ℝ)) ((v5 : ℝ) + (N2.c2 : ℝ)) hpR hK0R hK2R hDR hDposR
    (Nat.cast_nonneg _) (by positivity) ht2R s1.2
  have c1R : (4 * (N2.F.D : ℝ) * (n : ℝ)) <
      ((N2.c1 : ℝ) + (N2.c2 : ℝ) + ((u4 : ℝ) + (v4 : ℝ)) + 1) ^ 2 := by nlinarith [o1]
  have c2R : (4 * (N2.F.D : ℝ) * (n : ℝ)) <
      ((N2.c1 : ℝ) + (N2.c2 : ℝ) + ((u4 : ℝ) + 1 + (v5 : ℝ)) + 1) ^ 2 := by nlinarith [o2]
  have c1N : 4 * N2.F.D * n < (N2.c1 + N2.c2 + (u4 + v4) + 1) ^ 2 := by exact_mod_cast c1R
  have c2N : 4 * N2.F.D * n < (N2.c1 + N2.c2 + (u4 + 1 + v5) + 1) ^ 2 := by exact_mod_cast c2R
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · exact hI1
  · show 4 * N2.F.leftChild.q * n < (N2.c1 + N2.c2 + (u4 + v4) + 1) ^ 2
    rw [Farey.leftChild_q]; exact c1N
  · show 4 * N2.F.rightChild.p * n < (N2.c1 + N2.c2 + (u4 + 1 + v5) + 1) ^ 2
    rw [Farey.rightChild_p]; exact c2N
  · exact hI2

theorem stepCore_branch_inv (n C : ℕ) (N2 L R : Node) (w : ℕ)
    (h : stepCore n C N2 = .branch w L R) (hI : OffInv n N2) (hp : 0 < N2.F.p) :
    OffInv n L ∧ OffInv n R := by
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  cases h
  refine child_inv_core n N2 hI hp _ _ _ ?_ ?_ ?_
  · omega
  · omega
  · omega

theorem step_branch_inv (n C : ℕ) (N L R : Node) (w : ℕ)
    (h : step n C N = .branch w L R) (hI : OffInv n N) (hp : 0 < N.F.p) :
    OffInv n L ∧ OffInv n R := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  have hp2 : 0 < (postStrip n N).F.p := by rw [postStrip_F]; exact hp
  exact stepCore_branch_inv n C _ L R w h (postStrip_inv n N hI) hp2

theorem step_branch_c1_lt (n C : ℕ) (N L R : Node) (w : ℕ) (h : step n C N = .branch w L R) :
    (postStrip n N).c1 + 1 ≤ (postStrip n N).u4Raw n := by
  unfold step at h
  split_ifs at h <;> first | (cases h; done) | skip
  unfold stepCore at h
  dsimp only at h
  split_ifs at h <;> first | (cases h; done) | skip
  omega

theorem arith_hD (n : ℕ) (N2 : Node) (hI : OffInv n N2) (hlt : N2.c1 + 1 ≤ N2.u4Raw n) :
    4 * (N2.F.p : ℤ) * (n : ℤ) ≤ ((u4of n N2 : ℤ) + (N2.c1 : ℤ)) ^ 2 := by
  have h0 : (0 : ℤ) ≤ ((N2.u4Raw n : ℕ) : ℤ) - (N2.c1 : ℤ) := by
    have : (N2.c1 : ℤ) ≤ ((N2.u4Raw n : ℕ) : ℤ) := by exact_mod_cast (by omega : N2.c1 ≤ N2.u4Raw n)
    linarith
  have hu : ((u4of n N2 : ℕ) : ℤ) + (N2.c1 : ℤ) = ((N2.u4Raw n : ℕ) : ℤ) := by
    unfold u4of
    rw [Int.toNat_of_nonneg h0]
    ring
  rw [hu]
  have h1 : 4 * N2.F.p * n < (N2.u4Raw n) ^ 2 :=
    lt_of_lt_of_le hI.1 (Nat.pow_le_pow_left hlt 2)
  have : (4 * N2.F.p * n : ℤ) < (((N2.u4Raw n : ℕ)) : ℤ) ^ 2 := by exact_mod_cast h1
  linarith

/-- The remaining (cited) inequality at a post-strip branch node: the branch is still decreasing
at `t + 1`. -/
def HqAt (n : ℕ) (N2 : Node) : Prop :=
  (N2.F.q : ℤ) * (((u4of n N2 : ℤ) + (N2.c1 : ℤ)) + 1) ^ 2 ≤ (n : ℤ) * (N2.F.K : ℤ) ^ 2

def TreeHq (n C : ℕ) : ℕ → Node → Prop
  | 0, _ => True
  | fuel + 1, N =>
    match step n C N with
    | .leaf _ _ => True
    | .branch _ L R => HqAt n (postStrip n N) ∧ TreeHq n C fuel L ∧ TreeHq n C fuel R

theorem treeArith_of_treeHq (n C : ℕ) : ∀ (fuel : ℕ) (N : Node),
    OffInv n N → PosNode N → TreeHq n C fuel N → TreeArith n C fuel N := by
  intro fuel
  induction fuel with
  | zero => intro N _ _ _; trivial
  | succ f ih =>
    intro N hI hP hT
    rcases hs : step n C N with ⟨k, w⟩ | ⟨w, L, R⟩
    · simp only [TreeArith, hs]
    · simp only [TreeHq, hs] at hT
      obtain ⟨hq, hL, hR⟩ := hT
      simp only [TreeArith, hs]
      have hp : 0 < N.F.p := Nat.mul_pos (farey_a1_pos N.F) hP.2.2.1
      obtain ⟨hIL, hIR⟩ := step_branch_inv n C N L R w hs hI hp
      obtain ⟨hPL, hPR⟩ := posNode_children n C N L R w hs hP
      refine ⟨⟨?_, arith_hD n _ (postStrip_inv n N hI) (step_branch_c1_lt n C N L R w hs), hq⟩,
        ih L hIL hPL hL, ih R hIR hPR hR⟩
      rw [postStrip_F]; exact hP.2.2.1

theorem amgm_nat (a x y n : ℕ) (ha : 0 < a) (hx : 0 < x) (hy : y = n / x) :
    4 * a * n < (a * x + y + 1) ^ 2 := by
  have h1 : n < x * (y + 1) := by rw [hy]; exact Nat.lt_mul_div_succ n hx
  have h1z : (n : ℤ) < (x : ℤ) * ((y : ℤ) + 1) := by exact_mod_cast h1
  have haz : (0 : ℤ) < (a : ℤ) := by exact_mod_cast ha
  have : (4 * a * n : ℤ) < ((a * x + y + 1 : ℕ) : ℤ) ^ 2 := by
    push_cast
    nlinarith [sq_nonneg ((a : ℤ) * x - ((y : ℤ) + 1)), mul_pos haz (sub_pos.mpr h1z)]
  exact_mod_cast this

theorem offInv_mkRoot (n s w h c1 c2 x y x' y' : ℕ) (hs : 1 ≤ s)
    (hx' : 0 < x') (hy' : y' = n / x') (hc1 : c1 = (s + 1) * x' + y')
    (hx : 0 < x) (hy : y = n / x) (hc2 : c2 = s * x + y) :
    OffInv n (mkRoot s w h c1 c2) := by
  refine ⟨?_, ?_⟩
  · show 4 * ((s + 1) * 1) * n < (c1 + 1) ^ 2
    have := amgm_nat (s + 1) x' y' n (by omega) hx' hy'
    rw [hc1]; simpa using this
  · show 4 * (s * 1) * n < (c2 + 1) ^ 2
    have := amgm_nat s x y n (by omega) hx hy
    rw [hc2]; simpa using this

/-- **Total work upper bound**: the radicals-real inequality and `hWH` are proved; the cited inputs
are `TreeHq` (branch still decreasing at `t+1`) and the fallback bound. -/
theorem total_work_upper_final_off (n C F : ℕ) (hC : 1 ≤ C) (hF : Nat.sqrt n ≤ F) (hF1 : 1 ≤ F)
    (W H C1 C2 X2 Y2 Y5 : ℕ → ℕ) (rs0 : Finset ℕ) (R : ℕ) (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ) (hn : (n : ℝ) = t ^ 3) (hn0 : 0 < n) (ht : 0 < t)
    (hR0 : 0 < R) (hRt : (R : ℝ) ≤ c' * t)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0, Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0, C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (W s : ℤ) = ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (H s : ℤ) = (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
      ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (hT : ∀ s ∈ rs0, 0 < W s → 0 < H s →
      TreeHq n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)))
    (Ub : ℝ)
    (hfb : (∑ s ∈ rs0.filter (fun s => 0 < W s ∧ 0 < H s),
      (runFb n C F (mkRoot s (W s) (H s) (C1 s) (C2 s)) : ℝ)) ≤ Ub) :
    (∑ s ∈ rs0, ((run n C F (mkRoot s (W s) (H s) (C1 s) (C2 s))).work : ℝ)) ≤
      2 * (1 + (C : ℝ)) * ((1 / 2 : ℝ) * t * (1 + (Real.log c' + Real.log n / 3))) + Ub := by
  refine total_work_upper_final' n C F hC hF hF1 W H C1 C2 rs0 R hrs t c' hn hn0 ht hR0 hRt
    (fun s hs => hWH_of_top n s (W s) (H s) (X2 s) (Y2 s) (Y5 s) (hX2 s hs) (hW s hs) (hH s hs))
    ?_ Ub hfb
  intro s hs hw hh
  have hs1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs)).1
  exact treeArith_of_treeHq n C F _
    (offInv_mkRoot n s (W s) (H s) (C1 s) (C2 s) (X2 s) (Y2 s) _ (Y5 s) hs1
      (Nat.succ_pos _) (hY5 s hs) (hC1 s hs) (hX2pos s hs) (hY2 s hs) (hC2 s hs))
    (posNode_mkRoot s (W s) (H s) (C1 s) (C2 s) hw hh) (hT s hs hw hh)

end Sladkey
end DirichletDivisor
