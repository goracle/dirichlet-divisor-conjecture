import DirichletDivisor.Sladkey.RightLineageGwRoot
import DirichletDivisor.Sladkey.SpanLaw

set_option linter.style.whitespace false

/-!
# Sladkey: the box hypothesis of the right-lineage theorems is discharged  (Theorem 11 step)

`leftStart_lineage_gw_le` / `rootStart_lineage_gw_le` assume `BoxAt n (postStrip n (N j))` for every
`j < M`.  That is `g_w ≤ 0` at the *earlier* nodes of the same lineage, so it follows by induction
on the length of the run.

* `boxAt_of_gw`         : `g_w ≤ 0` ⇒ `q (w + c₁)² ≤ n K²`;
* `boxAt_post_of_gw`    : the same at the post-strip node of a right spine;
* `lineage_box_free`    : the induction, abstractly;
* `leftStart_gw_le'`, `rootStart_gw_le'` : the two lineage theorems with no box hypothesis.
-/

namespace DirichletDivisor
namespace Sladkey

theorem boxAt_of_gw (n : ℕ) (N : Node) (hq : 0 < N.F.q) (hg : gwOf n N ≤ 0) : BoxAt n N := by
  unfold BoxAt
  have hqR : (0 : ℝ) < N.F.q := by exact_mod_cast hq
  have hnn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  obtain ⟨a, hadef⟩ : ∃ a : ℝ, a = Real.sqrt ((n : ℝ) / (N.F.q : ℝ)) := ⟨_, rfl⟩
  have ha0 : 0 ≤ a := by rw [hadef]; exact Real.sqrt_nonneg _
  have ha2 : a ^ 2 = (n : ℝ) / (N.F.q : ℝ) := by
    rw [hadef]; exact Real.sq_sqrt (by positivity)
  have h1 : (N.w : ℝ) + N.c1 ≤ (N.F.K : ℝ) * a := by
    unfold gwOf at hg; rw [← hadef] at hg; linarith
  have h2 : ((N.w : ℝ) + N.c1) ^ 2 ≤ ((N.F.K : ℝ) * a) ^ 2 :=
    pow_le_pow_left₀ (by positivity) h1 2
  have h3 : (N.F.q : ℝ) * ((N.w : ℝ) + N.c1) ^ 2 ≤ (n : ℝ) * (N.F.K : ℝ) ^ 2 := by
    calc (N.F.q : ℝ) * ((N.w : ℝ) + N.c1) ^ 2
        ≤ (N.F.q : ℝ) * (((N.F.K : ℝ) * a) ^ 2) := mul_le_mul_of_nonneg_left h2 hqR.le
      _ = (n : ℝ) * (N.F.K : ℝ) ^ 2 := by
        rw [mul_pow, ha2]; field_simp
  exact_mod_cast h3

theorem boxAt_post_of_gw (n : ℕ) (N : ℕ → Node) (m : ℕ) (S : IsRightSpine n N m) (j : ℕ)
    (hj : j ≤ m) (hg : gwOf n (N j) ≤ 0) : BoxAt n (postStrip n (N j)) := by
  refine boxAt_of_gw n _ ?_ ?_
  · rw [postStrip_F]; exact S.hq j hj
  · rw [gwOf_postStrip n _ (S.hpos j hj)]; exact hg

/-- The induction: a lineage statement that needs the boxes of the earlier nodes holds with no box
hypothesis. -/
theorem lineage_box_free (n C : ℕ) (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ)
    (S : IsRightSpine n N M)
    (key : ∀ m, m ≤ M → (∀ j, j < m → BoxAt n (postStrip n (N j))) →
      ∀ j, j ≤ m → gwOf n (N j) ≤ 0) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  have claim : ∀ m, m ≤ M → ∀ j, j ≤ m → gwOf n (N j) ≤ 0 := by
    intro m
    induction m with
    | zero =>
      intro hm
      exact key 0 hm (fun j hj => absurd hj (by omega))
    | succ m ih =>
      intro hm
      refine key (m + 1) hm ?_
      intro j hj
      exact boxAt_post_of_gw n N M S j (by omega) (ih (by omega) j (by omega))
  exact fun j hj => claim M le_rfl j hj

theorem leftStart_gw_le' (n C : ℕ) (hn6 : 1000000 ≤ n) (P L0 R0 : Node) (w0 : ℕ)
    (hP : step n C P = .branch w0 L0 R0) (hI : OffInv n P) (hp : 0 < P.F.p)
    (hκ : 25 * (P.F.D : ℝ) ≤ Real.sqrt ((n : ℝ) / (P.F.D : ℝ)))
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = L0)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p) (hq0 : 0 < (N 0).F.q) (hw0 : 1 ≤ (N 0).w)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  have S := isRightSpine_of_chain n C M N L w hI0 hp0 hq0 hw0 hs
  refine lineage_box_free n C N L w M S ?_
  intro m hm hbox
  exact leftStart_lineage_gw_le n C hn6 P L0 R0 w0 hP hI hp hκ N L w m h0
    (fun j hj => hs j (by omega)) hbox (fun j h1 hj => hh j h1 (by omega))

theorem rootStart_gw_le'_wide (n C : ℕ) (hn6 : 1000000 ≤ n)
    (s wr h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht1000 : 1000 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (wr : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)))
    (hwr : 1 ≤ wr)
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = mkRoot s wr h c1 c2)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p) (hq0 : 0 < (N 0).F.q) (hw0 : 1 ≤ (N 0).w)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  have S := isRightSpine_of_chain n C M N L w hI0 hp0 hq0 hw0 hs
  refine lineage_box_free n C N L w M S ?_
  intro m hm hbox
  have ht220 : 220 ≤ t := by linarith
  exact rootStart_lineage_gw_le_wide n C hn6 s wr h c1 c2 Y5 X2 Y2 t hs1 ht ht220 ht3 hst hX2 hX2pos hY2
    hY5 hC1 hC2 hW hwr N L w m h0 (fun j hj => hs j (by omega)) hbox
    (fun j h1 hj => hh j h1 (by omega))

/-- The original narrow-range statement, as a corollary of the wide one. -/
theorem rootStart_gw_le' (n C : ℕ) (hn6 : 1000000 ≤ n)
    (s wr h c1 c2 Y5 X2 Y2 : ℕ) (t : ℝ) (hs1 : 1 ≤ s) (ht : 6 ≤ t)
    (ht3 : (n : ℝ) = t ^ 3) (hst : (s : ℝ) ≤ t / 10000)
    (hX2 : X2 = Nat.sqrt (n / s)) (hX2pos : 0 < X2) (hY2 : Y2 = n / X2)
    (hY5 : Y5 = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : c1 = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5)
    (hC2 : c2 = s * X2 + Y2)
    (hW : (wr : ℤ) = ((s : ℤ) + 1) * (X2 : ℤ) + (Y2 : ℤ) -
      (((s : ℤ) + 1) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 : ℤ)))
    (hwr : 1 ≤ wr)
    (N L : ℕ → Node) (w : ℕ → ℕ) (M : ℕ) (h0 : N 0 = mkRoot s wr h c1 c2)
    (hI0 : OffInv n (N 0)) (hp0 : 0 < (N 0).F.p) (hq0 : 0 < (N 0).F.q) (hw0 : 1 ≤ (N 0).w)
    (hs : ∀ j, j < M → step n C (N j) = .branch (w j) (L j) (N (j + 1)))
    (hh : ∀ j, 1 ≤ j → j ≤ M → 11 ≤ (N j).h) :
    ∀ j, j ≤ M → gwOf n (N j) ≤ 0 := by
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  exact rootStart_gw_le'_wide n C hn6 s wr h c1 c2 Y5 X2 Y2 t hs1 ht (by linarith) ht3
    (by linarith) hX2 hX2pos hY2 hY5 hC1 hC2 hW hwr N L w M h0 hI0 hp0 hq0 hw0 hs hh

end Sladkey
end DirichletDivisor
