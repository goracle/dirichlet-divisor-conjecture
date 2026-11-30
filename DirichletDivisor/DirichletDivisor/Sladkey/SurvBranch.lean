import DirichletDivisor.Sladkey.SurvMir
import DirichletDivisor.Sladkey.Span

set_option linter.style.whitespace false

/-!
# Sladkey: the five tests of `h0_proved` Prop. 3 give "the step is a branch"

`stepCore_branch_of_tests` : if the node is non-terminal (`C < w`, `C < h`) and the survival tests
hold on the tangent columns `u₄ = u4of`, `u₅ = u₄ + 1`, namely

* (a) `c₁ + 1 ≤ u₄raw`            (so `u4Left` does not fire),
* (b) `0 < V(u₄)`, `0 < V(u₅)`     (so `nonposV` does not fire),
* (c) `u₇ = u₄ + 1 + v₅ < w`,  (d) `v₆ = u₄ + v₄ < h`   (so `u4Right`, `degenerateChild`
  do not fire; `u₄ < u₇ < w` gives `u4Right`),

then `stepCore n C N2` is a `branch`.

`stepCore_branch_of_surv` is the same statement with (b), (c), (d) given in the quantified form in
which `v_pos_of_small`, `w_gt_u7_left`, `w_gt_u7_right`, `h_gt_v6_right`, `h_gt_v6_left` produce them.
-/

namespace DirichletDivisor
namespace Sladkey

theorem stepCore_branch_of_tests (n C : ℕ) (N2 : Node)
    (hwC : C < N2.w) (hhC : C < N2.h) (hu : N2.c1 + 1 ≤ N2.u4Raw n)
    (hv4 : 0 < N2.Vfloor n (u4of n N2)) (hv5 : 0 < N2.Vfloor n (u4of n N2 + 1))
    (hw : u4of n N2 + 1 + (N2.Vfloor n (u4of n N2 + 1)).toNat < N2.w)
    (hh : u4of n N2 + (N2.Vfloor n (u4of n N2)).toNat < N2.h) :
    ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R := by
  unfold stepCore
  dsimp only
  split_ifs <;> first | exact ⟨_, _, _, rfl⟩ | (exfalso; unfold u4of at *; omega)

theorem stepCore_branch_of_surv (n C : ℕ) (N2 : Node)
    (hwC : C < N2.w) (hhC : C < N2.h) (hu : N2.c1 + 1 ≤ N2.u4Raw n)
    (hv : ∀ u : ℕ, N2.c1 + 1 ≤ u + N2.c1 → u + N2.c1 ≤ N2.u4Raw n + 1 →
      0 < N2.Vfloor n u)
    (hw : ∀ u4 v5 : ℕ, u4 + N2.c1 = N2.u4Raw n → (v5 : ℤ) = N2.Vfloor n (u4 + 1) →
      u4 + 1 + v5 < N2.w)
    (hh : ∀ u4 v4 : ℕ, u4 + N2.c1 = N2.u4Raw n → (v4 : ℤ) = N2.Vfloor n u4 →
      u4 + v4 < N2.h) :
    ∃ (w : ℕ) (L R : Node), stepCore n C N2 = .branch w L R := by
  have hu4 : u4of n N2 + N2.c1 = N2.u4Raw n := by
    unfold u4of; omega
  have hv4 : 0 < N2.Vfloor n (u4of n N2) := hv _ (by omega) (by omega)
  have hv5 : 0 < N2.Vfloor n (u4of n N2 + 1) := hv _ (by omega) (by omega)
  have hw' := hw (u4of n N2) (N2.Vfloor n (u4of n N2 + 1)).toNat hu4
    (by rw [Int.toNat_of_nonneg hv5.le])
  have hh' := hh (u4of n N2) (N2.Vfloor n (u4of n N2)).toNat hu4
    (by rw [Int.toNat_of_nonneg hv4.le])
  exact stepCore_branch_of_tests n C N2 hwC hhC hu hv4 hv5 hw' hh'

end Sladkey
end DirichletDivisor
