import DirichletDivisor.Sladkey.RightChildStart
import DirichletDivisor.Sladkey.RootStart

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/--
The right-child start estimates imply the weaker weighted interface:
eps1 <= 13/2 and g > -3. The stronger bounds in rightStart_data are
retained as the source of these two facts.
-/
theorem rightStart_weightedEntryBounds
    (n : ℕ) (hn : 0 < n) (N2 : Node)
    (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v5 : ℕ) (hu4 : 0 < u4)
    (hRaw : u4 + N2.c1 = N2.u4Raw n)
    (hV5 : (N2.Vfloor n (u4 + 1)).toNat = v5)
    (hκ : 25 * (N2.F.D : ℝ) ≤
      Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps1 n (N2.child2 (u4 + 1 + v5) v5) ≤ 13 / 2 ∧
      -3 < gOf n (N2.child2 (u4 + 1 + v5) v5) := by
  have hV5Int : (v5 : ℤ) = N2.Vfloor n (u4 + 1) := by
    change (N2.Vfloor n (u4 + 1)).toNat = v5 at hV5
    omega
  obtain ⟨θ, hθ0, hθ1, hgid, hε, hεpos, hX, hμ⟩ :=
    rightStart_data n hn N2 hI hp (by omega) u4 v5 hRaw hV5Int hκ
  constructor
  · have hX2 : (0 : ℝ) < Xof n
        (N2.child2 (u4 + 1 + v5) v5).F.p := by linarith
    have hθsq : θ ^ 2 ≤ 1 := by nlinarith
    have hden : 0 < (Xof n
        (N2.child2 (u4 + 1 + v5) v5).F.p) ^ 2 := sq_pos_of_pos hX2
    have hsmall :
        2 * θ ^ 2 /
          (Xof n (N2.child2 (u4 + 1 + v5) v5).F.p) ^ 2 ≤ 2 := by
      rw [div_le_iff₀ hden]
      nlinarith
    linarith
  · rw [hgid]
    linarith

/--
The left-child start data imply the weaker weighted row-entry assumptions.
-/
theorem leftStart_weightedEntryBounds
    (n : ℕ) (hn : 0 < n) (N2 : Node)
    (hI : OffInv n N2) (hp : 0 < N2.F.p)
    (u4 v4 : ℕ) (hu4 : 0 < u4)
    (hRaw : u4 + N2.c1 = N2.u4Raw n)
    (hV4 : (N2.Vfloor n u4).toNat = v4)
    (hκ : 25 * (N2.F.D : ℝ) ≤
      Real.sqrt ((n : ℝ) / (N2.F.D : ℝ))) :
    eps2 n (N2.child1 u4 (u4 + v4)) ≤ 13 / 2 ∧
      -3 < gwOf n (N2.child1 u4 (u4 + v4)) := by
  have hV4Int : (v4 : ℤ) = N2.Vfloor n u4 := by
    change (N2.Vfloor n u4).toNat = v4 at hV4
    omega
  obtain ⟨hglo, hghi, hεpos, hεmax, hX, hμ, hGA⟩ :=
    leftStart_data n hn N2 hI hp (by omega) u4 v4 hRaw hV4Int hκ
  exact ⟨by linarith, by linarith⟩

end Sladkey
end DirichletDivisor
