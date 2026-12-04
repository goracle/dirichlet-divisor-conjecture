import DirichletDivisor.Sladkey.SurvHex
import DirichletDivisor.Sladkey.SurvFinalSurvivalWide

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The endpoint window used by the wide spine-survival certificate. -/
def SmallQWide (t : ℝ) (F : Farey) : Prop :=
  (F.m : ℝ) ≤ (1 / 4000 : ℝ) * t ∧
    (F.D : ℝ) ≤ 9 * ((1 / 4000 : ℝ) * t)

/-- Convert natural numerator and determinant bounds to SmallQWide. -/
theorem smallQWide_of_nat (t : ℝ) (F : Farey) (B : ℕ)
    (hm : F.m ≤ B) (hD : F.D ≤ 9 * B)
    (hB : (B : ℝ) ≤ (1 / 4000 : ℝ) * t) :
    SmallQWide t F := by
  refine ⟨?_, ?_⟩
  · have h : (F.m : ℝ) ≤ (B : ℝ) := by exact_mod_cast hm
    exact h.trans hB
  · have h : (F.D : ℝ) ≤ 9 * (B : ℝ) := by exact_mod_cast hD
    exact h.trans (mul_le_mul_of_nonneg_left hB (by norm_num))

/--
The wide analogue of HexCtx. Root data may now occupy the full
s+1 ≤ t/10 window, and the branch certificate is supplied by the
wide survival theorem whenever the current path node lies in SmallQWide.
-/
structure HexCtxWide (n C F : ℕ) (root : ℕ → Node)
    (rs : Finset ℕ) (t : ℝ) (X : ℕ) : Prop where
  hC : C = 10
  hF : Nat.sqrt n ≤ F
  hroot : ∀ s, (root s).F = rootS s
  hRD : ∀ s ∈ rs, RootDataWide n (root s)
  ht3 : (n : ℝ) = t ^ 3
  ht4000 : 4000 ≤ t
  hn6 : 1000000 ≤ n
  hXt : (X : ℝ) ≤ t / 4000
  hcov : ∀ s, 1 ≤ s → s ≤ X → s ∈ rs
  hbr : ∀ s ∈ rs, ∀ (l : List Bool) (M : Node),
    pathNode n C (root s) l = some M → SmallQWide t M.F →
      ∃ (w : ℕ) (L R : Node), step n C M = .branch w L R

/--
Assemble the wide HexCtx for the canonical root family.

The root data are derived from the explicit Farey-coordinate formulas.
The branch condition is not an extra hypothesis: it follows from
hbr_of_roots_survival_wide with the endpoint scale c = 1/4000.
-/
theorem hexCtxWide_of_posRoots
    (n C F : ℕ) (hC : C = 10) (hF : Nat.sqrt n ≤ F)
    (Wv Hv C1 C2 X2 Y2 Y5 : ℕ → ℕ)
    (rs0 : Finset ℕ) (R : ℕ)
    (hrs : rs0 ⊆ Finset.Icc 1 R)
    (t c' : ℝ)
    (hn : (n : ℝ) = t ^ 3) (ht : 0 < t)
    (ht4000 : 4000 ≤ t)
    (hRt : (R : ℝ) ≤ c' * t)
    (hcRwide : c' * t + 1 ≤ t / 10)
    (hX2 : ∀ s ∈ rs0, X2 s = Nat.sqrt (n / s))
    (hX2pos : ∀ s ∈ rs0, 0 < X2 s)
    (hY2 : ∀ s ∈ rs0, Y2 s = n / X2 s)
    (hY5 : ∀ s ∈ rs0,
      Y5 s = n / (Nat.sqrt (n / (s + 1)) + 1))
    (hC1 : ∀ s ∈ rs0,
      C1 s = (s + 1) * (Nat.sqrt (n / (s + 1)) + 1) + Y5 s)
    (hC2 : ∀ s ∈ rs0, C2 s = s * X2 s + Y2 s)
    (hW : ∀ s ∈ rs0, (Wv s : ℤ) =
      ((s : ℤ) + 1) * (X2 s : ℤ) + (Y2 s : ℤ) -
        (((s : ℤ) + 1) *
          ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ)))
    (hH : ∀ s ∈ rs0, (Hv s : ℤ) =
      (s : ℤ) * ((Nat.sqrt (n / (s + 1)) : ℤ) + 1) + (Y5 s : ℤ) -
        ((s : ℤ) * (X2 s : ℤ) + (Y2 s : ℤ)))
    (X : ℕ) (hX256 : 256 ≤ X)
    (hXt2 : t ≤ (X : ℝ) ^ 2)
    (hXsmall : (X : ℝ) ≤ t / 4000)
    (hcov : ∀ s, 1 ≤ s → s ≤ X → s ∈ posRoots Wv Hv rs0) :
    HexCtxWide n C F
      (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))
      (posRoots Wv Hv rs0) t X := by
  classical
  have hn6 : 1000000 ≤ n := by
    have ht1000 : (1000 : ℝ) ≤ t := by linarith
    have hcube : (1000 : ℝ) ^ 3 ≤ t ^ 3 :=
      pow_le_pow_left₀ (by norm_num) ht1000 3
    rw [← hn] at hcube
    have hlarge : 1000000000 ≤ n := by exact_mod_cast hcube
    omega

  have hst : ∀ s ∈ rs0, (s : ℝ) + 1 ≤ t / 10 := by
    intro s hs
    have hsR : s ≤ R := (Finset.mem_Icc.mp (hrs hs)).2
    have hsR' : (s : ℝ) ≤ (R : ℝ) := by exact_mod_cast hsR
    linarith

  have hRD : ∀ s ∈ posRoots Wv Hv rs0,
      RootDataWide n
        (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)) := by
    intro s hs
    obtain ⟨hs0, hW0, hH0⟩ := Finset.mem_filter.mp hs
    have hs1 : 1 ≤ s := (Finset.mem_Icc.mp (hrs hs0)).1
    have hst' := hst s hs0
    have hsum : ((s + 1 : ℕ) : ℝ) = (s : ℝ) + 1 := by
      push_cast
      ring
    have hCubeR : ((s + 1 : ℕ) : ℝ) ^ 3 ≤ (n : ℝ) := by
      rw [hsum, hn]
      calc
        ((s : ℝ) + 1) ^ 3 ≤ (t / 10) ^ 3 :=
          pow_le_pow_left₀ (by positivity) hst' 3
        _ ≤ t ^ 3 :=
          pow_le_pow_left₀ (by positivity) (by linarith [ht]) 3
    have hCubeN : (s + 1) ^ 3 ≤ n := by exact_mod_cast hCubeR
    have hs_le : s ≤ s + 1 := by omega
    have hsq : s * s ≤ (s + 1) * (s + 1) :=
      Nat.mul_le_mul hs_le hs_le
    have hsn' : s * s * (s + 1) ≤ (s + 1) ^ 3 := by
      calc
        s * s * (s + 1) ≤ ((s + 1) * (s + 1)) * (s + 1) :=
          Nat.mul_le_mul_right (s + 1) hsq
        _ = (s + 1) ^ 3 := by ring
    have hsn : s * s * (s + 1) ≤ n := hsn'.trans hCubeN
    refine ⟨s, Wv s, Hv s, C1 s, C2 s, Y5 s, X2 s, Y2 s, t,
      hs1, (by linarith [ht4000] : 220 ≤ t), hn, hst',
      hX2 s hs0, hX2pos s hs0, hY2 s hs0, hY5 s hs0,
      hC1 s hs0, hC2 s hs0, hW s hs0, hH s hs0,
      hW0, hH0, hsn, rfl⟩

  have hn6rs : ∀ s ∈ posRoots Wv Hv rs0, 1000000 ≤ n := by
    intro s hs
    exact hn6

  have hbrAll := hbr_of_roots_survival_wide n C hC
    (fun s => mkRoot s (Wv s) (Hv s) (C1 s) (C2 s))
    (posRoots Wv Hv rs0) hn6rs hRD t (1 / 4000 : ℝ)
    ht ht4000 hn (by norm_num) (by norm_num)

  have hroot : ∀ s,
      (mkRoot s (Wv s) (Hv s) (C1 s) (C2 s)).F = rootS s := by
    intro s
    exact mkRoot_F s (Wv s) (Hv s) (C1 s) (C2 s)

  refine ⟨hC, hF, hroot, hRD, hn, ht4000, hn6, hXsmall, ?_, ?_⟩
  · exact hcov
  · intro s hs l M hpath hsmall
    exact hbrAll s hs l M hpath (by
      simpa [SmallQWide, mul_assoc] using hsmall)

end Sladkey
end DirichletDivisor
