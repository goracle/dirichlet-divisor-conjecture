import DirichletDivisor.FrequencyLocalized.KWinLeaf

/-!
# Leaf predicates for the schedule remainder ledger, and the polylog accuracy theorem

`WinLeafOK` says one window error is monotone affine with coefficients `≤ 2^T`; `LvLeafOK`,
`KtLeafOK`, `SchedLeafOK` assemble these per level and per term.  The six `kwinErr*_full` lemmas
discharge `WinLeafOK` from the window conditions; `schedule_eps_bits` turns `SchedLeafOK` into
`1/ε, 1/εA ≤ 2^(…)`.
-/

open Finset

namespace DirichletDivisor
namespace ThreeTen

/-- One window term of `lvErrP` at window index `i`. -/
noncomputable def winTerm (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (i : ℕ) : ℝ → ℝ → ℝ := fun e eA =>
  if cj then kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) e eA δ η (lvB τ (csOf τ) u β xa xb δ n0 i) j R m
        (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs
    else kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) e eA δ η (lvB τ (csOf τ) u β xa xb δ n0 i) j R m
        (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs

/-- All windows of a level are monotone affine with coefficients `≤ 2^T`. -/
def LvLeafOK (T : ℕ) (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) : Prop :=
  ∀ i ∈ range ((csOf τ).W * N), ∃ E EA : ℝ, E ≤ 2 ^ T ∧ EA ≤ 2 ^ T ∧
    CMono (winTerm cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 i) E EA

/-- A kernel term (three sign cases) has coefficients `≤ 2^T` after `cnt` bits of window count. -/
def KtLeafOK (T cnt : ℕ) (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) : Prop :=
  (0 < t.β → (csOf τ).W * NOf t.u0 t.β xa xb ≤ 2 ^ cnt ∧
      LvLeafOK T t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb δ η j R m
        (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)) ∧
  (t.β < 0 → (csOf τ).W * NOf (-t.u0) (-t.β) xa xb ≤ 2 ^ cnt ∧
      LvLeafOK T t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K xa xb δ η j R m
        (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)) ∧
  (t.β = 0 → ∃ E EA : ℝ, E ≤ 2 ^ (cnt + T) ∧ EA ≤ 2 ^ (cnt + T) ∧
      CMono (fun e eA => zeroErr t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb e eA δ η j R m) E EA)

theorem lvErrP_of_leafOK (T cnt : ℕ) (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) (hcnt : (csOf τ).W * N ≤ 2 ^ cnt)
    (h : LvLeafOK T cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 N) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cnt + T) ∧ EA ≤ 2 ^ (cnt + T) ∧
      CMono (fun e eA => lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb e eA δ η j R m n0 N) E EA :=
  lvErrP_bits cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb δ η j R m n0 N T cnt hcnt h

theorem ktErr_of_leafOK (T cnt : ℕ) (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ)
    (h : KtLeafOK T cnt τ t q0 q1 q2 c K xa xb δ η j R m) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cnt + T) ∧ EA ≤ 2 ^ (cnt + T) ∧
      CMono (fun e eA => ktErr τ t q0 q1 q2 c K xa xb e eA δ η j R m) E EA :=
  ktErr_bits τ t q0 q1 q2 c K xa xb δ η j R m (cnt + T)
    (fun hb => lvErrP_of_leafOK T cnt _ τ _ _ _ _ _ _ q0 q1 q2 c K xa xb δ η j R m _ _ (h.1 hb).1 (h.1 hb).2)
    (fun hb => lvErrP_of_leafOK T cnt _ τ _ _ _ _ _ _ q0 q1 q2 c K xa xb δ η j R m _ _ (h.2.1 hb).1 (h.2.1 hb).2)
    h.2.2

/-- Dispatch (plain): bundles the three branch hypotheses by sign of `q2+b2`. -/
theorem kwinErrAll_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (p pw Nb cg cl bb : ℕ)
    (cwD : (q2 + b2 < 0) → (CoefWin (2 * τ) ((u0 + β * xa) - b) β (xb - xa) δ pw))
    (hND : (q2 + b2 < 0) → (mordellAllN (2 * τ) ((u0 + β * xa) - b) δ ≤ Nb))
    (hNpD : (q2 + b2 < 0) → (Nb ≤ 2 ^ (3 * p + 3)))
    (hgD : (q2 + b2 < 0) → (‖γ‖ ≤ 2 ^ cg))
    (hbD : (q2 + b2 < 0) → (b ≤ 2 ^ bb))
    (hmD : (q2 + b2 < 0) → (MomSize p (q1 + b1) (-(q2 + b2)) xa xb))
    (hlamD : (q2 + b2 < 0) → (∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl))
    (h1D : (q2 + b2 < 0) → (∀ i ∈ range b, q2 + (b2 + bdA2 τ β) < 0 →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(q2 + (b2 + bdA2 τ β))) xa xb))
    (h2D : (q2 + b2 < 0) → (∀ i ∈ range b, 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (-(q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i))) (q2 + (b2 + bdA2 τ β)) xa xb))
    (h3D : (q2 + b2 < 0) → (∀ i ∈ range b, ¬ q2 + (b2 + bdA2 τ β) < 0 → ¬ 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(-η)) xa xb))
    (cwP : (0 < q2 + b2) → (CoefWin (2 * τ) (u0 + β * xb - b) (-β) (xb - xa) δ pw))
    (hNP : (0 < q2 + b2) → (mordellAllN (2 * τ) (u0 + β * xb - b) δ ≤ Nb))
    (hNpP : (0 < q2 + b2) → (Nb ≤ 2 ^ (3 * p + 3)))
    (hgP : (0 < q2 + b2) → (‖γ‖ ≤ 2 ^ cg))
    (hbP : (0 < q2 + b2) → (b ≤ 2 ^ bb))
    (hmP : (0 < q2 + b2) → (MomSize p (-(q1 + b1)) (q2 + b2) xa xb))
    (hlamP : (0 < q2 + b2) → (∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl))
    (h1P : (0 < q2 + b2) → (∀ i ∈ range b, q2 + (b2 + bdR2 τ β) < 0 →
      MomSize p (q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i)) (-(q2 + (b2 + bdR2 τ β))) xa xb))
    (h2P : (0 < q2 + b2) → (∀ i ∈ range b, 0 < q2 + (b2 + bdR2 τ β) →
      MomSize p (-(q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i))) (q2 + (b2 + bdR2 τ β)) xa xb))
    (h3P : (0 < q2 + b2) → (∀ i ∈ range b, ¬ q2 + (b2 + bdR2 τ β) < 0 → ¬ 0 < q2 + (b2 + bdR2 τ β) →
      MomSize p (q1 + (b1 + bdR1 τ (-β) (u0 + β * xb) xb b i)) (-(-η)) xa xb))
    (cwZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (CoefWin (2 * τ) (u0 + β * xa - b) (β) (xb - xa) δ pw))
    (hNZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ Nb))
    (hNpZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (Nb ≤ 2 ^ (3 * p + 3)))
    (hgZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (‖γ‖ ≤ 2 ^ cg))
    (hbZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (b ≤ 2 ^ bb))
    (hmZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (MomSize p (q1 + b1) (-(-η)) xa xb))
    (hlamZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl))
    (h1Z : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, q2 + (b2 + bdA2 τ β) < 0 →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(q2 + (b2 + bdA2 τ β))) xa xb))
    (h2Z : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (-(q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i))) (q2 + (b2 + bdA2 τ β)) xa xb))
    (h3Z : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, ¬ q2 + (b2 + bdA2 τ β) < 0 → ¬ 0 < q2 + (b2 + bdA2 τ β) →
      MomSize p (q1 + (b1 + bdA1 τ β (u0 + β * xa) xa b i)) (-(-η)) xa xb)) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧ EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrAll τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  refine kwinErrAll_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b _ ?_ ?_ ?_
  · intro hg0
    obtain ⟨E, EA, a, b', c'⟩ := kwinErrD_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b p pw Nb cg cl bb (cwD hg0) (hND hg0) (hNpD hg0) (hgD hg0) (hbD hg0) (hmD hg0) (hlamD hg0) (h1D hg0) (h2D hg0) (h3D hg0)
    exact ⟨E, EA, a, b', c'⟩
  · intro hg0
    obtain ⟨E, EA, a, b', c'⟩ := kwinErrP_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b p pw Nb cg cl bb (cwP hg0) (hNP hg0) (hNpP hg0) (hgP hg0) (hbP hg0) (hmP hg0) (hlamP hg0) (h1P hg0) (h2P hg0) (h3P hg0)
    exact ⟨E, EA, a, b', c'⟩
  · intro hz1 hz2
    obtain ⟨E, EA, a, b', c'⟩ := kwinErrZ_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b p pw Nb cg cl bb (cwZ ⟨hz1, hz2⟩) (hNZ ⟨hz1, hz2⟩) (hNpZ ⟨hz1, hz2⟩) (hgZ ⟨hz1, hz2⟩) (hbZ ⟨hz1, hz2⟩) (hmZ ⟨hz1, hz2⟩) (hlamZ ⟨hz1, hz2⟩) (h1Z ⟨hz1, hz2⟩) (h2Z ⟨hz1, hz2⟩) (h3Z ⟨hz1, hz2⟩)
    exact ⟨E, EA, a, b', c'⟩

/-- Dispatch (conjugate). -/
theorem kwinErrAllc_full (τ : ℝ) (γ : ℂ) (b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B : ℝ) (j R m b : ℕ)
    (p pw Nb cg cl bb : ℕ)
    (cwD : (q2 + b2 < 0) → (CoefWin (2 * τ) (u0 + β * xa - b) (β) (xb - xa) δ pw))
    (hND : (q2 + b2 < 0) → (mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ Nb))
    (hNpD : (q2 + b2 < 0) → (Nb ≤ 2 ^ (3 * p + 3)))
    (hgD : (q2 + b2 < 0) → (‖γ‖ ≤ 2 ^ cg))
    (hbD : (q2 + b2 < 0) → (b ≤ 2 ^ bb))
    (hmD : (q2 + b2 < 0) → (MomSize p (q1 + b1) (-(q2 + b2)) xa xb))
    (hlamD : (q2 + b2 < 0) → (∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl))
    (h1D : (q2 + b2 < 0) → (∀ i ∈ range b, q2 + (b2 + -(bdA2 τ β)) < 0 →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(q2 + (b2 + -(bdA2 τ β)))) xa xb))
    (h2D : (q2 + b2 < 0) → (∀ i ∈ range b, 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (-(q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)))) (q2 + (b2 + -(bdA2 τ β))) xa xb))
    (h3D : (q2 + b2 < 0) → (∀ i ∈ range b, ¬ q2 + (b2 + -(bdA2 τ β)) < 0 → ¬ 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(-η)) xa xb))
    (cwP : (0 < q2 + b2) → (CoefWin (2 * τ) (u0 + β * xb - b) (-β) (xb - xa) δ pw))
    (hNP : (0 < q2 + b2) → (mordellAllN (2 * τ) (u0 + β * xb - b) δ ≤ Nb))
    (hNpP : (0 < q2 + b2) → (Nb ≤ 2 ^ (3 * p + 3)))
    (hgP : (0 < q2 + b2) → (‖γ‖ ≤ 2 ^ cg))
    (hbP : (0 < q2 + b2) → (b ≤ 2 ^ bb))
    (hmP : (0 < q2 + b2) → (MomSize p (-(q1 + b1)) (q2 + b2) xa xb))
    (hlamP : (0 < q2 + b2) → (∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl))
    (h1P : (0 < q2 + b2) → (∀ i ∈ range b, q2 + (b2 + -(bdR2 τ β)) < 0 →
      MomSize p (q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i))) (-(q2 + (b2 + -(bdR2 τ β)))) xa xb))
    (h2P : (0 < q2 + b2) → (∀ i ∈ range b, 0 < q2 + (b2 + -(bdR2 τ β)) →
      MomSize p (-(q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i)))) (q2 + (b2 + -(bdR2 τ β))) xa xb))
    (h3P : (0 < q2 + b2) → (∀ i ∈ range b, ¬ q2 + (b2 + -(bdR2 τ β)) < 0 → ¬ 0 < q2 + (b2 + -(bdR2 τ β)) →
      MomSize p (q1 + (b1 + -(bdR1 τ (-β) (u0 + β * xb) xb b i))) (-(-η)) xa xb))
    (cwZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (CoefWin (2 * τ) (u0 + β * xa - b) (β) (xb - xa) δ pw))
    (hNZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (mordellAllN (2 * τ) (u0 + β * xa - b) δ ≤ Nb))
    (hNpZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (Nb ≤ 2 ^ (3 * p + 3)))
    (hgZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (‖γ‖ ≤ 2 ^ cg))
    (hbZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (b ≤ 2 ^ bb))
    (hmZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (MomSize p (q1 + b1) (-(-η)) xa xb))
    (hlamZ : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, ‖γ * bdLam τ b i‖ ≤ 2 ^ cl))
    (h1Z : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, q2 + (b2 + -(bdA2 τ β)) < 0 →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(q2 + (b2 + -(bdA2 τ β)))) xa xb))
    (h2Z : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (-(q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i)))) (q2 + (b2 + -(bdA2 τ β))) xa xb))
    (h3Z : (¬ q2 + b2 < 0 ∧ ¬ 0 < q2 + b2) → (∀ i ∈ range b, ¬ q2 + (b2 + -(bdA2 τ β)) < 0 → ¬ 0 < q2 + (b2 + -(bdA2 τ β)) →
      MomSize p (q1 + (b1 + -(bdA1 τ β (u0 + β * xa) xa b i))) (-(-η)) xa xb)) :
    ∃ E EA : ℝ, E ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧ EA ≤ 2 ^ (cg + (3 * p + 3) + (9100 + 4 * (⌈lgu δ⌉₊ + ⌈lgu (2 * τ)⌉₊) + (7700 + 5 * ⌈lgu δ⌉₊) + pw * Nb)
        + ((3 * (3 * p + 3) + 2) * Nb + 1) + bb + (cl + (2 * (3 * p + 3) + 3)) + 1) ∧
      CMono (fun e eA => kwinErrAllc τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb e eA δ η B j R m b) E EA := by
  refine kwinErrAllc_bits τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b _ ?_ ?_ ?_
  · intro hg0
    obtain ⟨E, EA, a, b', c'⟩ := kwinErrDc_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b p pw Nb cg cl bb (cwD hg0) (hND hg0) (hNpD hg0) (hgD hg0) (hbD hg0) (hmD hg0) (hlamD hg0) (h1D hg0) (h2D hg0) (h3D hg0)
    exact ⟨E, EA, a, b', c'⟩
  · intro hg0
    obtain ⟨E, EA, a, b', c'⟩ := kwinErrPc_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η j R m b p pw Nb cg cl bb (cwP hg0) (hNP hg0) (hNpP hg0) (hgP hg0) (hbP hg0) (hmP hg0) (hlamP hg0) (h1P hg0) (h2P hg0) (h3P hg0)
    exact ⟨E, EA, a, b', c'⟩
  · intro hz1 hz2
    obtain ⟨E, EA, a, b', c'⟩ := kwinErrZc_full τ γ b0 b1 b2 u0 β q0 q1 q2 c K xa xb δ η B j R m b p pw Nb cg cl bb (cwZ ⟨hz1, hz2⟩) (hNZ ⟨hz1, hz2⟩) (hNpZ ⟨hz1, hz2⟩) (hgZ ⟨hz1, hz2⟩) (hbZ ⟨hz1, hz2⟩) (hmZ ⟨hz1, hz2⟩) (hlamZ ⟨hz1, hz2⟩) (h1Z ⟨hz1, hz2⟩) (h2Z ⟨hz1, hz2⟩) (h3Z ⟨hz1, hz2⟩)
    exact ⟨E, EA, a, b', c'⟩

/-- Leaf condition for the whole schedule: every level and both terms. -/
def SchedLeafOK (T cnt : ℕ) (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb δ η : ℝ) (j R m : ℕ) : Prop :=
  ∀ l ∈ range L,
    KtLeafOK T cnt |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l)
      q0 q1 q2 c K xa xb δ η j R m ∧
    KtLeafOK T cnt |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l)
      q0 q1 q2 c K xa xb δ η j R m

/-- **Polylog accuracy parameters.** If every window of the schedule remainder ledger is monotone
affine with coefficients `≤ 2^T` (with `W·N ≤ 2^cnt` windows per level), `L ≤ 2^ℓ` levels and
`1/T₀ ≤ 2^t`, then `1/ε` and `1/εA` are `≤ 2^(cnt+T+ℓ+t+4)`. -/
theorem schedule_eps_bits (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb : ℝ) (j R m : ℕ) (T0 : ℝ)
    (hT : 0 < T0) (T cnt ℓ t : ℕ) (hL : L ≤ 2 ^ ℓ) (hTt : 1 / T0 ≤ 2 ^ t)
    (h : SchedLeafOK T cnt s0 n0 L q0 q1 q2 c K xa xb (remParDelta s0 n0 L K xa xb j T0)
      (remParEta s0 n0 L K xa xb j T0) j R m) :
    1 / remParEps s0 n0 L q0 q1 q2 c K xa xb j R m T0 ≤ 2 ^ ((cnt + T) + ℓ + t + 4) ∧
    1 / remParEpsA s0 n0 L q0 q1 q2 c K xa xb j R m T0 ≤ 2 ^ ((cnt + T) + ℓ + t + 4) :=
  remPar_eps_bits s0 n0 L q0 q1 q2 c K xa xb j R m T0 hT (cnt + T) ℓ t hL hTt
    (fun l hl => ktErr_of_leafOK T cnt _ _ q0 q1 q2 c K xa xb _ _ j R m (h l hl).1)
    (fun l hl => ktErr_of_leafOK T cnt _ _ q0 q1 q2 c K xa xb _ _ j R m (h l hl).2)

end ThreeTen
end DirichletDivisor
