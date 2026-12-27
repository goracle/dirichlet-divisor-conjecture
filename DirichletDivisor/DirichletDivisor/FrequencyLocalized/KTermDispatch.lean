module

public import DirichletDivisor.FrequencyLocalized.QuadKLevelAuto
public import DirichletDivisor.FrequencyLocalized.SchedRemData

@[expose] public section

set_option linter.style.whitespace false

/-!
# Dispatch of a kernel term `KTd` over an interval: explicit value and error ledger
-/

open Complex MeasureTheory intervalIntegral Finset

namespace DirichletDivisor
namespace ThreeTen

noncomputable def nOf (u β xa : ℝ) : ℤ := ⌊u + β * xa + 1 / 2⌋

noncomputable def NOf (u β xa xb : ℝ) : ℕ := ⌈u + β * xb + 1 / 2 - (nOf u β xa : ℝ)⌉₊

theorem nOf_ell0 (u β xa xb : ℝ) (hβ : 0 < β) : ellK u β (nOf u β xa) 0 ≤ xa := by
  unfold ellK
  rw [div_le_iff₀ hβ]
  have := Int.floor_le (u + β * xa + 1 / 2)
  unfold nOf; push_cast; nlinarith

theorem nOf_ell1 (u β xa : ℝ) (hβ : 0 < β) : xa ≤ ellK u β (nOf u β xa) 1 := by
  unfold ellK
  rw [le_div_iff₀ hβ]
  have := Int.lt_floor_add_one (u + β * xa + 1 / 2)
  unfold nOf; push_cast; nlinarith

theorem NOf_ellN (u β xa xb : ℝ) (hβ : 0 < β) : xb ≤ ellK u β (nOf u β xa) (NOf u β xa xb) := by
  unfold ellK
  rw [le_div_iff₀ hβ]
  have := Nat.le_ceil (u + β * xb + 1 / 2 - (nOf u β xa : ℝ))
  unfold NOf at *; push_cast; nlinarith

theorem NOf_ellN1 (u β xa xb : ℝ) (hβ : 0 < β) (hxab : xa ≤ xb) :
    ellK u β (nOf u β xa) (NOf u β xa xb - 1) ≤ xb := by
  by_cases h0 : NOf u β xa xb = 0
  · rw [h0]; exact (nOf_ell0 u β xa xb hβ).trans hxab
  · have hf := Int.floor_le (u + β * xa + 1 / 2)
    have hpos : 0 ≤ u + β * xb + 1 / 2 - (nOf u β xa : ℝ) := by
      unfold nOf; nlinarith
    have := Nat.ceil_lt_add_one hpos
    unfold ellK
    rw [div_le_iff₀ hβ]
    have h1 : 1 ≤ NOf u β xa xb := Nat.one_le_iff_ne_zero.2 h0
    rw [Nat.cast_sub h1]
    unfold NOf at *
    push_cast
    nlinarith


/-- Explicit value of the window sum for `β > 0` (plain or conjugate kernel). -/
noncomputable def lvValP (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) : ℂ :=
  ∑ i ∈ range (20 * N),
    if cj then kwinValAllc τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u β xa xb n0 i)
        (rSub u β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / 20 : ℕ) : ℤ)).natAbs
    else kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u β xa xb n0 i)
        (rSub u β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / 20 : ℕ) : ℤ)).natAbs

noncomputable def lvErrP (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) : ℝ :=
  ∑ i ∈ range (20 * N),
    if cj then kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u β xa xb n0 i)
        (rSub u β xa xb n0 (i + 1)) ε εA δ η (lvB τ u β xa xb δ n0 i) j R m
        (n0 + ((i / 20 : ℕ) : ℤ)).natAbs
    else kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / 20 : ℕ) : ℤ)) u)
        (intB (n0 + ((i / 20 : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub u β xa xb n0 i)
        (rSub u β xa xb n0 (i + 1)) ε εA δ η (lvB τ u β xa xb δ n0 i) j R m
        (n0 + ((i / 20 : ℕ) : ℤ)).natAbs

/-- The kernel-term weight (plain or conjugate). -/
noncomputable def ktW (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β : ℝ) (x : ℝ) : ℂ :=
  γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
    (if cj then (starRingEnd ℂ) (mordellK τ (u + β * x)) else mordellK τ (u + β * x))

theorem ktW_false (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β : ℝ) :
    ktW false τ γ b0 b1 b2 u β =
      fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) * mordellK τ (u + β * x) := by
  funext x; simp [ktW]

theorem ktW_true (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β : ℝ) :
    ktW true τ γ b0 b1 b2 u β =
      fun x => γ * unitPhase (b0 + b1 * x + b2 * x ^ 2) *
        (starRingEnd ℂ) (mordellK τ (u + β * x)) := by
  funext x; simp [ktW]

theorem KTd.eval_eq (τ : ℝ) (t : KTd) : t.eval τ = ktW t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β := rfl

/-- Positive slope. -/
theorem ktW_value_pos (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hβ : 0 < β) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2 (ktW cj τ γ b0 b1 b2 u β) -
      lvValP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η j R m (nOf u β xa)
        (NOf u β xa xb)‖ ≤
    lvErrP cj τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η j R m (nOf u β xa) (NOf u β xa xb) := by
  have h0 := nOf_ell0 u β xa xb hβ
  have h1 := nOf_ell1 u β xa hβ
  have h2 := NOf_ellN u β xa xb hβ
  have h3 := NOf_ellN1 u β xa xb hβ hxab
  cases cj
  · rw [ktW_false]; simpa [lvValP, lvErrP] using kterm_level_auto τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η
      j R m (nOf u β xa) (NOf u β xa xb) hτ hβ hK hxab hε hεA hδ hη h0 h1 h3 h2
  · rw [ktW_true]; simpa [lvValP, lvErrP] using kterm_conj_level_auto τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η
      j R m (nOf u β xa) (NOf u β xa xb) hτ hβ hK hxab hε hεA hδ hη h0 h1 h3 h2

/-- Negative slope, by the mirror. -/
theorem ktW_value_neg (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hβ : β < 0) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2 (ktW cj τ γ b0 b1 b2 u β) -
      lvValP cj τ γ b0 b1 b2 (-u) (-β) q0 q1 q2 c K xa xb ε εA δ η j R m (nOf (-u) (-β) xa)
        (NOf (-u) (-β) xa xb)‖ ≤
    lvErrP cj τ γ b0 b1 b2 (-u) (-β) q0 q1 q2 c K xa xb ε εA δ η j R m (nOf (-u) (-β) xa)
      (NOf (-u) (-β) xa xb) := by
  have hb : 0 < -β := by linarith
  have h0 := nOf_ell0 (-u) (-β) xa xb hb
  have h1 := nOf_ell1 (-u) (-β) xa hb
  have h2 := NOf_ellN (-u) (-β) xa xb hb
  have h3 := NOf_ellN1 (-u) (-β) xa xb hb hxab
  cases cj
  · rw [ktW_false]; simpa [lvValP, lvErrP] using kterm_level_auto_negβ τ γ u β b0 b1 b2 (-u) (-β) q0 q1 q2 c K
      xa xb ε εA δ η j R m (nOf (-u) (-β) xa) (NOf (-u) (-β) xa xb) hτ rfl rfl hb hK hxab hε hεA hδ hη
      h0 h1 h3 h2
  · rw [ktW_true]; simpa [lvValP, lvErrP] using kterm_conj_level_auto_negβ τ γ u β b0 b1 b2 (-u) (-β) q0 q1 q2 c K
      xa xb ε εA δ η j R m (nOf (-u) (-β) xa) (NOf (-u) (-β) xa xb) hτ rfl rfl hb hK hxab hε hεA hδ hη
      h0 h1 h3 h2


/-- Zero slope: a single window on the nearest integer branch. -/
noncomputable def zeroVal (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) : ℂ :=
  if cj then kwinValAllc τ γ b0 b1 b2 (intU ⌊u + 1 / 2⌋ u) (intB ⌊u + 1 / 2⌋ 0) q0 q1 q2 c K xa xb ε εA
    δ η j R m (⌊u + 1 / 2⌋).natAbs
  else kwinValAll τ γ b0 b1 b2 (intU ⌊u + 1 / 2⌋ u) (intB ⌊u + 1 / 2⌋ 0) q0 q1 q2 c K xa xb ε εA
    δ η j R m (⌊u + 1 / 2⌋).natAbs

noncomputable def zeroBnd (τ u δ xa xb : ℝ) : ℝ :=
  polyBnd τ ((intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * xa) - ((⌊u + 1 / 2⌋).natAbs : ℕ))
    (intB ⌊u + 1 / 2⌋ 0) δ (mordellAllN (2 * τ) ((intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * xa) -
      ((⌊u + 1 / 2⌋).natAbs : ℕ)) δ) (xb - xa)

noncomputable def zeroErr (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) : ℝ :=
  if cj then kwinErrAllc τ γ b0 b1 b2 (intU ⌊u + 1 / 2⌋ u) (intB ⌊u + 1 / 2⌋ 0) q0 q1 q2 c K xa xb ε εA
    δ η (zeroBnd τ u δ xa xb) j R m (⌊u + 1 / 2⌋).natAbs
  else kwinErrAll τ γ b0 b1 b2 (intU ⌊u + 1 / 2⌋ u) (intB ⌊u + 1 / 2⌋ 0) q0 q1 q2 c K xa xb ε εA
    δ η (zeroBnd τ u δ xa xb) j R m (⌊u + 1 / 2⌋).natAbs

theorem ktW_value_zero (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (hτ : 0 < τ) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2 (ktW cj τ γ b0 b1 b2 u 0) -
      zeroVal cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb ε εA δ η j R m‖ ≤
    zeroErr cj τ γ b0 b1 b2 u q0 q1 q2 c K xa xb ε εA δ η j R m := by
  have hseg : ∀ x : ℝ, xa ≤ x → x ≤ xb → |u + 0 * x - (⌊u + 1 / 2⌋ : ℤ)| ≤ 1 / 2 := by
    intro x _ _
    have h1 := Int.floor_le (u + 1 / 2)
    have h2 := Int.lt_floor_add_one (u + 1 / 2)
    rw [abs_le]; constructor <;> push_cast <;> linarith
  have hs : |(0 : ℝ)| * (xb - xa) ≤ 1 / 20 := by simp
  cases cj
  · rw [ktW_false]
    exact kterm_window_value_int τ γ b0 b1 b2 u 0 q0 q1 q2 c K xa xb ε εA δ η (zeroBnd τ u δ xa xb)
      j R m ⌊u + 1 / 2⌋ hτ hK hxab hε hεA hδ hη hs hseg
      (fun x h1 h2 => by unfold zeroBnd polyBnd; exact poly_norm_le _ _ x _ _ h1 h2)
  · rw [ktW_true]
    exact kterm_conj_window_value_int τ γ b0 b1 b2 u 0 q0 q1 q2 c K xa xb ε εA δ η (zeroBnd τ u δ xa xb)
      j R m ⌊u + 1 / 2⌋ hτ hK hxab hε hεA hδ hη hs hseg
      (fun x h1 h2 => by unfold zeroBnd polyBnd; exact poly_norm_le_conj _ _ x _ _ h1 h2)

/-- Explicit value of the rem integral of a kernel term, dispatched on the sign of the slope. -/
noncomputable def ktVal (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb ε εA δ η : ℝ) (j R m : ℕ) : ℂ :=
  if 0 < t.β then lvValP t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb ε εA δ η j R m
      (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)
  else if t.β < 0 then lvValP t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K xa xb ε εA δ η
      j R m (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)
  else zeroVal t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb ε εA δ η j R m

noncomputable def ktErr (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb ε εA δ η : ℝ) (j R m : ℕ) : ℝ :=
  if 0 < t.β then lvErrP t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 t.β q0 q1 q2 c K xa xb ε εA δ η j R m
      (nOf t.u0 t.β xa) (NOf t.u0 t.β xa xb)
  else if t.β < 0 then lvErrP t.cj τ t.γ t.b0 t.b1 t.b2 (-t.u0) (-t.β) q0 q1 q2 c K xa xb ε εA δ η
      j R m (nOf (-t.u0) (-t.β) xa) (NOf (-t.u0) (-t.β) xa xb)
  else zeroErr t.cj τ t.γ t.b0 t.b1 t.b2 t.u0 q0 q1 q2 c K xa xb ε εA δ η j R m

theorem kterm_value (τ : ℝ) (t : KTd) (q0 q1 q2 c K xa xb ε εA δ η : ℝ) (j R m : ℕ)
    (hτ : 0 < τ) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ)
    (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2 (t.eval τ) - ktVal τ t q0 q1 q2 c K xa xb ε εA δ η j R m‖ ≤
      ktErr τ t q0 q1 q2 c K xa xb ε εA δ η j R m := by
  rw [KTd.eval_eq]
  unfold ktVal ktErr
  by_cases h1 : 0 < t.β
  · simp only [if_pos h1]
    apply ktW_value_pos <;> assumption
  · by_cases h2 : t.β < 0
    · simp only [if_neg h1, if_pos h2]
      apply ktW_value_neg <;> assumption
    · have h0 : t.β = 0 := le_antisymm (not_lt.1 h1) (not_lt.1 h2)
      simp only [if_neg h1, if_neg h2]
      rw [h0]
      apply ktW_value_zero <;> assumption

end ThreeTen
end DirichletDivisor
