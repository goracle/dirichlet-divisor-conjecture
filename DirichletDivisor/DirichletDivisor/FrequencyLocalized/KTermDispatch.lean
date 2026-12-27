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
  ∑ i ∈ range ((csOf τ).W * N),
    if cj then kwinValAllc τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs
    else kwinValAll τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) ε εA δ η j R m (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs

noncomputable def lvErrP (cj : Bool) (τ : ℝ) (γ : ℂ) (b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (n0 : ℤ) (N : ℕ) : ℝ :=
  ∑ i ∈ range ((csOf τ).W * N),
    if cj then kwinErrAllc τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) ε εA δ η (lvB τ (csOf τ) u β xa xb δ n0 i) j R m
        (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs
    else kwinErrAll τ γ b0 b1 b2 (intU (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) u)
        (intB (n0 + ((i / (csOf τ).W : ℕ) : ℤ)) β) q0 q1 q2 c K (rSub (csOf τ) u β xa xb n0 i)
        (rSub (csOf τ) u β xa xb n0 (i + 1)) ε εA δ η (lvB τ (csOf τ) u β xa xb δ n0 i) j R m
        (n0 + ((i / (csOf τ).W : ℕ) : ℤ)).natAbs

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
  · rw [ktW_false]; simpa [lvValP, lvErrP] using kterm_level_auto τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η (csOf τ)
      j R m (nOf u β xa) (NOf u β xa xb) hτ hβ hK hxab hε hεA hδ hη h0 h1 h3 h2
  · rw [ktW_true]; simpa [lvValP, lvErrP] using kterm_conj_level_auto τ γ b0 b1 b2 u β q0 q1 q2 c K xa xb ε εA δ η (csOf τ)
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
      xa xb ε εA δ η (csOf τ) j R m (nOf (-u) (-β) xa) (NOf (-u) (-β) xa xb) hτ rfl rfl hb hK hxab hε hεA hδ hη
      h0 h1 h3 h2
  · rw [ktW_true]; simpa [lvValP, lvErrP] using kterm_conj_level_auto_negβ τ γ u β b0 b1 b2 (-u) (-β) q0 q1 q2 c K
      xa xb ε εA δ η (csOf τ) j R m (nOf (-u) (-β) xa) (NOf (-u) (-β) xa xb) hτ rfl rfl hb hK hxab hε hεA hδ hη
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
  have hU : ∀ x : ℝ, xa ≤ x → x ≤ xb →
      |(intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * x) - ((⌊u + 1 / 2⌋).natAbs : ℝ)| ≤ 1 / 2 :=
    fun x h1 h2 => int_branch_abs _ u 0 x (hseg x h1 h2)
  have hB0 : intB ⌊u + 1 / 2⌋ 0 = 0 := by unfold intB; split_ifs <;> simp
  have hcA : EdgeCell (2 * τ) ((intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * xa) -
      ((⌊u + 1 / 2⌋).natAbs : ℕ)) (intB ⌊u + 1 / 2⌋ 0) (xb - xa) := by
    unfold EdgeCell
    have e : |intB ⌊u + 1 / 2⌋ 0| * (xb - xa) = 0 := by rw [hB0]; simp
    rw [e]; exact EdgeCellL_zero (2 * τ) _ (hU xa le_rfl hxab)
  have hcB : EdgeCell (2 * τ) ((intU ⌊u + 1 / 2⌋ u + intB ⌊u + 1 / 2⌋ 0 * xb) -
      ((⌊u + 1 / 2⌋).natAbs : ℕ)) (-(intB ⌊u + 1 / 2⌋ 0)) (xb - xa) := by
    unfold EdgeCell
    have e : |-(intB ⌊u + 1 / 2⌋ 0)| * (xb - xa) = 0 := by rw [hB0]; simp
    rw [e]; exact EdgeCellL_zero (2 * τ) _ (hU xb hxab le_rfl)
  cases cj
  · rw [ktW_false]
    exact kterm_window_value_int τ γ b0 b1 b2 u 0 q0 q1 q2 c K xa xb ε εA δ η (zeroBnd τ u δ xa xb)
      j R m ⌊u + 1 / 2⌋ hτ hK hxab hε hεA hδ hη hs hseg hcA hcB
      (fun x h1 h2 => by unfold zeroBnd polyBnd; exact poly_norm_le _ _ x _ _ h1 h2)
  · rw [ktW_true]
    exact kterm_conj_window_value_int τ γ b0 b1 b2 u 0 q0 q1 q2 c K xa xb ε εA δ η (zeroBnd τ u δ xa xb)
      j R m ⌊u + 1 / 2⌋ hτ hK hxab hε hεA hδ hη hs hseg hcA hcB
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


theorem ktW_continuous (cj : Bool) (τ : ℝ) (hτ : 0 < τ) (γ : ℂ) (b0 b1 b2 u β : ℝ) :
    Continuous (ktW cj τ γ b0 b1 b2 u β) := by
  have hk : Continuous fun x : ℝ => mordellK τ (u + β * x) :=
    (mordellK_continuous τ hτ).comp (by fun_prop)
  have hp : Continuous fun x : ℝ => unitPhase (b0 + b1 * x + b2 * x ^ 2) :=
    unitPhase_continuous.comp (by fun_prop)
  cases cj
  · rw [ktW_false]; exact (continuous_const.mul hp).mul hk
  · rw [ktW_true]; exact (continuous_const.mul hp).mul (Complex.continuous_conj.comp hk)

/-- Value and error of the rem integral of a sum of kernel terms. -/
theorem ktsum_value_all (τ : ℕ → ℝ) (t : ℕ → KTd) (n : ℕ) (q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (hτ : ∀ l, 0 < τ l) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => ∑ l ∈ range n, (t l).eval (τ l) x) -
      ∑ l ∈ range n, ktVal (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m‖ ≤
      ∑ l ∈ range n, ktErr (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m := by
  rw [remI_sum c K j xa xb q0 q1 q2 n (fun l => (t l).eval (τ l))
    (fun l => by rw [KTd.eval_eq]; exact ktW_continuous _ _ (hτ l) _ _ _ _ _ _)]
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun l hl => ?_))
  exact kterm_value (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m (hτ l) hK hxab hε hεA hδ hη


/-- Same, with positivity only for the levels used. -/
theorem ktsum_value (τ : ℕ → ℝ) (t : ℕ → KTd) (n : ℕ) (q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (hτ : ∀ l < n, 0 < τ l) (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε)
    (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2 (fun x => ∑ l ∈ range n, (t l).eval (τ l) x) -
      ∑ l ∈ range n, ktVal (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m‖ ≤
      ∑ l ∈ range n, ktErr (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m := by
  have h := ktsum_value_all (fun l => if l < n then τ l else 1) t n q0 q1 q2 c K xa xb ε εA δ η j R m
    (fun l => by by_cases hl : l < n <;> simp [hl, hτ]) hK hxab hε hεA hδ hη
  have e : ∀ l ∈ range n, (if l < n then τ l else 1) = τ l := fun l hl => by
    simp [Finset.mem_range.1 hl]
  have hv : ∑ l ∈ range n, ktVal (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m =
      ∑ l ∈ range n, ktVal (if l < n then τ l else 1) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m :=
    Finset.sum_congr rfl (fun l hl => by rw [e l hl])
  have he : ∑ l ∈ range n, ktErr (τ l) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m =
      ∑ l ∈ range n, ktErr (if l < n then τ l else 1) (t l) q0 q1 q2 c K xa xb ε εA δ η j R m :=
    Finset.sum_congr rfl (fun l hl => by rw [e l hl])
  have hf : (fun x => ∑ l ∈ range n, (t l).eval (τ l) x) =
      fun x => ∑ l ∈ range n, (t l).eval (if l < n then τ l else 1) x := by
    funext x
    exact Finset.sum_congr rfl (fun l hl => by rw [e l hl])
  rw [hv, he, hf]
  exact h

/-- The scheduled remainder's rem integral: explicit value and error ledger. -/
noncomputable def schedRemVal (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) : ℂ :=
  ∑ l ∈ range L,
    (ktVal |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l) q0 q1 q2 c K
        xa xb ε εA δ η j R m +
      ktVal |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l) q0 q1 q2 c K
        xa xb ε εA δ η j R m)

noncomputable def schedRemErr (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) : ℝ :=
  ∑ l ∈ range L,
    (ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm1 s0 n0 l) q0 q1 q2 c K
        xa xb ε εA δ η j R m +
      ktErr |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| (lvTerm2 s0 l) q0 q1 q2 c K
        xa xb ε εA δ η j R m)

theorem schedRem_value (s0 : RecipState) (n0 L : ℕ) (q0 q1 q2 c K xa xb ε εA δ η : ℝ)
    (j R m : ℕ) (hτ : ∀ l < L, 0 < |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|)
    (hK : 0 < K) (hxab : xa ≤ xb) (hε : 0 < ε) (hεA : 0 < εA) (hδ : 0 < δ) (hη : 0 < η) :
    ‖remI c K j xa xb q0 q1 q2
        (schedRem s0 n0 (fun l => mordellK |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)|) L) -
      schedRemVal s0 n0 L q0 q1 q2 c K xa xb ε εA δ η j R m‖ ≤
      schedRemErr s0 n0 L q0 q1 q2 c K xa xb ε εA δ η j R m := by
  set τl : ℕ → ℝ := fun l => |(schedLevel (schedStates s0 l)).τ' (schedStates s0 l)| with hτl
  have hf : schedRem s0 n0 (fun l => mordellK (τl l)) L = fun x =>
      (∑ l ∈ range L, (lvTerm1 s0 n0 l).eval (τl l) x) +
        ∑ l ∈ range L, (lvTerm2 s0 l).eval (τl l) x := by
    funext x
    rw [schedRem_explicit, Finset.sum_add_distrib]
  rw [hf]
  have hc : ∀ (t : ℕ → KTd), Continuous fun x => ∑ l ∈ range L, (t l).eval (τl l) x := by
    intro t
    exact continuous_finsetSum _ (fun l hl => by
      rw [KTd.eval_eq]; exact ktW_continuous _ _ (hτ l (Finset.mem_range.1 hl)) _ _ _ _ _ _)
  rw [remI_add c K j xa xb q0 q1 q2 _ _ (hc _) (hc _)]
  have h1 := ktsum_value τl (lvTerm1 s0 n0) L q0 q1 q2 c K xa xb ε εA δ η j R m hτ hK hxab hε hεA hδ hη
  have h2 := ktsum_value τl (lvTerm2 s0) L q0 q1 q2 c K xa xb ε εA δ η j R m hτ hK hxab hε hεA hδ hη
  unfold schedRemVal schedRemErr
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib]
  calc _ = ‖(remI c K j xa xb q0 q1 q2 (fun x => ∑ l ∈ range L, (lvTerm1 s0 n0 l).eval (τl l) x) -
        ∑ l ∈ range L, ktVal (τl l) (lvTerm1 s0 n0 l) q0 q1 q2 c K xa xb ε εA δ η j R m) +
        (remI c K j xa xb q0 q1 q2 (fun x => ∑ l ∈ range L, (lvTerm2 s0 l).eval (τl l) x) -
        ∑ l ∈ range L, ktVal (τl l) (lvTerm2 s0 l) q0 q1 q2 c K xa xb ε εA δ η j R m)‖ := by
        congr 1; ring
    _ ≤ _ := (norm_add_le _ _).trans (add_le_add h1 h2)

end ThreeTen
end DirichletDivisor
