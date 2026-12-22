module

public import DirichletDivisor.FrequencyLocalized.QuadIbp
public import DirichletDivisor.FrequencyLocalized.QuadAiryPolyWeight

@[expose] public section


namespace DirichletDivisor
namespace ThreeTen

/-- **One I1 boundary term, fully evaluated.**  With weight `y^j e(φ(y))`, the `y`-integral of the
boundary term `k_r(x0) ψ(x0)` at `α := α1 - θ y` equals `(c_r/2πi) Σ coef' u ∫ airyPhaseTerm (u+j)`
for the shifted phase `(η3 - θ x0, η0 + α1 x0 - β x0²)`, up to an explicit Taylor error. -/
theorem quad_bdy_y_eval (c η4 η3 η0 α1 θ β x0 a b Y : ℝ) (hab : a ≤ b)
    (hα : α1 - 2 * β * x0 ≠ 0) (hθ : |θ| = 1) (hy : ∀ y ∈ Set.Icc a b, |y| ≤ Y)
    (hY0 : 0 ≤ Y) (hY : Y ≤ |α1 - 2 * β * x0| / 2) (r m j : ℕ) :
    ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) -
          (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) * ∑ u ∈ Finset.range m',
            coef' u * ∫ y in a..b,
              airyPhaseTerm c η4 (η3 + (-(θ * x0))) (η0 + (α1 * x0 - β * x0 ^ 2)) (u + j) y‖ ≤
        (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
          (Y ^ j * (((2 * r + 1 : ℕ) : ℝ) * (4 / |α1 - 2 * β * x0|) ^ (2 * r + 1 - 1) *
            (2 * (Y / |α1 - 2 * β * x0|) ^ m / |α1 - 2 * β * x0|)))) * (b - a) := by
  obtain ⟨m', coef', h⟩ := airy_boundary_y_eval c η4 η3 η0 (-(θ * x0)) (α1 * x0 - β * x0 ^ 2)
    a b (α1 - 2 * β * x0) θ Y (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) hab hα hθ hy hY0 hY
    (2 * r + 1) m j
  refine ⟨m', coef', ?_⟩
  have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y =
      ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
          (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    intro y
    unfold quadBdy
    rw [quad_boundary_term_eq]
  simp_rw [hpt]
  exact h

/-- Explicit Taylor-error constant of one boundary term (without the factor `b - a`). -/
noncomputable def quadI1TermErr (β α1 Y x0 : ℝ) (j m r : ℕ) : ℝ :=
  ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
    (Y ^ j * (((2 * r + 1 : ℕ) : ℝ) * (4 / |α1 - 2 * β * x0|) ^ (2 * r + 1 - 1) *
      (2 * (Y / |α1 - 2 * β * x0|) ^ m / |α1 - 2 * β * x0|)))

/-- The (5.27)-combination that approximates one boundary term. -/
noncomputable def quadI1Approx (c η4 η3 η0 α1 θ β x0 a b : ℝ) (j r m' : ℕ) (coef' : ℕ → ℂ) : ℂ :=
  (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)) * ∑ u ∈ Finset.range m',
    coef' u * ∫ y in a..b,
      airyPhaseTerm c η4 (η3 + (-(θ * x0))) (η0 + (α1 * x0 - β * x0 ^ 2)) (u + j) y

/-- **Full I1 reduction.**  The weighted I1 integral `∫ y^j e(φ) · ∫₀ʷ ψ` equals
`Σ_{r<R} (-1)^r (Approx_w − Approx_0)` (finite combinations of (5.27) integrals) up to the
`x`-expansion remainder plus the Taylor errors of the `2R` boundary terms.  Integrability of the
`y`-integrands is a hypothesis. -/
theorem quad_I1_full (c η4 η3 η0 α1 θ β w Y δ a b : ℝ) (j R m : ℕ) (hθ : |θ| = 1)
    (hab : a ≤ b) (ha : 0 ≤ a) (hbY : b ≤ Y) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hα : δ + Y + 2 * |β| * w ≤ |α1|)
    (hαw : α1 - 2 * β * w ≠ 0) (hYw : Y ≤ |α1 - 2 * β * w| / 2)
    (hα0 : α1 - 2 * β * 0 ≠ 0) (hY0' : Y ≤ |α1 - 2 * β * 0| / 2)
    (hyb : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y)
    (hi1 : IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) MeasureTheory.volume a b)
    (hi2 : IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b)
    (hiw : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y)
      MeasureTheory.volume a b)
    (hi0 : ∀ r ∈ Finset.range R, IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y)
      MeasureTheory.volume a b) :
    ∃ (mw m0 : ℕ → ℕ) (cw c0 : ℕ → ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
        Y ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) +
          ∑ r ∈ Finset.range R,
            (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) := by
  have hW : ∀ r : ℕ, ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
        quadI1Approx c η4 η3 η0 α1 θ β w a b j r m' coef'‖ ≤ quadI1TermErr β α1 Y w j m r * (b - a) :=
    fun r => quad_bdy_y_eval c η4 η3 η0 α1 θ β w a b Y hab hαw hθ hyb hY0 hYw r m j
  have hZ : ∀ r : ℕ, ∃ (m' : ℕ) (coef' : ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
        quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r m' coef'‖ ≤ quadI1TermErr β α1 Y 0 j m r * (b - a) :=
    fun r => quad_bdy_y_eval c η4 η3 η0 α1 θ β 0 a b Y hab hα0 hθ hyb hY0 hY0' r m j
  choose mw cw hW using hW
  choose m0 c0 hZ using hZ
  refine ⟨mw, m0, cw, c0, ?_⟩
  have hwt : ∀ y ∈ Set.Icc a b, ‖(y : ℂ) ^ j * airyPhase c η4 η3 η0 y‖ ≤ Y ^ j := by
    intro y hyI
    rw [norm_mul, norm_pow, Complex.norm_real, Real.norm_eq_abs, airyPhase_norm, mul_one]
    exact pow_le_pow_left₀ (abs_nonneg y) (hyb y hyI) j
  have h1 := quad_I1_expansion α1 θ β w Y δ (Y ^ j) a b
    (fun y => (y : ℂ) ^ j * airyPhase c η4 η3 η0 y) (le_of_eq hθ) hab ha hbY hw hδ hα R hwt hi1 hi2
  rw [quad_S_integral_split α1 θ β w a b _ R hiw hi0] at h1
  set Sx : ℂ := ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) with hSx
  have h2 : ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
      (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
        quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
      ∑ r ∈ Finset.range R,
        (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) := by
    rw [hSx, ← Finset.sum_sub_distrib]
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum ?_)
    intro r _
    have e : (-1 : ℂ) ^ r * ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
          quadBdy α1 θ β w r y) -
        ∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
        (-1 : ℂ) ^ r * (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
          quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r)) =
        (-1 : ℂ) ^ r *
          (((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y) -
              quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r)) -
            ((∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))) := by ring
    rw [e, norm_mul, norm_pow, norm_neg, norm_one, one_pow, one_mul]
    calc _ ≤ _ := norm_sub_le _ _
      _ ≤ quadI1TermErr β α1 Y w j m r * (b - a) + quadI1TermErr β α1 Y 0 j m r * (b - a) :=
          add_le_add (hW r) (hZ r)
      _ = _ := by ring
  have h3 : ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) - Sx‖ +
        ‖Sx - ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
            quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ := by
    refine le_trans (le_of_eq ?_) (norm_add_le _ _)
    congr 1
    ring
  linarith

/-- Interval integrability of a weighted boundary term, from continuity once the affine
denominator `(α1 - 2βx0) - θ y` does not vanish on `[a,b]`. Discharges `hiw`/`hi0` in
`quad_I1_full`. -/
theorem quad_bdy_integrable (c η4 η3 η0 α1 θ β x0 a b : ℝ) (j r : ℕ) (hab : a ≤ b)
    (hne : ∀ y ∈ Set.Icc a b, (α1 - 2 * β * x0) - θ * y ≠ 0) :
    IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y)
      MeasureTheory.volume a b := by
  have hcne : ∀ y ∈ Set.Icc a b,
      (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ)) ≠ 0 := by
    intro y hy h
    apply hne y hy
    exact_mod_cast h
  have hfun : (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) =
      fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
          (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    funext y
    unfold quadBdy
    rw [quad_boundary_term_eq]
  rw [hfun]
  refine ContinuousOn.intervalIntegrable ?_
  rw [Set.uIcc_of_le hab]
  have h1 : ContinuousOn (fun y : ℝ => (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^
      (2 * r + 1)) (Set.Icc a b) :=
    ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) _
  have h2 : Continuous (fun y : ℝ => Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    fun_prop
  have h3 : Continuous (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y)) :=
    (by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).mul (airyPhase_continuous c η4 η3 η0)
  exact h3.continuousOn.mul ((continuousOn_const.mul h1).mul h2.continuousOn)

/-- Continuity of a weighted boundary term on `[a,b]` when the affine denominator does not vanish. -/
theorem quad_bdy_continuousOn (c η4 η3 η0 α1 θ β x0 a b : ℝ) (j r : ℕ) (hab : a ≤ b)
    (hne : ∀ y ∈ Set.Icc a b, (α1 - 2 * β * x0) - θ * y ≠ 0) :
    ContinuousOn
      (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y)
      (Set.Icc a b) := by
  have hcne : ∀ y ∈ Set.Icc a b,
      (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ)) ≠ 0 := by
    intro y hy h
    apply hne y hy
    exact_mod_cast h
  have hfun : (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β x0 r y) =
      fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        (quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I) *
          (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^ (2 * r + 1) *
          Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
            ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    funext y
    unfold quadBdy
    rw [quad_boundary_term_eq]
  rw [hfun]
  have h1 : ContinuousOn (fun y : ℝ => (1 / (((α1 - 2 * β * x0 : ℝ) : ℂ) - (θ : ℂ) * (y : ℂ))) ^
      (2 * r + 1)) (Set.Icc a b) :=
    ContinuousOn.pow (ContinuousOn.div continuousOn_const (by fun_prop) hcne) _
  have h2 : Continuous (fun y : ℝ => Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
      ((((-(θ * x0) : ℝ)) : ℂ) * (y : ℂ) + (((α1 * x0 - β * x0 ^ 2 : ℝ)) : ℂ)))) := by
    fun_prop
  have h3 : Continuous (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y)) :=
    (by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).mul (airyPhase_continuous c η4 η3 η0)
  exact h3.continuousOn.mul ((continuousOn_const.mul h1).mul h2.continuousOn)

/-- Integrability of the whole weighted expansion `wt · S_R` (discharges `hi2` of `quad_I1_full`). -/
theorem quad_S_integrable (c η4 η3 η0 α1 θ β w a b : ℝ) (j R : ℕ) (hab : a ≤ b)
    (hnew : ∀ y ∈ Set.Icc a b, (α1 - 2 * β * w) - θ * y ≠ 0)
    (hne0 : ∀ y ∈ Set.Icc a b, (α1 - 2 * β * 0) - θ * y ≠ 0) :
    IntervalIntegrable
      (fun y => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)))
      MeasureTheory.volume a b := by
  have hpt : ∀ y : ℝ, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
          (quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r w *
              quadPhase (α1 - θ * y) β (w : ℂ) -
            quadIbpK (α1 - θ * y) β (quadIbpH (α1 - θ * y) β) r 0 *
              quadPhase (α1 - θ * y) β ((0 : ℝ) : ℂ)) =
      ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
        (((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β w r y -
          ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) * quadBdy α1 θ β 0 r y) := by
    intro y
    rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro r _
    unfold quadBdy
    ring
  simp_rw [hpt]
  refine ContinuousOn.intervalIntegrable ?_
  rw [Set.uIcc_of_le hab]
  refine continuousOn_finsetSum _ (fun r _ => ?_)
  exact continuousOn_const.mul
    ((quad_bdy_continuousOn c η4 η3 η0 α1 θ β w a b j r hab hnew).sub
      (quad_bdy_continuousOn c η4 η3 η0 α1 θ β 0 a b j r hab hne0))

/-- Integrability of the weighted inner `x`-integral (discharges `hi1` of `quad_I1_full`):
the parametric integral `y ↦ ∫₀ʷ ψ(α1 - θ y; x) dx` is continuous because `ψ` is jointly
continuous. -/
theorem quad_inner_integrable (c η4 η3 η0 α1 θ β w a b : ℝ) (j : ℕ) (hab : a ≤ b) :
    IntervalIntegrable
      (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
        ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ))
      MeasureTheory.volume a b := by
  have hjoint : Continuous (fun p : ℝ × ℝ => quadPhase (α1 - θ * p.1) β (p.2 : ℂ)) := by
    unfold quadPhase
    fun_prop
  have hpar : Continuous (fun y : ℝ => ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) :=
    intervalIntegral.continuous_parametric_intervalIntegral_of_continuous
      (f := fun y x => quadPhase (α1 - θ * y) β (x : ℂ)) hjoint continuous_const
  have h3 : Continuous (fun y : ℝ => ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y)) :=
    (by fun_prop : Continuous fun y : ℝ => (y : ℂ) ^ j).mul (airyPhase_continuous c η4 η3 η0)
  exact (h3.mul hpar).intervalIntegrable _ _

/-- The affine denominator `(α1 - 2βx0) - θ y` stays away from zero on the I1 box. -/
theorem quad_denom_ne_zero (α1 θ β x0 y Y w δ : ℝ) (hθ : |θ| ≤ 1) (hy0 : 0 ≤ y) (hyY : y ≤ Y)
    (hx0 : 0 ≤ x0) (hxw : x0 ≤ w) (hδ : 0 < δ) (hα : δ + Y + 2 * |β| * w ≤ |α1|) :
    (α1 - 2 * β * x0) - θ * y ≠ 0 := by
  intro h
  have hb := quad_D_lower_box α1 θ β y x0 Y w δ hθ hy0 hyY hx0 hxw hα
  have hc : ((α1 - θ * y : ℝ) : ℂ) - 2 * (β : ℂ) * (x0 : ℂ) =
      (((α1 - 2 * β * x0) - θ * y : ℝ) : ℂ) := by push_cast; ring
  rw [hc, h] at hb
  simp at hb
  linarith

/-- **Full I1 reduction, integrability discharged.** Same as `quad_I1_full`, with the four
integrability hypotheses removed. -/
theorem quad_I1_full' (c η4 η3 η0 α1 θ β w Y δ a b : ℝ) (j R m : ℕ) (hθ : |θ| = 1)
    (hab : a ≤ b) (ha : 0 ≤ a) (hbY : b ≤ Y) (hw : 0 ≤ w) (hδ : 0 < δ)
    (hα : δ + Y + 2 * |β| * w ≤ |α1|)
    (hαw : α1 - 2 * β * w ≠ 0) (hYw : Y ≤ |α1 - 2 * β * w| / 2)
    (hα0 : α1 - 2 * β * 0 ≠ 0) (hY0' : Y ≤ |α1 - 2 * β * 0| / 2)
    (hyb : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) :
    ∃ (mw m0 : ℕ → ℕ) (cw c0 : ℕ → ℕ → ℂ),
      ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
            ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
          ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
            (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
              quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤
        Y ^ j * (‖quadIbpC β R‖ / δ ^ (2 * R) * w) * (b - a) +
          ∑ r ∈ Finset.range R,
            (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) := by
  have hne : ∀ x0 : ℝ, 0 ≤ x0 → x0 ≤ w → ∀ y ∈ Set.Icc a b, (α1 - 2 * β * x0) - θ * y ≠ 0 :=
    fun x0 h0 h1 y hy => quad_denom_ne_zero α1 θ β x0 y Y w δ (le_of_eq hθ) (le_trans ha hy.1)
      (le_trans hy.2 hbY) h0 h1 hδ hα
  exact quad_I1_full c η4 η3 η0 α1 θ β w Y δ a b j R m hθ hab ha hbY hw hδ hα hαw hYw hα0 hY0' hyb
    hY0 (quad_inner_integrable c η4 η3 η0 α1 θ β w a b j hab)
    (quad_S_integrable c η4 η3 η0 α1 θ β w a b j R hab (hne w hw le_rfl) (hne 0 le_rfl hw))
    (fun r _ => quad_bdy_integrable c η4 η3 η0 α1 θ β w a b j r hab (hne w hw le_rfl))
    (fun r _ => quad_bdy_integrable c η4 η3 η0 α1 θ β 0 a b j r hab (hne 0 le_rfl hw))

/-- `m`-independent constant of the Taylor error of one boundary term. -/
noncomputable def quadI1TermK (β α1 Y x0 : ℝ) (j r : ℕ) : ℝ :=
  ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
    (Y ^ j * (((2 * r + 1 : ℕ) : ℝ) * (4 / |α1 - 2 * β * x0|) ^ (2 * r + 1 - 1) *
      (2 / |α1 - 2 * β * x0|)))

theorem quadI1TermK_nonneg (β α1 Y x0 : ℝ) (j r : ℕ) (hY0 : 0 ≤ Y) :
    0 ≤ quadI1TermK β α1 Y x0 j r := by
  unfold quadI1TermK
  positivity

/-- The Taylor error of a boundary term is `K · 2^{-m}` once `Y ≤ |α1 - 2βx0|/2`. -/
theorem quadI1TermErr_le (β α1 Y x0 : ℝ) (j m r : ℕ) (hY0 : 0 ≤ Y) (hα : α1 - 2 * β * x0 ≠ 0)
    (hY : Y ≤ |α1 - 2 * β * x0| / 2) :
    quadI1TermErr β α1 Y x0 j m r ≤ quadI1TermK β α1 Y x0 j r * (1 / 2) ^ m := by
  have hap : 0 < |α1 - 2 * β * x0| := abs_pos.2 hα
  have hratio : Y / |α1 - 2 * β * x0| ≤ 1 / 2 := by
    rw [div_le_iff₀ hap]; linarith
  have hpow : (Y / |α1 - 2 * β * x0|) ^ m ≤ (1 / 2) ^ m :=
    pow_le_pow_left₀ (by positivity) hratio m
  unfold quadI1TermErr quadI1TermK
  have e : ‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
      (Y ^ j * (((2 * r + 1 : ℕ) : ℝ) * (4 / |α1 - 2 * β * x0|) ^ (2 * r + 1 - 1) *
        (2 * (Y / |α1 - 2 * β * x0|) ^ m / |α1 - 2 * β * x0|))) =
      (‖quadIbpC β r / (2 * (Real.pi : ℂ) * Complex.I)‖ *
        (Y ^ j * (((2 * r + 1 : ℕ) : ℝ) * (4 / |α1 - 2 * β * x0|) ^ (2 * r + 1 - 1) *
          (2 / |α1 - 2 * β * x0|)))) * (Y / |α1 - 2 * β * x0|) ^ m := by ring
  rw [e]
  exact mul_le_mul_of_nonneg_left hpow (by positivity)

/-- **Choice of the Taylor order `m`.**  For any `ε > 0` there is `m` making the total Taylor
error of the `2R` boundary terms at most `ε`. -/
theorem exists_taylor_order (β α1 Y w : ℝ) (j R : ℕ) (a b ε : ℝ) (hε : 0 < ε) (hab : a ≤ b)
    (hY0 : 0 ≤ Y) (hαw : α1 - 2 * β * w ≠ 0) (hYw : Y ≤ |α1 - 2 * β * w| / 2)
    (hα0 : α1 - 2 * β * 0 ≠ 0) (hY0' : Y ≤ |α1 - 2 * β * 0| / 2) :
    ∃ m : ℕ, ∑ r ∈ Finset.range R,
      (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) ≤ ε := by
  set Kt : ℝ := ∑ r ∈ Finset.range R,
    (quadI1TermK β α1 Y w j r + quadI1TermK β α1 Y 0 j r) * (b - a) with hKt
  have hKt0 : 0 ≤ Kt := by
    rw [hKt]
    refine Finset.sum_nonneg (fun r _ => ?_)
    exact mul_nonneg (add_nonneg (quadI1TermK_nonneg _ _ _ _ _ _ hY0)
      (quadI1TermK_nonneg _ _ _ _ _ _ hY0)) (sub_nonneg.mpr hab)
  obtain ⟨m, hm⟩ := exists_pow_lt_of_lt_one (by positivity : 0 < ε / (Kt + 1))
    (by norm_num : (1 / 2 : ℝ) < 1)
  refine ⟨m, ?_⟩
  have hle : ∑ r ∈ Finset.range R,
      (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a) ≤
      Kt * (1 / 2) ^ m := by
    rw [hKt, Finset.sum_mul]
    refine Finset.sum_le_sum (fun r _ => ?_)
    have h1 := quadI1TermErr_le β α1 Y w j m r hY0 hαw hYw
    have h2 := quadI1TermErr_le β α1 Y 0 j m r hY0 hα0 hY0'
    have hba : 0 ≤ b - a := sub_nonneg.mpr hab
    calc (quadI1TermErr β α1 Y w j m r + quadI1TermErr β α1 Y 0 j m r) * (b - a)
        ≤ (quadI1TermK β α1 Y w j r * (1 / 2) ^ m + quadI1TermK β α1 Y 0 j r * (1 / 2) ^ m) *
            (b - a) := mul_le_mul_of_nonneg_right (add_le_add h1 h2) hba
      _ = (quadI1TermK β α1 Y w j r + quadI1TermK β α1 Y 0 j r) * (b - a) * (1 / 2) ^ m := by ring
  refine hle.trans ?_
  have hpos : 0 < Kt + 1 := by linarith
  have h3 : (1 / 2 : ℝ) ^ m * (Kt + 1) < ε := by
    have := mul_lt_mul_of_pos_right hm hpos
    rwa [div_mul_cancel₀ _ hpos.ne'] at this
  nlinarith [pow_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) m]

/-- **I1 reduction to error `2ε`.**  For every `ε > 0` there are an expansion order `R` and a Taylor
order `m` such that, for any admissible `δ` (`4R|β| ≤ πδ²` and the box bound), the weighted I1
integral is a finite combination of (5.27) integrals up to `2ε`. -/
theorem quad_I1_eps (c η4 η3 η0 α1 θ β w Y a b ε : ℝ) (j : ℕ) (hθ : |θ| = 1)
    (hab : a ≤ b) (ha : 0 ≤ a) (hbY : b ≤ Y) (hw : 0 ≤ w) (hε : 0 < ε)
    (hαw : α1 - 2 * β * w ≠ 0) (hYw : Y ≤ |α1 - 2 * β * w| / 2)
    (hα0 : α1 - 2 * β * 0 ≠ 0) (hY0' : Y ≤ |α1 - 2 * β * 0| / 2)
    (hyb : ∀ y ∈ Set.Icc a b, |y| ≤ Y) (hY0 : 0 ≤ Y) :
    ∃ R m : ℕ, ∀ δ : ℝ, 0 < δ → 4 * (R : ℝ) * |β| ≤ Real.pi * δ ^ 2 →
      δ + Y + 2 * |β| * w ≤ |α1| →
      ∃ (mw m0 : ℕ → ℕ) (cw c0 : ℕ → ℕ → ℂ),
        ‖(∫ y in a..b, ((y : ℂ) ^ j * airyPhase c η4 η3 η0 y) *
              ∫ x in (0 : ℝ)..w, quadPhase (α1 - θ * y) β (x : ℂ)) -
            ∑ r ∈ Finset.range R, (-1 : ℂ) ^ r *
              (quadI1Approx c η4 η3 η0 α1 θ β w a b j r (mw r) (cw r) -
                quadI1Approx c η4 η3 η0 α1 θ β 0 a b j r (m0 r) (c0 r))‖ ≤ 2 * ε := by
  obtain ⟨R, hR⟩ := exists_expansion_order β Y w a b ε hε hY0 hw hab (j := j)
  obtain ⟨m, hm⟩ := exists_taylor_order β α1 Y w j R a b ε hε hab hY0 hαw hYw hα0 hY0'
  refine ⟨R, m, fun δ hδ hδR hbox => ?_⟩
  obtain ⟨mw, m0, cw, c0, h⟩ := quad_I1_full' c η4 η3 η0 α1 θ β w Y δ a b j R m hθ hab ha hbY hw
    hδ hbox hαw hYw hα0 hY0' hyb hY0
  exact ⟨mw, m0, cw, c0, by linarith [hR δ hδ hδR]⟩

end ThreeTen
end DirichletDivisor
