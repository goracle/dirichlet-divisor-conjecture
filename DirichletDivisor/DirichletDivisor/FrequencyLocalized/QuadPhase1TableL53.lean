module

public import DirichletDivisor.FrequencyLocalized.L53TotalCost
public import DirichletDivisor.FrequencyLocalized.QuadPhase1TableForm

@[expose] public section

set_option linter.style.whitespace false

/-!
# Phase 1 table entries via the polylog Lemma 5.3 evaluator (risk R8)

Replaces the near-partition evaluator (piece count linear in `|t|`) in the Phase 1 tables by the
leaf-list evaluator `l53Value` of `l53_total_eval`: for every `t` (in particular `t = K`) the table
entry is within `η` of `(α'^(l+1))⁻¹ · l53Value …` with at most `7(⌊log₂ n0⌋+1)+1` far leaves and one
near leaf, bounds recorded in `L53Bounds`.
-/

open intervalIntegral

namespace DirichletDivisor
namespace ThreeTen

/-- Size data of a leaf list from `l53_total_eval`. -/
def L53Bounds (R η0 t w z : ℝ) (n l c : ℕ) (fl : List FarLeaf) (nl : Option NearLeaf) : Prop :=
  fl.length ≤ 7 * (Nat.log 2 n + 1) + 1 ∧
  (∀ f ∈ fl, FarLeafOK w z l η0 f ∧ f.n ≤ n) ∧
  (∀ f ∈ nl, NearLeafOK R η0 t w z l c f ∧ f.n ≤ 8 ∧ |t - (f.p : ℝ)| < 16)

theorem phase1_table_entry_neg_l53 (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : αG < 0)
    (i l : ℕ) (t w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    let α' : ℝ := -(αG / 2 ^ i)
    let a : ℝ := a0 - αG / 2 ^ i * h
    let R : ℝ := |α'| * (|w| + |z|)
    ∃ (fl : List FarLeaf) (nl : Option NearLeaf),
      L53Bounds R (min 1 (|α'| ^ (l + 1) * η) / (7 * ((Nat.log 2 n0 : ℝ) + 1) + 1))
        (t / α') (α' * w) (α' * z) n0 l c fl nl ∧
      ‖l53G (fun y => phase1G (thetaG0 n0 a0 αG b0) i (y - h)) l t w z -
        ((((α' : ℂ) ^ (l + 1))⁻¹) * l53Value a b0 (t / α') (α' * w) (α' * z) l fl nl)‖ ≤ η := by
  intro α' a R
  have h2 : (2 : ℝ) ^ i ≠ 0 := by positivity
  have hα' : α' ≠ 0 := by
    have : αG / 2 ^ i ≠ 0 := div_ne_zero hα.ne h2
    simpa [α'] using this
  have hneg : 0 < α' := by
    have : αG / 2 ^ i < 0 := div_neg_of_neg_of_pos hα (by positivity)
    simp only [α']; linarith
  have hpow : 0 < |α'| ^ (l + 1) := by positivity
  have hwz' : α' * w ≤ α' * z := by nlinarith
  have hR : ∀ x ∈ Set.Icc (α' * w) (α' * z), |x| ≤ R := by
    intro x hx
    have h1 : |x| ≤ max |α' * z| |α' * w| := by
      rw [abs_le]; constructor
      · have := neg_abs_le (α' * w); have := le_max_right |α' * z| |α' * w|; linarith [hx.1]
      · have := le_abs_self (α' * z); have := le_max_left |α' * z| |α' * w|; linarith [hx.2]
    refine h1.trans ?_
    simp only [R, abs_mul]
    refine max_le ?_ ?_ <;> nlinarith [abs_nonneg α', abs_nonneg z, abs_nonneg w]
  have hηt : 0 < min 1 (|α'| ^ (l + 1) * η) := lt_min one_pos (by positivity)
  obtain ⟨fl, nl, hlen, hfl, hnl, hacc⟩ := l53_total_eval a b0 (t / α') (α' * w) (α' * z) R l n0 hn0
    hwz' hR (min 1 (|α'| ^ (l + 1) * η)) hηt (min_le_left _ _) c
  refine ⟨fl, nl, ⟨hlen, hfl, hnl⟩, ?_⟩
  rw [l53G_theta_eq_obj n0 a0 αG b0 h i l hα.ne t w z]
  have hobj : l53Obj n0 l a b0 (t / α') (α' * w) (α' * z) =
      ∫ x in (α' * w)..(α' * z), quadSumF n0 a b0 x *
        (((x : ℂ)) ^ l * unitPhase ((t / α') * x)) := rfl
  simp only [α'] at hobj ⊢
  rw [hobj]
  have hn : ‖(((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹‖ * (|α'| ^ (l + 1) * η) = η := by
    rw [norm_inv, norm_pow, Complex.norm_real, Real.norm_eq_abs]
    have : |(-(αG / 2 ^ i) : ℝ)| = |α'| := rfl
    rw [this]; field_simp
  have key : ‖(∫ x in (α' * w)..(α' * z), quadSumF n0 a b0 x *
        (((x : ℂ)) ^ l * unitPhase ((t / α') * x))) -
      l53Value a b0 (t / α') (α' * w) (α' * z) l fl nl‖ ≤ |α'| ^ (l + 1) * η :=
    hacc.trans (min_le_right _ _)
  calc _ = ‖(((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹‖ * ‖(∫ x in (α' * w)..(α' * z),
        quadSumF n0 a b0 x * (((x : ℂ)) ^ l * unitPhase ((t / α') * x))) -
        l53Value a b0 (t / α') (α' * w) (α' * z) l fl nl‖ := by
        rw [← norm_mul]; congr 1; ring
    _ ≤ _ := by rw [← hn]; exact mul_le_mul_of_nonneg_left key (norm_nonneg _)

/-- One table family (piece `[w, z]`, shift `h`, level `i`) as leaf-list evaluators, for every
`(y, l)`. -/
theorem phase1_table_family_neg_l53 (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : αG < 0) (i : ℕ)
    (w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ (T : ℝ → ℕ → ℂ) (fl : ℝ → ℕ → List FarLeaf) (nl : ℝ → ℕ → Option NearLeaf),
      (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * h) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w)
          ((-(αG / 2 ^ i)) * z) l (fl y l) (nl y l)) ∧
      (∀ y l, L53Bounds (|(-(αG / 2 ^ i))| * (|w| + |z|))
        (min 1 (|(-(αG / 2 ^ i))| ^ (l + 1) * η) / (7 * ((Nat.log 2 n0 : ℝ) + 1) + 1))
        (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z) n0 l c (fl y l) (nl y l)) ∧
      ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - h)) l y w z - T y l‖ ≤ η := by
  have H := fun (y : ℝ) (l : ℕ) => phase1_table_entry_neg_l53 n0 hn0 a0 αG b0 h hα i l y w z hwz η hη c
  simp only at H
  choose fl nl hb hacc using H
  exact ⟨fun y l => ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
      l53Value (a0 - αG / 2 ^ i * h) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w)
        ((-(αG / 2 ^ i)) * z) l (fl y l) (nl y l), fl, nl, fun _ _ => rfl, hb, hacc⟩

/-- Leaf bounds of one table entry. -/
def TblBounds (n0 : ℕ) (αG : ℝ) (i : ℕ) (η : ℝ) (c : ℕ) (w z y : ℝ) (l : ℕ)
    (fl : List FarLeaf) (nl : Option NearLeaf) : Prop :=
  L53Bounds (|(-(αG / 2 ^ i))| * (|w| + |z|))
    (min 1 (|(-(αG / 2 ^ i))| ^ (l + 1) * η) / (7 * ((Nat.log 2 n0 : ℝ) + 1) + 1))
    (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w) ((-(αG / 2 ^ i)) * z) n0 l c fl nl

/-- **The three Phase 1 table families as leaf-list evaluators**, at every level `i`, shift `y` and
moment order `l`. -/
theorem phase1_tables_l53_neg (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 : ℝ) (hα : αG < 0) (r : ℕ)
    (ηf ηe : ℕ → ℝ) (hη : ∀ i ≤ r, 0 < ηf i ∧ 0 < ηe i) (c : ℕ) :
    ∃ (T Te₁ Te₃ : ℕ → ℝ → ℕ → ℂ)
      (fl0 fl1 fl2 : ℕ → ℝ → ℕ → List FarLeaf) (nl0 nl1 nl2 : ℕ → ℝ → ℕ → Option NearLeaf),
      (∀ i y l, T i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * (1 / 2)) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4))
          ((-(αG / 2 ^ i)) * (3 / 4)) l (fl0 i y l) (nl0 i y l)) ∧
      (∀ i y l, Te₁ i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (-1 / 2))
          ((-(αG / 2 ^ i)) * (-1 / 4)) l (fl1 i y l) (nl1 i y l)) ∧
      (∀ i y l, Te₃ i y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * 0) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * (1 / 4))
          ((-(αG / 2 ^ i)) * (1 / 2)) l (fl2 i y l) (nl2 i y l)) ∧
      (∀ i ≤ r, ∀ y l, TblBounds n0 αG i (ηf i) c (1 / 4) (3 / 4) y l (fl0 i y l) (nl0 i y l)) ∧
      (∀ i ≤ r, ∀ y l, TblBounds n0 αG i (ηe i) c (-1 / 2) (-1 / 4) y l (fl1 i y l) (nl1 i y l)) ∧
      (∀ i ≤ r, ∀ y l, TblBounds n0 αG i (ηe i) c (1 / 4) (1 / 2) y l (fl2 i y l) (nl2 i y l)) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - 1 / 2)) l y (1 / 4) (3 / 4)
          - T i y l‖ ≤ ηf i) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (-1 / 2) (-1 / 4) - Te₁ i y l‖
          ≤ ηe i) ∧
      (∀ i ≤ r, ∀ y l, ‖l53G (phase1G (thetaG0 n0 a0 αG b0) i) l y (1 / 4) (1 / 2) - Te₃ i y l‖
          ≤ ηe i) := by
  classical
  have fam : ∀ (h w z : ℝ), w ≤ z → ∀ (ηs : ℕ → ℝ), (∀ i ≤ r, 0 < ηs i) → ∀ i,
      ∃ (T : ℝ → ℕ → ℂ) (fl : ℝ → ℕ → List FarLeaf) (nl : ℝ → ℕ → Option NearLeaf),
      (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
        l53Value (a0 - αG / 2 ^ i * h) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w)
          ((-(αG / 2 ^ i)) * z) l (fl y l) (nl y l)) ∧
      (i ≤ r → (∀ y l, TblBounds n0 αG i (ηs i) c w z y l (fl y l) (nl y l)) ∧
        ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - h)) l y w z - T y l‖ ≤ ηs i) := by
    intro h w z hwz ηs hηs i
    by_cases hi : i ≤ r
    · obtain ⟨T, fl, nl, hT, hb, hacc⟩ := phase1_table_family_neg_l53 n0 hn0 a0 αG b0 h hα i w z hwz
        (ηs i) (hηs i hi) c
      exact ⟨T, fl, nl, hT, fun _ => ⟨hb, hacc⟩⟩
    · obtain ⟨T, fl, nl, hT, -, -⟩ := phase1_table_family_neg_l53 n0 hn0 a0 αG b0 h hα i w z hwz
        1 one_pos c
      exact ⟨T, fl, nl, hT, fun h => absurd h hi⟩
  choose T0 fl0 nl0 hT0 hA0 using fam (1 / 2) (1 / 4) (3 / 4) (by norm_num) ηf
    (fun i hi => (hη i hi).1)
  choose T1 fl1 nl1 hT1 hA1 using fam 0 (-1 / 2) (-1 / 4) (by norm_num) ηe
    (fun i hi => (hη i hi).2)
  choose T3 fl3 nl3 hT3 hA3 using fam 0 (1 / 4) (1 / 2) (by norm_num) ηe
    (fun i hi => (hη i hi).2)
  exact ⟨T0, T1, T3, fl0, fl1, fl3, nl0, nl1, nl3, hT0, hT1, hT3,
    fun i hi y l => (hA0 i hi).1 y l, fun i hi y l => (hA1 i hi).1 y l,
    fun i hi y l => (hA3 i hi).1 y l,
    fun i hi y l => (hA0 i hi).2 y l, fun i hi y l => by simpa using (hA1 i hi).2 y l,
    fun i hi y l => by simpa using (hA3 i hi).2 y l⟩

/-- `T` is a leaf-list evaluator table for the piece `[w, z]`, shift `h`, level `i`, accuracy `η`:
at every `(y, l)` it equals `(α'^(l+1))⁻¹ · l53Value …` with leaf lists obeying `TblBounds`. -/
def IsL53Table (n0 : ℕ) (a0 αG b0 h w z : ℝ) (i : ℕ) (η : ℝ) (c : ℕ) (T : ℝ → ℕ → ℂ) : Prop :=
  ∃ (fl : ℝ → ℕ → List FarLeaf) (nl : ℝ → ℕ → Option NearLeaf),
    (∀ y l, T y l = ((((-(αG / 2 ^ i) : ℝ) : ℂ) ^ (l + 1))⁻¹) *
      l53Value (a0 - αG / 2 ^ i * h) b0 (y / (-(αG / 2 ^ i))) ((-(αG / 2 ^ i)) * w)
        ((-(αG / 2 ^ i)) * z) l (fl y l) (nl y l)) ∧
    ∀ y l, TblBounds n0 αG i η c w z y l (fl y l) (nl y l)

theorem phase1_table_family_neg_l53' (n0 : ℕ) (hn0 : 2 ≤ n0) (a0 αG b0 h : ℝ) (hα : αG < 0) (i : ℕ)
    (w z : ℝ) (hwz : w ≤ z) (η : ℝ) (hη : 0 < η) (c : ℕ) :
    ∃ T : ℝ → ℕ → ℂ, IsL53Table n0 a0 αG b0 h w z i η c T ∧
      ∀ y l, ‖l53G (fun x => phase1G (thetaG0 n0 a0 αG b0) i (x - h)) l y w z - T y l‖ ≤ η := by
  obtain ⟨T, fl, nl, hT, hb, hacc⟩ := phase1_table_family_neg_l53 n0 hn0 a0 αG b0 h hα i w z hwz η hη c
  exact ⟨T, ⟨fl, nl, hT, hb⟩, hacc⟩

end ThreeTen
end DirichletDivisor
