module

public import DirichletDivisor.Sladkey.Spine
public import DirichletDivisor.Sladkey.Count

@[expose] public section

set_option linter.style.whitespace false

open Finset

/-!
# Sladkey: the upper bound, conditional on (S), (K) and the spine injection

Formalizes `spine_accounting.pdf`, Lemma 2 and Theorem 1, with the three inputs the cube
leaves unproved (or proved elsewhere) taken as explicit hypotheses:

* **(K)** curvature window: for every fallback `i`, `κlo ≤ κ_i = D^(3/2)/√n` and `D ≤ Nn`
  (`Nn` stands for `N = (κhi √n)^(2/3)`, rounded up to a natural number);
* **(S)** span law: `work ≤ A / (b₁ b₂ max(b₁,b₂))` with `A ≤ cA · √n · (b₃/a₃)^(3/2)`
  (the note has `cA = √2`);
* **spine injection**: `σ : ι → (primitive vector index) × Bool`, injective on the fallback set,
  landing in `pairs Nn`, with `a·b = m`.  (Fallbacks are leaves, and nodes sharing a vector form a
  path, so each `(vector, position)` carries at most one fallback; proved in the next file.)

Conclusion (`fallback_work_bound`): total fallback work `≤ (20 cA/κlo) · Nn (1 + ½ ln Nn)`.
With `cA = √2` this is the note's `20√2/κlo · N (1 + ½ ln N)`.

Here "work" is whatever per-fallback quantity `(S)` bounds (the smaller axis `min(w,h)`).
-/

namespace DirichletDivisor
namespace Sladkey

/-- Curvature `κ = D^(3/2) / √n`. -/
noncomputable def curv (n : ℕ) (F : Farey) : ℝ :=
  (F.D : ℝ) * Real.sqrt (F.D : ℝ) / Real.sqrt (n : ℝ)

/-- Summand of the spine sum: `√(N/(ab)) + 3` for the index `⟨b, a⟩`. -/
noncomputable def gW (N : ℕ) (x : Σ _ : ℕ, ℕ) : ℝ :=
  Real.sqrt ((N : ℝ) / ((x.2 : ℝ) * (x.1 : ℝ))) + 3

/-! ### Real-variable lemmas -/

/-- Square-root bookkeeping: `√n · (b₃/a₃)^(3/2) · κ = b₃³` when `κ = D^(3/2)/√n`, `D = a₃ b₃`. -/
theorem curv_identity (a b s κ : ℝ) (ha : 0 < a) (hb : 0 < b) (hs : 0 < s)
    (hκ : κ = a * b * Real.sqrt (a * b) / s) :
    s * ((b / a) * Real.sqrt (b / a)) * κ = b ^ 3 := by
  obtain ⟨x, hx, rfl⟩ : ∃ x : ℝ, 0 < x ∧ a = x ^ 2 :=
    ⟨Real.sqrt a, Real.sqrt_pos.2 ha, (Real.sq_sqrt ha.le).symm⟩
  obtain ⟨y, hy, rfl⟩ : ∃ y : ℝ, 0 < y ∧ b = y ^ 2 :=
    ⟨Real.sqrt b, Real.sqrt_pos.2 hb, (Real.sq_sqrt hb.le).symm⟩
  have h1 : Real.sqrt (x ^ 2 * y ^ 2) = x * y := by
    rw [show x ^ 2 * y ^ 2 = (x * y) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  have h2 : Real.sqrt (y ^ 2 / x ^ 2) = y / x := by
    rw [show y ^ 2 / x ^ 2 = (y / x) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  have hx' := hx.ne'
  have hy' := hy.ne'
  have hs' := hs.ne'
  rw [h2, hκ, h1]
  field_simp

/-- Lemma 2 in product form: `w · κ · b₁b₂ ≤ 2 cA (b₁+b₂)²`, i.e. `w ≤ 2cA (R+2+1/R)/κ`. -/
theorem work_product_bound (w A cA s κ a3 b1 b2 : ℝ)
    (hb1 : 0 < b1) (hb2 : 0 < b2) (ha3 : 0 < a3) (hs : 0 < s) (hκ0 : 0 < κ)
    (hκ : κ = a3 * (b1 + b2) * Real.sqrt (a3 * (b1 + b2)) / s)
    (hw : 0 ≤ w)
    (hS : w ≤ A / (b1 * b2 * max b1 b2))
    (hA : A ≤ cA * s * (((b1 + b2) / a3) * Real.sqrt ((b1 + b2) / a3))) :
    w * κ * (b1 * b2) ≤ 2 * cA * (b1 + b2) ^ 2 := by
  have hb3 : 0 < b1 + b2 := by linarith
  have hmax : (b1 + b2) / 2 ≤ max b1 b2 := by
    rcases le_total b1 b2 with h | h
    · rw [max_eq_right h]; linarith
    · rw [max_eq_left h]; linarith
  have hmaxpos : 0 < max b1 b2 := lt_max_of_lt_left hb1
  have hP : 0 < b1 * b2 * max b1 b2 := by positivity
  have h1 : w * (b1 * b2 * max b1 b2) ≤ A := (le_div_iff₀ hP).1 hS
  have hid := curv_identity a3 (b1 + b2) s κ ha3 hb3 hs hκ
  have h2 : A * κ ≤ cA * (b1 + b2) ^ 3 := by
    calc A * κ ≤ (cA * s * (((b1 + b2) / a3) * Real.sqrt ((b1 + b2) / a3))) * κ :=
          mul_le_mul_of_nonneg_right hA hκ0.le
      _ = cA * (s * (((b1 + b2) / a3) * Real.sqrt ((b1 + b2) / a3)) * κ) := by ring
      _ = cA * (b1 + b2) ^ 3 := by rw [hid]
  have h3 : w * κ * (b1 * b2 * max b1 b2) ≤ cA * (b1 + b2) ^ 3 := by
    calc w * κ * (b1 * b2 * max b1 b2) = (w * (b1 * b2 * max b1 b2)) * κ := by ring
      _ ≤ A * κ := mul_le_mul_of_nonneg_right h1 hκ0.le
      _ ≤ cA * (b1 + b2) ^ 3 := h2
  have hwκ : 0 ≤ w * κ := mul_nonneg hw hκ0.le
  have h4 : w * κ * (b1 * b2 * ((b1 + b2) / 2)) ≤ w * κ * (b1 * b2 * max b1 b2) := by
    apply mul_le_mul_of_nonneg_left _ hwκ
    exact mul_le_mul_of_nonneg_left hmax (by positivity)
  have h5 : (w * κ * (b1 * b2)) * (b1 + b2) ≤ (2 * cA * (b1 + b2) ^ 2) * (b1 + b2) := by
    nlinarith [h3, h4]
  exact le_of_mul_le_mul_right h5 hb3

/-- `(u+v)²/(uv) ≤ √(N/m) + 3` from `u ≤ v`, `v² m ≤ D u²`, `D ≤ N`. -/
theorem beta_le (u v m D N : ℝ) (hu : 0 < u) (huv : u ≤ v) (hm : 0 < m)
    (h1 : v ^ 2 * m ≤ D * u ^ 2) (hDN : D ≤ N) :
    (u + v) ^ 2 / (u * v) ≤ Real.sqrt (N / m) + 3 := by
  have hv : 0 < v := lt_of_lt_of_le hu huv
  have hsq : (v / u) ^ 2 ≤ N / m := by
    rw [div_pow, div_le_div_iff₀ (by positivity) hm]
    nlinarith [mul_le_mul_of_nonneg_right hDN (sq_nonneg u)]
  have hvu : v / u ≤ Real.sqrt (N / m) := by
    calc v / u = Real.sqrt ((v / u) ^ 2) := (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt (N / m) := Real.sqrt_le_sqrt hsq
  have hu1 : u / v ≤ 1 := (div_le_one hv).2 huv
  have hexp : (u + v) ^ 2 / (u * v) = u / v + 2 + v / u := by
    field_simp
    ring
  rw [hexp]
  linarith

/-! ### Farey-level versions -/

namespace Farey

variable (F : Farey)

theorem b1_pos (hp : 0 < F.p) : 0 < F.b1 := by
  refine Nat.pos_of_ne_zero fun h0 => ?_
  simp [p, h0] at hp

theorem b2_pos (hq : 0 < F.q) : 0 < F.b2 := by
  refine Nat.pos_of_ne_zero fun h0 => ?_
  simp [q, h0] at hq

theorem m_pos (hp : 0 < F.p) (hq : 0 < F.q) : 0 < F.m := by
  unfold m; exact lt_min hp hq

theorem a3_pos : 0 < F.a3 := by
  have := F.a1_pos
  unfold a3; omega

theorem D_cast : (F.D : ℝ) = (F.a3 : ℝ) * ((F.b1 : ℝ) + F.b2) := by
  unfold D a3; push_cast; ring

theorem b3_cast : (F.b3 : ℝ) = (F.b1 : ℝ) + F.b2 := by
  unfold b3; push_cast; ring

/-- `(b₁+b₂)²/(b₁b₂) ≤ √(N/m) + 3` whenever `D ≤ N` (Lemma 1 + the `R + 2 + 1/R ≤ R + 3` step). -/
theorem beta_bound (hp : 0 < F.p) (hq : 0 < F.q) (N : ℕ) (hDN : F.D ≤ N) :
    ((F.b1 : ℝ) + F.b2) ^ 2 / ((F.b1 : ℝ) * F.b2) ≤ Real.sqrt ((N : ℝ) / F.m) + 3 := by
  have hb1 := F.b1_pos hp
  have hb2 := F.b2_pos hq
  have hb1' : (0 : ℝ) < F.b1 := by exact_mod_cast hb1
  have hb2' : (0 : ℝ) < F.b2 := by exact_mod_cast hb2
  have hm : (0 : ℝ) < F.m := by exact_mod_cast F.m_pos hp hq
  have hDN' : (F.D : ℝ) ≤ N := by exact_mod_cast hDN
  rcases le_total F.p F.q with h | h
  · have hmp : F.m = F.p := min_eq_left h
    have key := F.denom_ratio_sq_left hp
    have hle : (F.b1 : ℝ) ≤ F.b2 := by exact_mod_cast F.b1_le_b2_of_p_le_q h
    exact beta_le (F.b1 : ℝ) F.b2 F.m F.D N hb1' hle hm
      (by rw [hmp]; exact_mod_cast key) hDN'
  · have hmq : F.m = F.q := min_eq_right h
    have key := F.denom_ratio_sq_right
    have hle : (F.b2 : ℝ) ≤ F.b1 := by exact_mod_cast F.b2_le_b1_of_q_le_p hq h
    have := beta_le (F.b2 : ℝ) F.b1 F.m F.D N hb2' hle hm
      (by rw [hmq]; exact_mod_cast key) hDN'
    have e : ((F.b2 : ℝ) + F.b1) ^ 2 / ((F.b2 : ℝ) * F.b1)
        = ((F.b1 : ℝ) + F.b2) ^ 2 / ((F.b1 : ℝ) * F.b2) := by ring
    rw [e] at this
    exact this

end Farey

/-! ### The fallback-work bound -/

/-- **Theorem 1 (conditional).**  See the module docstring for the three hypotheses. -/
theorem fallback_work_bound {ι : Type*} (S : Finset ι) (F : ι → Farey) (work : ι → ℕ)
    (n Nn : ℕ) (κlo cA : ℝ) (hκlo : 0 < κlo) (hcA : 0 ≤ cA) (hn : 0 < n) (hN : 1 ≤ Nn)
    (hp : ∀ i ∈ S, 0 < (F i).p) (hq : ∀ i ∈ S, 0 < (F i).q)
    -- (K): curvature window
    (hK : ∀ i ∈ S, κlo ≤ curv n (F i) ∧ (F i).D ≤ Nn)
    -- (S): span law
    (hS : ∀ i ∈ S, ∃ A : ℝ,
      (work i : ℝ) ≤ A / (((F i).b1 : ℝ) * ((F i).b2 : ℝ) * max ((F i).b1 : ℝ) ((F i).b2 : ℝ)) ∧
      A ≤ cA * Real.sqrt (n : ℝ) *
        ((((F i).b3 : ℝ) / ((F i).a3 : ℝ)) * Real.sqrt (((F i).b3 : ℝ) / ((F i).a3 : ℝ))))
    -- spine-path injection
    (σ : ι → (Σ _ : ℕ, ℕ) × Bool) (hσ : Set.InjOn σ S)
    (hσmem : ∀ i ∈ S, (σ i).1 ∈ pairs Nn)
    (hσm : ∀ i ∈ S, (σ i).1.2 * (σ i).1.1 = (F i).m) :
    (∑ i ∈ S, (work i : ℝ)) ≤ (20 * cA / κlo) * ((Nn : ℝ) * (1 + Real.log (Nn : ℝ) / 2)) := by
  -- per-fallback bound
  have node : ∀ i ∈ S, (work i : ℝ) ≤ (2 * cA / κlo) * gW Nn (σ i).1 := by
    intro i hi
    obtain ⟨hκ1, hD⟩ := hK i hi
    obtain ⟨A, hw, hA⟩ := hS i hi
    have hs : (0 : ℝ) < Real.sqrt (n : ℝ) := Real.sqrt_pos.2 (by exact_mod_cast hn)
    have hκ0 : 0 < curv n (F i) := lt_of_lt_of_le hκlo hκ1
    have hb1 : (0 : ℝ) < (F i).b1 := by exact_mod_cast (F i).b1_pos (hp i hi)
    have hb2 : (0 : ℝ) < (F i).b2 := by exact_mod_cast (F i).b2_pos (hq i hi)
    have ha3 : (0 : ℝ) < (F i).a3 := by exact_mod_cast (F i).a3_pos
    rw [(F i).b3_cast] at hA
    have hκ : curv n (F i) = ((F i).a3 : ℝ) * (((F i).b1 : ℝ) + (F i).b2) *
        Real.sqrt (((F i).a3 : ℝ) * (((F i).b1 : ℝ) + (F i).b2)) / Real.sqrt (n : ℝ) := by
      unfold curv
      rw [(F i).D_cast]
    have prod := work_product_bound (work i : ℝ) A cA (Real.sqrt (n : ℝ)) (curv n (F i))
      ((F i).a3 : ℝ) ((F i).b1 : ℝ) ((F i).b2 : ℝ) hb1 hb2 ha3 hs hκ0 hκ
      (Nat.cast_nonneg _) hw hA
    have hβ := (F i).beta_bound (hp i hi) (hq i hi) Nn hD
    have mcast : ((F i).m : ℝ) = ((σ i).1.2 : ℝ) * ((σ i).1.1 : ℝ) := by
      have := hσm i hi
      exact_mod_cast this.symm
    have hg : gW Nn (σ i).1 = Real.sqrt ((Nn : ℝ) / ((F i).m : ℝ)) + 3 := by
      unfold gW; rw [mcast]
    have hb12 : 0 < ((F i).b1 : ℝ) * (F i).b2 := by positivity
    have e1 : (work i : ℝ) * curv n (F i)
        ≤ 2 * cA * (((F i).b1 : ℝ) + (F i).b2) ^ 2 / (((F i).b1 : ℝ) * (F i).b2) :=
      (le_div_iff₀ hb12).2 prod
    have e2 : 2 * cA * (((F i).b1 : ℝ) + (F i).b2) ^ 2 / (((F i).b1 : ℝ) * (F i).b2)
        ≤ 2 * cA * (Real.sqrt ((Nn : ℝ) / ((F i).m : ℝ)) + 3) := by
      have : 2 * cA * (((F i).b1 : ℝ) + (F i).b2) ^ 2 / (((F i).b1 : ℝ) * (F i).b2)
          = 2 * cA * ((((F i).b1 : ℝ) + (F i).b2) ^ 2 / (((F i).b1 : ℝ) * (F i).b2)) := by ring
      rw [this]
      exact mul_le_mul_of_nonneg_left hβ (by positivity)
    have e3 : (work i : ℝ) ≤ 2 * cA * (Real.sqrt ((Nn : ℝ) / ((F i).m : ℝ)) + 3) / curv n (F i) :=
      (le_div_iff₀ hκ0).2 (e1.trans e2)
    have e4 : 2 * cA * (Real.sqrt ((Nn : ℝ) / ((F i).m : ℝ)) + 3) / curv n (F i)
        ≤ 2 * cA * (Real.sqrt ((Nn : ℝ) / ((F i).m : ℝ)) + 3) / κlo :=
      div_le_div_of_nonneg_left (by positivity) hκlo hκ1
    calc (work i : ℝ) ≤ 2 * cA * (Real.sqrt ((Nn : ℝ) / ((F i).m : ℝ)) + 3) / κlo :=
          e3.trans e4
      _ = (2 * cA / κlo) * gW Nn (σ i).1 := by rw [hg]; ring
  -- the Bool factor
  have prodsum : ∑ y ∈ pairs Nn ×ˢ (Finset.univ : Finset Bool), gW Nn y.1
      = 2 * ∑ x ∈ pairs Nn, gW Nn x := by
    rw [Finset.sum_product, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    show ∑ _y : Bool, gW Nn x = 2 * gW Nn x
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_bool, nsmul_eq_mul]
    norm_num
  have hsp : ∑ x ∈ pairs Nn, gW Nn x ≤ 5 * (Nn : ℝ) * (1 + Real.log (Nn : ℝ) / 2) :=
    spine_sum_bound Nn hN
  have hcoef : 0 ≤ 2 * cA / κlo := by positivity
  calc ∑ i ∈ S, (work i : ℝ) ≤ ∑ i ∈ S, (2 * cA / κlo) * gW Nn (σ i).1 :=
        Finset.sum_le_sum node
    _ = (2 * cA / κlo) * ∑ i ∈ S, gW Nn (σ i).1 := by rw [Finset.mul_sum]
    _ = (2 * cA / κlo) * ∑ y ∈ S.image σ, gW Nn y.1 := by rw [Finset.sum_image hσ]
    _ ≤ (2 * cA / κlo) * ∑ y ∈ pairs Nn ×ˢ (Finset.univ : Finset Bool), gW Nn y.1 := by
        apply mul_le_mul_of_nonneg_left _ hcoef
        apply Finset.sum_le_sum_of_subset_of_nonneg
        · intro y hy
          obtain ⟨i, hi, rfl⟩ := Finset.mem_image.1 hy
          exact Finset.mem_product.2 ⟨hσmem i hi, Finset.mem_univ _⟩
        · intro y _ _
          exact add_nonneg (Real.sqrt_nonneg _) (by norm_num)
    _ = (2 * cA / κlo) * (2 * ∑ x ∈ pairs Nn, gW Nn x) := by rw [prodsum]
    _ ≤ (2 * cA / κlo) * (2 * (5 * (Nn : ℝ) * (1 + Real.log (Nn : ℝ) / 2))) := by
        apply mul_le_mul_of_nonneg_left _ hcoef
        linarith
    _ = (20 * cA / κlo) * ((Nn : ℝ) * (1 + Real.log (Nn : ℝ) / 2)) := by ring

end Sladkey
end DirichletDivisor
