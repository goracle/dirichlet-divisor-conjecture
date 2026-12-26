module

public import DirichletDivisor.FrequencyLocalized.QuadXMoment
public import Mathlib.Algebra.Polynomial.Eval.Defs

@[expose] public section

set_option linter.style.whitespace false

/-!
# The moment coefficients are polynomials in the outer variable (WP2)

With `p(y) = u + v y` affine in the outer variable `y`, `momA p(y) κ r`, `momC p(y) κ w r`, `momD p(y) κ r`
are polynomials in `y` of degree `≤ r`.  Hence `∫ T(y) M_r(α + s y) dy` is a finite combination of
polynomially weighted outer integrals, each of the shape already handled by the ray/Airy machinery.
-/

open Polynomial

namespace DirichletDivisor
namespace ThreeTen

/-- `f` is a polynomial of degree `≤ d` in `y`. -/
def PolyLe (d : ℕ) (f : ℝ → ℂ) : Prop :=
  ∃ P : Polynomial ℂ, P.natDegree ≤ d ∧ ∀ y : ℝ, f y = P.eval (y : ℂ)

theorem PolyLe.mono {d d' : ℕ} {f : ℝ → ℂ} (h : PolyLe d f) (hd : d ≤ d') : PolyLe d' f := by
  obtain ⟨P, hP, hf⟩ := h
  exact ⟨P, hP.trans hd, hf⟩

theorem PolyLe.add {d : ℕ} {f g : ℝ → ℂ} (hf : PolyLe d f) (hg : PolyLe d g) :
    PolyLe d (fun y => f y + g y) := by
  obtain ⟨P, hP, hf⟩ := hf
  obtain ⟨Q, hQ, hg⟩ := hg
  exact ⟨P + Q, (natDegree_add_le _ _).trans (max_le hP hQ), fun y => by simp [hf y, hg y]⟩

theorem PolyLe.const_mul {d : ℕ} {f : ℝ → ℂ} (c : ℂ) (hf : PolyLe d f) :
    PolyLe d (fun y => c * f y) := by
  obtain ⟨P, hP, hf⟩ := hf
  refine ⟨Polynomial.C c * P, ?_, fun y => by simp [hf y]⟩
  exact (natDegree_C_mul_le c P).trans hP

theorem PolyLe.affine_mul {d : ℕ} {f : ℝ → ℂ} (u v : ℂ) (hf : PolyLe d f) :
    PolyLe (d + 1) (fun y => (u + v * (y : ℂ)) * f y) := by
  obtain ⟨P, hP, hf⟩ := hf
  refine ⟨(Polynomial.C u + Polynomial.C v * Polynomial.X) * P, ?_, fun y => by simp [hf y]⟩
  calc ((Polynomial.C u + Polynomial.C v * Polynomial.X) * P).natDegree
      ≤ (Polynomial.C u + Polynomial.C v * Polynomial.X).natDegree + P.natDegree :=
        natDegree_mul_le
    _ ≤ 1 + d := by
        refine add_le_add ?_ hP
        refine (natDegree_add_le _ _).trans (max_le (by simp) ?_)
        exact (natDegree_C_mul_le v X).trans (by simp)
    _ = d + 1 := by ring

theorem PolyLe.const (d : ℕ) (c : ℂ) : PolyLe d (fun _ => c) :=
  ⟨Polynomial.C c, by simp, fun y => by simp⟩

/-- `momA`, `momC`, `momD` along an affine `p(y) = u + v y` are polynomials of degree `≤ r`. -/
theorem momA_poly (u v κ : ℂ) : ∀ r : ℕ,
    PolyLe r (fun y : ℝ => momA (u + v * (y : ℂ)) κ r) ∧
      PolyLe (r + 1) (fun y : ℝ => momA (u + v * (y : ℂ)) κ (r + 1)) := by
  intro r
  induction r with
  | zero =>
    refine ⟨by simpa [momA] using PolyLe.const 0 1, ?_⟩
    simpa [momA] using (PolyLe.const 0 (1 : ℂ)).affine_mul u v
  | succ r ih =>
    refine ⟨ih.2, ?_⟩
    have h1 := ih.2.affine_mul u v
    have h2 := (ih.1.mono (Nat.le_succ r) |>.mono (Nat.le_succ (r + 1))).const_mul (((r + 1 : ℕ) : ℂ) * κ)
    have := (h1.mono le_rfl).add (h2.mono (by omega))
    simpa [momA, mul_assoc, add_comm] using this

theorem momC_poly (u v κ w : ℂ) : ∀ r : ℕ,
    PolyLe r (fun y : ℝ => momC (u + v * (y : ℂ)) κ w r) ∧
      PolyLe (r + 1) (fun y : ℝ => momC (u + v * (y : ℂ)) κ w (r + 1)) := by
  intro r
  induction r with
  | zero =>
    refine ⟨by simpa [momC] using PolyLe.const 0 0, ?_⟩
    simpa [momC] using PolyLe.const 1 (-κ)
  | succ r ih =>
    refine ⟨ih.2, ?_⟩
    have h1 := ih.2.affine_mul u v
    have h2 := (ih.1.mono (by omega : r ≤ r + 1 + 1)).const_mul (((r + 1 : ℕ) : ℂ) * κ)
    have h3 := PolyLe.const (r + 1 + 1) (-(κ * w ^ (r + 1)))
    have := ((h1.mono le_rfl).add (h2.mono le_rfl)).add h3
    simpa [momC, sub_eq_add_neg, mul_assoc, add_comm, add_left_comm] using this

theorem momD_poly (u v κ : ℂ) : ∀ r : ℕ,
    PolyLe r (fun y : ℝ => momD (u + v * (y : ℂ)) κ r) ∧
      PolyLe (r + 1) (fun y : ℝ => momD (u + v * (y : ℂ)) κ (r + 1)) := by
  intro r
  induction r with
  | zero =>
    refine ⟨by simpa [momD] using PolyLe.const 0 0, ?_⟩
    simpa [momD] using PolyLe.const 1 κ
  | succ r ih =>
    refine ⟨ih.2, ?_⟩
    have h1 := ih.2.affine_mul u v
    have h2 := (ih.1.mono (by omega : r ≤ r + 1 + 1)).const_mul (((r + 1 : ℕ) : ℂ) * κ)
    have := (h1.mono le_rfl).add (h2.mono le_rfl)
    simpa [momD, mul_assoc, add_comm] using this

end ThreeTen
end DirichletDivisor
