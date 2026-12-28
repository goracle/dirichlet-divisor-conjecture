import DirichletDivisor.FrequencyLocalized.SchedRat
import DirichletDivisor.FrequencyLocalized.CoefWinNom

/-!
# `MomSize` constructors and size bounds for the boundary-term phase data
-/

namespace DirichletDivisor
namespace ThreeTen

/-- `MomSize` for a negative quadratic coefficient `y < 0` of bounded height (`β = -y`). -/
theorem momSize_neg {p h : ℕ} {y α xa xb : ℝ} (hy : RatH h y) (hneg : y < 0) (hh : h ≤ p)
    (hα : |α| ≤ 2 ^ p) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) : MomSize p α (-y) xa xb := by
  have hne : y ≠ 0 := hneg.ne
  have h1 := (hy.mono hh).inv_abs_le hne
  have h2 := (hy.mono hh).abs_le
  rw [abs_of_neg hneg] at h1 h2
  exact ⟨by linarith, h1, h2, hα, hxa, hxb⟩

/-- `MomSize` for a positive quadratic coefficient `y > 0`. -/
theorem momSize_pos {p h : ℕ} {y α xa xb : ℝ} (hy : RatH h y) (hpos : 0 < y) (hh : h ≤ p)
    (hα : |α| ≤ 2 ^ p) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) : MomSize p α y xa xb := by
  have hne : y ≠ 0 := hpos.ne'
  have h1 := (hy.mono hh).inv_abs_le hne
  have h2 := (hy.mono hh).abs_le
  rw [abs_of_pos hpos] at h1 h2
  exact ⟨hpos, h1, h2, hα, hxa, hxb⟩

/-- `MomSize` for the `η` call (`β = -(-η)`). -/
theorem momSize_eta {p t : ℕ} {η α xa xb : ℝ} (hη : 0 < η) (hη1 : η ≤ 1) (hinv : 1 / η ≤ 2 ^ t)
    (ht : t ≤ p) (hα : |α| ≤ 2 ^ p) (hxa : |xa| ≤ 2 ^ p) (hxb : |xb| ≤ 2 ^ p) :
    MomSize p α (-(-η)) xa xb := by
  rw [neg_neg]
  refine ⟨hη, hinv.trans (pow_le_pow_right₀ (by norm_num) ht), ?_, hα, hxa, hxb⟩
  exact hη1.trans (one_le_pow₀ (by norm_num))

/-- Size of `bdA1` from the sizes of its inputs. -/
theorem bdA1_abs_le (τ β u xa : ℝ) (b i : ℕ) (hτ : 0 < τ) (hi : i < b) (q t X : ℕ)
    (hτi : 1 / τ ≤ 2 ^ t) (hβ : |β| ≤ 2 ^ q) (hu : |u| ≤ 2 ^ X) (hb : (b : ℝ) ≤ 2 ^ X)
    (hxa : |xa| ≤ 2 ^ X) : |bdA1 τ β u xa b i| ≤ 2 ^ (2 * q + t + X + 4) := by
  unfold bdA1 bdA2
  have hX : (1 : ℝ) ≤ 2 ^ X := one_le_pow₀ (by norm_num)
  have hq : (1 : ℝ) ≤ 2 ^ q := one_le_pow₀ (by norm_num)
  have hib : (i : ℝ) ≤ b := by exact_mod_cast hi.le
  have hb0 : (0 : ℝ) ≤ b := Nat.cast_nonneg _
  have hinner : |(u - b + i) + 1 / 2| ≤ 3 * 2 ^ X := by
    have := abs_le.1 hu
    rw [abs_le]; constructor <;> nlinarith
  have hinv : 1 / (4 * τ) ≤ 2 ^ t := by
    have : 1 / (4 * τ) = (1 / τ) / 4 := by field_simp
    rw [this]; linarith [(by positivity : (0 : ℝ) ≤ 1 / τ)]
  have hinv0 : (0 : ℝ) ≤ 1 / (4 * τ) := by positivity
  have t1 : |(-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ)| ≤ 2 ^ (q + t + X + 3) := by
    rw [show (-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ) = -(2 * β * ((u - b + i) + 1 / 2)) * (1 / (4 * τ)) by ring]
    rw [abs_mul, abs_neg, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
      abs_of_pos (by positivity : (0 : ℝ) < 1 / (4 * τ))]
    calc 2 * |β| * |(u - b + i) + 1 / 2| * (1 / (4 * τ)) ≤ 2 * 2 ^ q * (3 * 2 ^ X) * 2 ^ t :=
          mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left hβ (by norm_num)) hinner (abs_nonneg _) (by positivity))
            hinv hinv0 (by positivity)
      _ ≤ 2 ^ (q + t + X + 3) := by
          have e : (2 : ℝ) ^ (q + t + X + 3) = 8 * (2 ^ q * 2 ^ t * 2 ^ X) := by
            rw [pow_add, pow_add, pow_add]; ring
          have hM : 0 < (2 : ℝ) ^ q * 2 ^ t * 2 ^ X := by positivity
          rw [e]; nlinarith
  have t2 : |2 * (-(β ^ 2) / (4 * τ)) * xa| ≤ 2 ^ (2 * q + t + X + 1) := by
    rw [show 2 * (-(β ^ 2) / (4 * τ)) * xa = -(2 * β ^ 2 * xa * (1 / (4 * τ))) by ring]
    rw [abs_neg, abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
      abs_of_pos (by positivity : (0 : ℝ) < 1 / (4 * τ)), abs_pow]
    calc 2 * |β| ^ 2 * |xa| * (1 / (4 * τ)) ≤ 2 * (2 ^ q) ^ 2 * 2 ^ X * 2 ^ t :=
          mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) hβ 2) (by norm_num)) hxa
            (abs_nonneg _) (by positivity)) hinv hinv0 (by positivity)
      _ = 2 ^ (2 * q + t + X + 1) := by
          have e : (2 : ℝ) ^ (2 * q + t + X + 1) = 2 * ((2 ^ q) ^ 2 * 2 ^ t * 2 ^ X) := by
            rw [pow_add, pow_add, pow_add, pow_succ, pow_mul']; ring
          rw [e]; ring
  have : |(-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ) - 2 * (-(β ^ 2) / (4 * τ)) * xa| ≤
      2 ^ (q + t + X + 3) + 2 ^ (2 * q + t + X + 1) := by
    calc _ ≤ |(-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ)| + |2 * (-(β ^ 2) / (4 * τ)) * xa| := abs_sub _ _
      _ ≤ _ := add_le_add t1 t2
  refine this.trans ?_
  have e1 : (2 : ℝ) ^ (q + t + X + 3) ≤ 2 ^ (2 * q + t + X + 3) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have e2 : (2 : ℝ) ^ (2 * q + t + X + 1) ≤ 2 ^ (2 * q + t + X + 3) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have e3 : (2 : ℝ) ^ (2 * q + t + X + 4) = 2 * 2 ^ (2 * q + t + X + 3) := by rw [pow_succ]; ring
  rw [e3]; linarith

/-- Size of `bdR1` from the sizes of its inputs. -/
theorem bdR1_abs_le (τ β u xa : ℝ) (b i : ℕ) (hτ : 0 < τ) (hi : i < b) (q t X : ℕ)
    (hτi : 1 / τ ≤ 2 ^ t) (hβ : |β| ≤ 2 ^ q) (hu : |u| ≤ 2 ^ X) (hb : (b : ℝ) ≤ 2 ^ X)
    (hxa : |xa| ≤ 2 ^ X) : |bdR1 τ β u xa b i| ≤ 2 ^ (2 * q + t + X + 4) := by
  unfold bdR1
  have hX : (1 : ℝ) ≤ 2 ^ X := one_le_pow₀ (by norm_num)
  have hq : (1 : ℝ) ≤ 2 ^ q := one_le_pow₀ (by norm_num)
  have hib : (i : ℝ) ≤ b := by exact_mod_cast hi.le
  have hb0 : (0 : ℝ) ≤ b := Nat.cast_nonneg _
  have hinner : |(u - b + i) + 1 / 2| ≤ 3 * 2 ^ X := by
    have := abs_le.1 hu
    rw [abs_le]; constructor <;> nlinarith
  have hinv : 1 / (4 * τ) ≤ 2 ^ t := by
    have : 1 / (4 * τ) = (1 / τ) / 4 := by field_simp
    rw [this]; linarith [(by positivity : (0 : ℝ) ≤ 1 / τ)]
  have hinv0 : (0 : ℝ) ≤ 1 / (4 * τ) := by positivity
  have t1 : |(-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ)| ≤ 2 ^ (q + t + X + 3) := by
    rw [show (-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ) = -(2 * β * ((u - b + i) + 1 / 2)) * (1 / (4 * τ)) by ring]
    rw [abs_mul, abs_neg, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
      abs_of_pos (by positivity : (0 : ℝ) < 1 / (4 * τ))]
    calc 2 * |β| * |(u - b + i) + 1 / 2| * (1 / (4 * τ)) ≤ 2 * 2 ^ q * (3 * 2 ^ X) * 2 ^ t :=
          mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left hβ (by norm_num)) hinner (abs_nonneg _) (by positivity))
            hinv hinv0 (by positivity)
      _ ≤ 2 ^ (q + t + X + 3) := by
          have e : (2 : ℝ) ^ (q + t + X + 3) = 8 * (2 ^ q * 2 ^ t * 2 ^ X) := by
            rw [pow_add, pow_add, pow_add]; ring
          have hM : 0 < (2 : ℝ) ^ q * 2 ^ t * 2 ^ X := by positivity
          rw [e]; nlinarith
  have t2 : |2 * (-(β ^ 2) / (4 * τ)) * xa| ≤ 2 ^ (2 * q + t + X + 1) := by
    rw [show 2 * (-(β ^ 2) / (4 * τ)) * xa = -(2 * β ^ 2 * xa * (1 / (4 * τ))) by ring]
    rw [abs_neg, abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2),
      abs_of_pos (by positivity : (0 : ℝ) < 1 / (4 * τ)), abs_pow]
    calc 2 * |β| ^ 2 * |xa| * (1 / (4 * τ)) ≤ 2 * (2 ^ q) ^ 2 * 2 ^ X * 2 ^ t :=
          mul_le_mul (mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) hβ 2) (by norm_num)) hxa
            (abs_nonneg _) (by positivity)) hinv hinv0 (by positivity)
      _ = 2 ^ (2 * q + t + X + 1) := by
          have e : (2 : ℝ) ^ (2 * q + t + X + 1) = 2 * ((2 ^ q) ^ 2 * 2 ^ t * 2 ^ X) := by
            rw [pow_add, pow_add, pow_add, pow_succ, pow_mul']; ring
          rw [e]; ring
  have : |-((-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ)) - 2 * (-(β ^ 2) / (4 * τ)) * xa| ≤
      2 ^ (q + t + X + 3) + 2 ^ (2 * q + t + X + 1) := by
    calc _ ≤ |-((-(2 * β * ((u - b + i) + 1 / 2))) / (4 * τ))| + |2 * (-(β ^ 2) / (4 * τ)) * xa| := abs_sub _ _
      _ ≤ _ := add_le_add (by rw [abs_neg]; exact t1) t2
  refine this.trans ?_
  have e1 : (2 : ℝ) ^ (q + t + X + 3) ≤ 2 ^ (2 * q + t + X + 3) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have e2 : (2 : ℝ) ^ (2 * q + t + X + 1) ≤ 2 ^ (2 * q + t + X + 3) :=
    pow_le_pow_right₀ (by norm_num) (by omega)
  have e3 : (2 : ℝ) ^ (2 * q + t + X + 4) = 2 * 2 ^ (2 * q + t + X + 3) := by rw [pow_succ]; ring
  rw [e3]; linarith

end ThreeTen
end DirichletDivisor
