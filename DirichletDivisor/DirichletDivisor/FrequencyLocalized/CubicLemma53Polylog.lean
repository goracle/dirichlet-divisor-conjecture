module

public import DirichletDivisor.FrequencyLocalized.CubicLemma53Cost

@[expose] public section

set_option linter.style.whitespace false

/-!
# Polylogarithmic sizes of the Lemma 5.3 parameters

If `Λ ≤ 2^λ` then, in bits,
* `nearDb s r Λ ≤ s (s + 2 r + 3 + λ)`,
* `s + nearKb s Λ + s ≤ 2^(3 s + λ + 9)` (so `log K = O(s + λ)`),
* `nearEb s r Λ ≤ r · D_b (κ + 1) + λ + 2`, `κ = 3 s + λ + 9`.

For the near range `nearLam ≤ 2^λ` with
`λ = ⌈log₂ N⌉ + 52 (l+1) + (l+T+1)² + μ (l+T) + ι + 3`
(`M ≤ 2^μ`, `1/η ≤ 2^ι`): polylogarithmic when `l, T = O(log)`.
-/

namespace DirichletDivisor
namespace ThreeTen

theorem nat_lt_two_pow' (n : ℕ) : n < 2 ^ n := by
  first
    | exact Nat.lt_two_pow_self
    | exact Nat.lt_two_pow n
    | exact Nat.lt_pow_self (by norm_num) n
    | exact Nat.lt_pow_self (by norm_num)

theorem clog_le_of_le_pow' (x m : ℕ) (h : x ≤ 2 ^ m) : Nat.clog 2 x ≤ m := by
  first
    | exact (Nat.clog_le_iff_le_pow (by norm_num)).2 h
    | exact Nat.clog_le_of_le_pow h

theorem nearQ_le_pow (s rmax lam : ℕ) (Λ : ℝ) (hΛ1 : 1 ≤ Λ) (hΛ : Λ ≤ 2 ^ lam)
    (hs1 : 1 ≤ s) : nearQ s rmax Λ ≤ 2 ^ (s + 2 * rmax + 3 + lam) := by
  unfold nearQ
  rw [Nat.ceil_le]
  have hs : (s : ℝ) ≤ 2 ^ s := by exact_mod_cast (nat_lt_two_pow' s).le
  have hr : (rmax : ℝ) ≤ 2 ^ rmax := by exact_mod_cast (nat_lt_two_pow' rmax).le
  have hs0 : (0 : ℝ) ≤ s := Nat.cast_nonneg s
  have hr0 : (0 : ℝ) ≤ rmax := Nat.cast_nonneg rmax
  have h1 : (s : ℝ) * rmax * 2 ^ rmax ≤ 2 ^ (s + 2 * rmax) := by
    calc (s : ℝ) * rmax * 2 ^ rmax ≤ 2 ^ s * 2 ^ rmax * 2 ^ rmax :=
          mul_le_mul (mul_le_mul hs hr hr0 (by positivity)) le_rfl (by positivity)
            (by positivity)
      _ = 2 ^ (s + 2 * rmax) := by rw [← pow_add, ← pow_add]; ring_nf
  have h2 : (1 : ℝ) ≤ 2 ^ (s + 2 * rmax) := one_le_pow₀ (by norm_num)
  have h3 : (1 : ℝ) + (s : ℝ) * rmax * 2 ^ rmax ≤ 2 * 2 ^ (s + 2 * rmax) := by linarith
  have hΛ0 : (0 : ℝ) ≤ Λ := by linarith
  push_cast
  calc 3 * (1 + (s : ℝ) * rmax * 2 ^ rmax) * Λ
      ≤ 4 * (2 * 2 ^ (s + 2 * rmax)) * 2 ^ lam :=
        mul_le_mul (mul_le_mul (by norm_num) h3 (by positivity) (by norm_num)) hΛ hΛ0
          (by positivity)
    _ = 2 ^ (s + 2 * rmax + 3 + lam) := by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num]
        rw [← pow_succ', ← pow_add, ← pow_add]
        ring_nf

theorem nearDb_le (s rmax lam : ℕ) (Λ : ℝ) (hΛ1 : 1 ≤ Λ) (hΛ : Λ ≤ 2 ^ lam) (hs1 : 1 ≤ s) :
    nearDb s rmax Λ ≤ s * (s + 2 * rmax + 3 + lam) := by
  unfold nearDb
  exact Nat.mul_le_mul_left _
    (clog_le_of_le_pow' _ _ (nearQ_le_pow s rmax lam Λ hΛ1 hΛ hs1))

theorem nearKb_le (s lam : ℕ) (Λ : ℝ) (hΛ1 : 1 ≤ Λ) (hΛ : Λ ≤ 2 ^ lam) (hs1 : 1 ≤ s) :
    s + nearKb s Λ + s ≤ 2 ^ (3 * s + lam + 9) := by
  have hs : (s : ℝ) ≤ 2 ^ s := by exact_mod_cast (nat_lt_two_pow' s).le
  have hs1R : (1 : ℝ) ≤ s := by exact_mod_cast hs1
  have hs0 : (0 : ℝ) ≤ s := Nat.cast_nonneg s
  have hΛ0 : (0 : ℝ) ≤ Λ := by linarith
  have hC : roundConst s 0 1 ≤ 26 * (s : ℝ) ^ 3 := by
    unfold roundConst
    simp only [pow_zero, mul_one]
    have h1 : (s : ℝ) + (s : ℝ) ^ 2 ≤ 2 * (s : ℝ) ^ 2 := by nlinarith
    have h2 : 4 * Real.pi ≤ 13 := by linarith [Real.pi_lt_d2]
    have h3 : (s : ℝ) * (4 * Real.pi) ≤ (s : ℝ) * 13 :=
      mul_le_mul_of_nonneg_left h2 hs0
    calc (s : ℝ) * (4 * Real.pi) * ((s : ℝ) + (s : ℝ) ^ 2)
        ≤ (s : ℝ) * 13 * (2 * (s : ℝ) ^ 2) :=
          mul_le_mul h3 h1 (by positivity) (by positivity)
      _ = 26 * (s : ℝ) ^ 3 := by ring
  have hs3 : (s : ℝ) ^ 3 ≤ 2 ^ (3 * s) := by
    calc (s : ℝ) ^ 3 ≤ (2 ^ s) ^ 3 := pow_le_pow_left₀ hs0 hs 3
      _ = 2 ^ (3 * s) := by rw [← pow_mul]; ring_nf
  have hC0 : 0 ≤ roundConst s 0 1 := by unfold roundConst; positivity
  have hx : 3 * roundConst s 0 1 * Λ ≤ ((2 ^ (3 * s + lam + 7) : ℕ) : ℝ) := by
    push_cast
    calc 3 * roundConst s 0 1 * Λ ≤ 3 * (26 * 2 ^ (3 * s)) * 2 ^ lam :=
          mul_le_mul (mul_le_mul_of_nonneg_left
            (hC.trans (by nlinarith)) (by norm_num)) hΛ hΛ0 (by positivity)
      _ ≤ 2 ^ (3 * s + lam + 7) := by
          rw [pow_add, pow_add]
          have : (0 : ℝ) < 2 ^ (3 * s) * 2 ^ lam := by positivity
          nlinarith
  have hceil : ⌈3 * roundConst s 0 1 * Λ⌉₊ ≤ 2 ^ (3 * s + lam + 7) := Nat.ceil_le.2 hx
  unfold nearKb
  have hs2 : s + 1 ≤ 2 ^ s := nat_lt_two_pow' s
  have hm : 2 ^ (s + 1) ≤ 2 ^ (3 * s + lam + 7) := Nat.pow_le_pow_right (by norm_num) (by omega)
  rw [pow_succ] at hm
  have hm2 : 2 ^ (3 * s + lam + 7) * 2 ≤ 2 ^ (3 * s + lam + 9) := by
    rw [show 3 * s + lam + 9 = (3 * s + lam + 7) + 2 by ring, pow_add]
    omega
  omega

theorem nearEb_le (s rmax lam : ℕ) (Λ : ℝ) (hΛ1 : 1 ≤ Λ) (hΛ : Λ ≤ 2 ^ lam) (hs1 : 1 ≤ s) :
    nearEb s rmax Λ ≤
      rmax * (nearDb s rmax Λ * ((3 * s + lam + 9) + 1)) + lam + 2 := by
  have hΛ0 : (0 : ℝ) ≤ Λ := by linarith
  set Db : ℕ := nearDb s rmax Λ with hDb
  set κ : ℕ := 3 * s + lam + 9 with hκ
  have hK := nearKb_le s lam Λ hΛ1 hΛ hs1
  have hKR : ((s : ℝ) + (nearKb s Λ : ℕ) + s) ≤ 2 ^ κ := by exact_mod_cast hK
  have hDb1 : ((Db : ℝ) + 1) ≤ 2 ^ Db := by exact_mod_cast nat_lt_two_pow' Db
  have hbase : ((Db : ℝ) + 1) * ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ Db ≤
      2 ^ (Db + κ * Db) := by
    calc ((Db : ℝ) + 1) * ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ Db
        ≤ 2 ^ Db * (2 ^ κ) ^ Db :=
          mul_le_mul hDb1 (pow_le_pow_left₀ (by positivity) hKR Db) (by positivity)
            (by positivity)
      _ = 2 ^ (Db + κ * Db) := by rw [← pow_mul, ← pow_add]
  have hpow : (((Db : ℝ) + 1) * ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ Db) ^ rmax ≤
      2 ^ ((Db + κ * Db) * rmax) := by
    calc _ ≤ (2 ^ (Db + κ * Db)) ^ rmax := pow_le_pow_left₀ (by positivity) hbase rmax
      _ = _ := by rw [← pow_mul]
  unfold nearEb
  refine clog_le_of_le_pow' _ _ (Nat.ceil_le.2 ?_)
  push_cast
  calc 3 * ((((Db : ℝ)) + 1) * ((s : ℝ) + (nearKb s Λ : ℕ) + s) ^ Db) ^ rmax * Λ
      ≤ 4 * 2 ^ ((Db + κ * Db) * rmax) * 2 ^ lam :=
        mul_le_mul (mul_le_mul (by norm_num) hpow (by positivity) (by norm_num)) hΛ hΛ0
          (by positivity)
    _ = 2 ^ (rmax * (Db * (κ + 1)) + lam + 2) := by
        rw [show (4 : ℝ) = 2 ^ 2 by norm_num, ← pow_add, ← pow_add]
        congr 1
        ring

/-- Closed `λ` for the near range. -/
theorem nearLam_le_pow (l T N : ℕ) (η M : ℝ) (hη : 0 < η) (hM1 : 1 ≤ M) (μ ι : ℕ)
    (hμ : M ≤ 2 ^ μ) (hι : 1 / η ≤ 2 ^ ι) (hN : 0 < N) :
    nearLam l T N η M ≤
      2 ^ (Nat.clog 2 N + 52 * (l + 1) + (l + T + 1) * (l + T + 1) + μ * (l + T) + ι + 3) := by
  unfold nearLam
  refine max_le (one_le_pow₀ (by norm_num)) ?_
  have hN2 : (N : ℝ) ≤ 2 ^ Nat.clog 2 N := by exact_mod_cast Nat.le_pow_clog (by norm_num) N
  have hE : Real.exp (26 * ((l : ℝ) + 1)) ≤ 2 ^ (52 * (l + 1)) := by
    have h1 : Real.exp (26 * ((l : ℝ) + 1)) = Real.exp 1 ^ (26 * (l + 1)) := by
      rw [← Real.exp_nat_mul]; push_cast; ring_nf
    have h2 : Real.exp 1 ≤ 4 := by linarith [Real.exp_one_lt_d9]
    calc Real.exp (26 * ((l : ℝ) + 1)) = Real.exp 1 ^ (26 * (l + 1)) := h1
      _ ≤ 4 ^ (26 * (l + 1)) := pow_le_pow_left₀ (Real.exp_pos 1).le h2 _
      _ = 2 ^ (52 * (l + 1)) := by
          rw [show (4 : ℝ) = 2 ^ 2 by norm_num, ← pow_mul]; ring_nf
  set n : ℕ := l + T + 1 with hn
  have hfac : ((n.factorial : ℕ) : ℝ) ≤ 2 ^ (n * n) := by
    have h1 : n.factorial ≤ n ^ n := Nat.factorial_le_pow n
    have h2 : n ^ n ≤ (2 ^ n) ^ n := Nat.pow_le_pow_left (nat_lt_two_pow' n).le n
    have h3 : n.factorial ≤ 2 ^ (n * n) := by
      calc n.factorial ≤ (2 ^ n) ^ n := h1.trans h2
        _ = 2 ^ (n * n) := by rw [← pow_mul]
    exact_mod_cast h3
  have hMp : M ^ (l + T) ≤ 2 ^ (μ * (l + T)) := by
    calc M ^ (l + T) ≤ (2 ^ μ) ^ (l + T) := pow_le_pow_left₀ (by linarith) hμ _
      _ = 2 ^ (μ * (l + T)) := by rw [← pow_mul]
  have hW : 1 + 2 * ((n.factorial : ℕ) : ℝ) * M ^ (l + T) ≤ 2 ^ (n * n + μ * (l + T) + 2) := by
    have h1 : 2 * ((n.factorial : ℕ) : ℝ) * M ^ (l + T) ≤ 2 * 2 ^ (n * n) * 2 ^ (μ * (l + T)) :=
      mul_le_mul (by linarith) hMp (by positivity) (by positivity)
    have h2 : (1 : ℝ) ≤ 2 * 2 ^ (n * n) * 2 ^ (μ * (l + T)) := by
      have : (1 : ℝ) ≤ 2 ^ (n * n) := one_le_pow₀ (by norm_num)
      have : (1 : ℝ) ≤ 2 ^ (μ * (l + T)) := one_le_pow₀ (by norm_num)
      nlinarith
    calc 1 + 2 * ((n.factorial : ℕ) : ℝ) * M ^ (l + T)
        ≤ 2 * (2 * 2 ^ (n * n) * 2 ^ (μ * (l + T))) := by linarith
      _ = 2 ^ (n * n + μ * (l + T) + 2) := by
          rw [pow_add, pow_add]; ring_nf
  have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
  have hinv : (1 : ℝ) / η ≤ 2 ^ ι := hι
  rw [div_eq_mul_one_div]
  have hW0 : (0 : ℝ) ≤ 1 + 2 * ((n.factorial : ℕ) : ℝ) * M ^ (l + T) := by positivity
  calc 2 * (N : ℝ) * Real.exp (26 * ((l : ℝ) + 1)) *
        (1 + 2 * ((n.factorial : ℕ) : ℝ) * M ^ (l + T)) * (1 / η)
      ≤ 2 * 2 ^ Nat.clog 2 N * 2 ^ (52 * (l + 1)) * 2 ^ (n * n + μ * (l + T) + 2) * 2 ^ ι :=
        mul_le_mul
          (mul_le_mul (mul_le_mul (mul_le_mul le_rfl hN2 hNpos.le (by norm_num)) hE
            (Real.exp_pos _).le (by positivity)) hW hW0 (by positivity))
          hinv (by positivity) (by positivity)
    _ = 2 ^ (Nat.clog 2 N + 52 * (l + 1) + n * n + μ * (l + T) + ι + 3) := by
        rw [show (2 : ℝ) = 2 ^ 1 by norm_num]
        simp only [← pow_add]
        congr 1
        ring

end ThreeTen
end DirichletDivisor
