-- Core-Lean-only skeleton: checks the equation compiler accepts Cf's and Q's
-- recursion patterns, that the rfl equation lemmas hold, and that the tactic-mode
-- `match m with | 0 | 1 | p+2` used in the support proofs elaborates.
structure FD where
  toFun : Int → Int

instance : CoeFun FD (fun _ => Int → Int) := ⟨FD.toFun⟩

def Cf (d : FD) (A x c : Int) : Nat → Nat → Int
  | 0, m => if m = 1 then A / c else 0
  | _ + 1, 0 => 0
  | _ + 1, 1 => 0
  | j + 1, p + 2 =>
      (-(d (Cf d A x c j (p + 1))) + (p : Int) * d x * Cf d A x c j p) / c

def Q (d : FD) (A D c : Int) : Nat → Int
  | 0 => A / (c * D)
  | j + 1 => -(d (Q d A D c j)) / (c * D)

-- the equation lemmas the whole development leans on
example (d : FD) (A x c : Int) (m : Nat) :
    Cf d A x c 0 m = if m = 1 then A / c else 0 := rfl
example (d : FD) (A x c : Int) (j : Nat) : Cf d A x c (j + 1) 0 = 0 := rfl
example (d : FD) (A x c : Int) (j : Nat) : Cf d A x c (j + 1) 1 = 0 := rfl
example (d : FD) (A x c : Int) (j p : Nat) :
    Cf d A x c (j + 1) (p + 2)
      = (-(d (Cf d A x c j (p + 1))) + (p : Int) * d x * Cf d A x c j p) / c := rfl
example (d : FD) (A D c : Int) : Q d A D c 0 = A / (c * D) := rfl
example (d : FD) (A D c : Int) (j : Nat) :
    Q d A D c (j + 1) = -(d (Q d A D c j)) / (c * D) := rfl

-- the tactic-mode match shape used in Cf_eq_zero_of_le / _of_gt
example (d : FD) (A x c : Int) : ∀ j m : Nat, m ≤ j → Cf d A x c j m = 0 → True := by
  intro j
  induction j with
  | zero => intro m _ _; trivial
  | succ j _ =>
    intro m hm _
    match m with
    | 0 => trivial
    | 1 => trivial
    | (p + 2) =>
      have hp1 : p + 1 ≤ j := by omega
      have _ : p ≤ j := by omega
      trivial
