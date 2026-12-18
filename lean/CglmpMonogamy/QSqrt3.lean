namespace CglmpMonogamy

/-- Exact element `a + b * sqrt(3)` of the ring `Z[sqrt(3)]`. -/
structure ZSqrt3 where
  a : Int
  b : Int
  deriving DecidableEq, Repr

namespace ZSqrt3

def zero : ZSqrt3 := ⟨0, 0⟩
def one : ZSqrt3 := ⟨1, 0⟩
def ofInt (n : Int) : ZSqrt3 := ⟨n, 0⟩
def sqrt3 : ZSqrt3 := ⟨0, 1⟩

def add (x y : ZSqrt3) : ZSqrt3 := ⟨x.a + y.a, x.b + y.b⟩
def neg (x : ZSqrt3) : ZSqrt3 := ⟨-x.a, -x.b⟩
def sub (x y : ZSqrt3) : ZSqrt3 := ⟨x.a - y.a, x.b - y.b⟩
def smul (k : Int) (x : ZSqrt3) : ZSqrt3 := ⟨k * x.a, k * x.b⟩
def mul (x y : ZSqrt3) : ZSqrt3 := ⟨x.a * y.a + 3 * x.b * y.b, x.a * y.b + x.b * y.a⟩

instance : Add ZSqrt3 := ⟨add⟩
instance : Neg ZSqrt3 := ⟨neg⟩
instance : Sub ZSqrt3 := ⟨sub⟩
instance : Mul ZSqrt3 := ⟨mul⟩

/-- Exact strict positivity predicate for `a + b * sqrt(3) > 0` in `R`.
    Equivalently:
    - both `a >= 0, b >= 0` with at least one positive;
    - `a > 0, b < 0` with `a^2 > 3 * b^2`;
    - `a < 0, b > 0` with `3 * b^2 > a^2`. -/
def Pos (x : ZSqrt3) : Prop :=
  (0 ≤ x.a ∧ 0 ≤ x.b ∧ (0 < x.a ∨ 0 < x.b)) ∨
  (0 < x.a ∧ x.b < 0 ∧ x.a * x.a > 3 * x.b * x.b) ∨
  (x.a < 0 ∧ 0 < x.b ∧ 3 * x.b * x.b > x.a * x.a)

/-- Strict inequality `x > y` in `Z[sqrt(3)] ⊂ R`. -/
def Gt (x y : ZSqrt3) : Prop := Pos (x - y)

theorem add_comm (x y : ZSqrt3) : x + y = y + x := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  change ZSqrt3.mk (xa + ya) (xb + yb) = ZSqrt3.mk (ya + xa) (yb + xb)
  congr 1 <;> omega

theorem add_assoc (x y z : ZSqrt3) : (x + y) + z = x + (y + z) := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  cases z with | mk za zb =>
  change ZSqrt3.mk ((xa + ya) + za) ((xb + yb) + zb) = ZSqrt3.mk (xa + (ya + za)) (xb + (yb + zb))
  congr 1 <;> omega

theorem mul_comm (x y : ZSqrt3) : x * y = y * x := by
  cases x with | mk xa xb =>
  cases y with | mk ya yb =>
  change ZSqrt3.mk (xa * ya + 3 * xb * yb) (xa * yb + xb * ya) =
         ZSqrt3.mk (ya * xa + 3 * yb * xb) (ya * xb + yb * xa)
  congr 1
  · rw [Int.mul_comm xa ya, Int.mul_assoc 3 xb yb, Int.mul_comm xb yb, ← Int.mul_assoc 3 yb xb]
  · rw [Int.mul_comm xa yb, Int.mul_comm xb ya, Int.add_comm]

theorem sqrt3_sq : sqrt3 * sqrt3 = ofInt 3 := by
  decide

theorem pos_of_neg_pos {a b : Int} (ha : a < 0) (hb : 0 < b) (hsq : 3 * b * b > a * a) :
    Pos ⟨a, b⟩ :=
  Or.inr (Or.inr ⟨ha, hb, hsq⟩)

theorem pos_of_pos_zero {a : Int} (ha : 0 < a) : Pos ⟨a, 0⟩ := by
  simp only [Pos]
  exact Or.inl ⟨by omega, by omega, Or.inl ha⟩

/-- Monotonicity under positive integer scaling: if `k > 0` and `Pos x`, then `Pos (smul k x)`. -/
theorem pos_smul {k : Int} (hk : 0 < k) {x : ZSqrt3} (hx : Pos x) : Pos (smul k x) := by
  cases x with | mk a b =>
  simp only [Pos, smul] at hx ⊢
  have hk0 : 0 ≤ k := by omega
  have hkk : 0 < k * k := Int.mul_pos hk hk
  rcases hx with ⟨ha, hb, hab⟩ | ⟨ha, hb, hsq⟩ | ⟨ha, hb, hsq⟩
  · left
    refine ⟨Int.mul_nonneg hk0 ha, Int.mul_nonneg hk0 hb, ?_⟩
    rcases hab with ha' | hb'
    · exact Or.inl (Int.mul_pos hk ha')
    · exact Or.inr (Int.mul_pos hk hb')
  · right; left
    refine ⟨Int.mul_pos hk ha, Int.mul_neg_of_pos_of_neg hk hb, ?_⟩
    have hdiff : 0 < a * a - 3 * b * b := by omega
    have hmul : 0 < (k * k) * (a * a - 3 * b * b) := Int.mul_pos hkk hdiff
    have heq : (k * a) * (k * a) - 3 * (k * b) * (k * b) = (k * k) * (a * a - 3 * b * b) := by
      rw [Int.mul_sub]
      have h1 : (k * a) * (k * a) = (k * k) * (a * a) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a k a, Int.mul_comm a k, Int.mul_assoc, ← Int.mul_assoc k k (a * a)]
      have h2 : 3 * (k * b) * (k * b) = (k * k) * (3 * b * b) := by
        rw [Int.mul_assoc 3 (k * b) (k * b)]
        have hkb : (k * b) * (k * b) = (k * k) * (b * b) := by
          rw [Int.mul_assoc, ← Int.mul_assoc b k b, Int.mul_comm b k, Int.mul_assoc, ← Int.mul_assoc k k (b * b)]
        rw [hkb, ← Int.mul_assoc 3 (k * k) (b * b), Int.mul_comm 3 (k * k), Int.mul_assoc (k * k) 3 (b * b), ← Int.mul_assoc 3 b b]
      rw [h1, h2]
    omega
  · right; right
    refine ⟨Int.mul_neg_of_pos_of_neg hk ha, Int.mul_pos hk hb, ?_⟩
    have hdiff : 0 < 3 * b * b - a * a := by omega
    have hmul : 0 < (k * k) * (3 * b * b - a * a) := Int.mul_pos hkk hdiff
    have heq : 3 * (k * b) * (k * b) - (k * a) * (k * a) = (k * k) * (3 * b * b - a * a) := by
      rw [Int.mul_sub]
      have h1 : (k * a) * (k * a) = (k * k) * (a * a) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a k a, Int.mul_comm a k, Int.mul_assoc, ← Int.mul_assoc k k (a * a)]
      have h2 : 3 * (k * b) * (k * b) = (k * k) * (3 * b * b) := by
        rw [Int.mul_assoc 3 (k * b) (k * b)]
        have hkb : (k * b) * (k * b) = (k * k) * (b * b) := by
          rw [Int.mul_assoc, ← Int.mul_assoc b k b, Int.mul_comm b k, Int.mul_assoc, ← Int.mul_assoc k k (b * b)]
        rw [hkb, ← Int.mul_assoc 3 (k * k) (b * b), Int.mul_comm 3 (k * k), Int.mul_assoc (k * k) 3 (b * b), ← Int.mul_assoc 3 b b]
      rw [h1, h2]
    omega

end ZSqrt3
end CglmpMonogamy
