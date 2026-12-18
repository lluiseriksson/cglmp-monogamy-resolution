import CglmpMonogamy.QSqrt3
import CglmpMonogamy.HouseholderD3

namespace CglmpMonogamy

/-- Explicit 9-state integer witness inside Kumari-Ghose-Mann's 12-angle diagonal-phase family.
    Indexed by `(b, c) : Fin 3 × Fin 3` on the 9-dimensional invariant subspace `a = (b + c) mod 3`
    (after absorbing the diagonal phase `-i` on Charlie's `|1>_C`). -/
def w9 (b c : Fin 3) : Int :=
  match b.val, c.val with
  | 0, 0 => 9  | 0, 1 => 3  | 0, 2 => 3
  | 1, 0 => 7  | 1, 1 => 2  | 1, 2 => -4
  | 2, 0 => 12 | 2, 1 => 6  | 2, 2 => -9
  | _, _ => 0

/-- Compact single-digit 9-state integer witness `w9_small`. -/
def w9_small (b c : Fin 3) : Int :=
  match b.val, c.val with
  | 0, 0 => 6 | 0, 1 => 1 | 0, 2 => 1
  | 1, 0 => 5 | 1, 1 => 2 | 1, 2 => -4
  | 2, 0 => 9 | 2, 1 => 4 | 2, 2 => -7
  | _, _ => 0

def norm2_9 (v : Fin 3 → Fin 3 → Int) : Int :=
  sumFin3 fun b => sumFin3 fun c => v b c * v b c

/-- Exact `3 * M_AB` matrix element on the 9D subspace `a = (b + c) mod 3`. -/
def addMod3 (b c : Fin 3) : Fin 3 :=
  ⟨(b.val + c.val) % 3, Nat.mod_lt _ (by omega)⟩

def quadKgmAB (v : Fin 3 → Fin 3 → Int) : ZSqrt3 :=
  sumFin3Z fun b => sumFin3Z fun c => sumFin3Z fun bp =>
    ZSqrt3.smul (v b c * v bp c) (scaledB3 (addMod3 bp c) bp (addMod3 b c) b)

/-- Exact integer matrix `M_AC` (for KGM phases `phi1 = (0, 4pi/3, pi/3)`, `phi2 = (0, 0, pi/3)`
    and canonical Charlie phases after absorbing `-i` into `|1>_C`). -/
def matKgmAC (b c bp cp : Fin 3) : Int :=
  if b ≠ bp then 0
  else
    let i := 3 * b.val + c.val
    let j := 3 * bp.val + cp.val
    let lo := if i ≤ j then i else j
    let hi := if i ≤ j then j else i
    if lo = hi then 0
    else if lo = 0 ∧ hi = 1 then 1
    else if lo = 0 ∧ hi = 2 then 1
    else if lo = 3 ∧ hi = 5 then -1
    else if lo = 4 ∧ hi = 5 then -1
    else if lo = 6 ∧ hi = 7 then 1
    else if lo = 6 ∧ hi = 8 then -2
    else if lo = 7 ∧ hi = 8 then -1
    else 0

def quadKgmAC (v : Fin 3 → Fin 3 → Int) : Int :=
  sumFin3 fun b => sumFin3 fun c => sumFin3 fun bp => sumFin3 fun cp =>
    v b c * v bp cp * matKgmAC b c bp cp

theorem w9_norm2 : norm2_9 w9 = 429 := by
  decide

theorem w9_AB_exact : quadKgmAB w9 = ⟨1296, 756⟩ := by
  decide

theorem w9_AC_exact : quadKgmAC w9 = 864 := by
  decide

/-- Theorem 1(b) in Lean: `w9` simultaneously violates CGLMP_3 on BOTH `AB` and `AC`
    inside Kumari-Ghose-Mann's 12-angle diagonal-phase family:
    `<B_AB> = (144 + 84*sqrt(3)) / 143 > 2` (via `3 * 84^2 = 21168 > 20164 = 142^2`),
    `<B_AC> = 288 / 143 > 2` (`864 > 858`). -/
theorem d3_kgm9_violates_monogamy :
    ZSqrt3.Gt (quadKgmAB w9) (ZSqrt3.ofInt (3 * 2 * norm2_9 w9)) ∧
    quadKgmAC w9 > 2 * norm2_9 w9 := by
  rw [w9_AB_exact, w9_AC_exact, w9_norm2]
  constructor
  · exact ZSqrt3.pos_of_neg_pos (by decide) (by decide) (by decide)
  · omega

theorem w9_small_norm2 : norm2_9 w9_small = 229 := by
  decide

theorem w9_small_AB_exact : quadKgmAB w9_small = ⟨648, 420⟩ := by
  decide

theorem w9_small_AC_exact : quadKgmAC w9_small = 460 := by
  decide

/-- Single-digit 9-state KGM witness also violates BOTH pairs simultaneously. -/
theorem d3_kgm9_small_violates_monogamy :
    ZSqrt3.Gt (quadKgmAB w9_small) (ZSqrt3.ofInt (3 * 2 * norm2_9 w9_small)) ∧
    quadKgmAC w9_small > 2 * norm2_9 w9_small := by
  rw [w9_small_AB_exact, w9_small_AC_exact, w9_small_norm2]
  constructor
  · exact ZSqrt3.pos_of_neg_pos (by decide) (by decide) (by decide)
  · omega

end CglmpMonogamy
