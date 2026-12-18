import CglmpMonogamy.QSqrt3

namespace CglmpMonogamy

/-- Scaled Householder reflection matrix `M_H = 3 * U_H = 3 * I_3 - 2 * J_3`. -/
def householderMat (i j : Fin 3) : Int :=
  if i = j then 1 else -2

def sumFin3 (f : Fin 3 → Int) : Int :=
  f 0 + f 1 + f 2

def sumFin3Z (f : Fin 3 → ZSqrt3) : ZSqrt3 :=
  f 0 + f 1 + f 2

/-- Orthogonality of `U_H = (1/3) M_H`: `M_H^T M_H = 9 * I_3`. -/
theorem householder_orthogonal :
    ∀ i j : Fin 3, sumFin3 (fun k => householderMat i k * householderMat j k) =
      if i = j then 9 else 0 := by
  decide

/-- Involution of `U_H = (1/3) M_H`: `M_H^2 = 9 * I_3`. -/
theorem householder_involution :
    ∀ i j : Fin 3, sumFin3 (fun k => householderMat i k * householderMat k j) =
      if i = j then 9 else 0 := by
  decide

/-- Symmetry of `U_H`: `M_H^T = M_H`. -/
theorem householder_symmetric :
    ∀ i j : Fin 3, householderMat i j = householderMat j i := by
  decide

/-- Explicit 27-entry single-digit integer 3-qutrit pure-state witness `|w27>`. -/
def w27 (a b c : Fin 3) : Int :=
  match a.val, b.val, c.val with
  | 0, 0, 0 => 7  | 0, 0, 1 => -1 | 0, 0, 2 => -7
  | 0, 1, 0 => 1  | 0, 1, 1 => -1 | 0, 1, 2 => 2
  | 0, 2, 0 => -1 | 0, 2, 1 => 4  | 0, 2, 2 => 3
  | 1, 0, 0 => -4 | 1, 0, 1 => 2  | 1, 0, 2 => -3
  | 1, 1, 0 => 4  | 1, 1, 1 => 0  | 1, 1, 2 => -4
  | 1, 2, 0 => 3  | 1, 2, 1 => -2 | 1, 2, 2 => 4
  | 2, 0, 0 => -3 | 2, 0, 1 => -4 | 2, 0, 2 => 1
  | 2, 1, 0 => -2 | 2, 1, 1 => 1  | 2, 1, 2 => -1
  | 2, 2, 0 => 7  | 2, 2, 1 => 1  | 2, 2, 2 => -7
  | _, _, _ => 0

def norm2_3 (v : Fin 3 → Fin 3 → Fin 3 → Int) : Int :=
  sumFin3 fun a => sumFin3 fun b => sumFin3 fun c => v a b c * v a b c

/-- Exact squared norm `||w27||^2 = 352`. -/
theorem w27_norm2 : norm2_3 w27 = 352 := by
  decide

/-- Exact twisted symmetry `(U_H ⊗ SWAP_BC) |w27> = |w27>` (cleared by factor 3). -/
theorem w27_S_symmetric :
    ∀ a b c : Fin 3, sumFin3 (fun ap => householderMat a ap * w27 ap c b) = 3 * w27 a b c := by
  decide

/-- Exact reversal antisymmetry `w27(2-a, 2-b, 2-c) = -w27(a, b, c)`. -/
def rev3 (i : Fin 3) : Fin 3 :=
  match i with
  | ⟨0, _⟩ => ⟨2, by omega⟩
  | ⟨1, _⟩ => ⟨1, by omega⟩
  | ⟨2, _⟩ => ⟨0, by omega⟩

theorem w27_R_antisymmetric :
    ∀ a b c : Fin 3, w27 (rev3 a) (rev3 b) (rev3 c) = -w27 a b c := by
  decide

/-- Scaled CGLMP_3 bipartite Bell operator `3 * B_3` in `Z[sqrt(3)]`:
    - `j' - j = k' - k = ±2` gives `3 * 2 = 6`
    - `j' - j = k' - k = ±1` gives `3 * (2 / sqrt(3)) = 2 * sqrt(3)`
    - all other entries are `0`. -/
def scaledB3 (jp kp j k : Fin 3) : ZSqrt3 :=
  let dj : Int := (jp.val : Int) - (j.val : Int)
  let dk : Int := (kp.val : Int) - (k.val : Int)
  if dj = dk then
    if dj = 2 ∨ dj = -2 then ⟨6, 0⟩
    else if dj = 1 ∨ dj = -1 then ⟨0, 2⟩
    else ⟨0, 0⟩
  else ⟨0, 0⟩

/-- Exact `3 * <v | B_AB | v>` in `Z[sqrt(3)]`. -/
def quadBAB (v : Fin 3 → Fin 3 → Fin 3 → Int) : ZSqrt3 :=
  sumFin3Z fun a => sumFin3Z fun b => sumFin3Z fun c =>
    sumFin3Z fun ap => sumFin3Z fun bp =>
      ZSqrt3.smul (v a b c * v ap bp c) (scaledB3 ap bp a b)

/-- Transformed vector `w27_U(a, b, c) = (3 * U_H ⊗ I_B ⊗ I_C) w27`. -/
def w27_U (a b c : Fin 3) : Int :=
  sumFin3 fun ap => householderMat a ap * w27 ap b c

/-- Exact `27 * <w27 | B_AC(U_H) | w27> = 3 * <w27_U | B_AC | w27_U>` computed independently. -/
def quadBAC_UH : ZSqrt3 :=
  sumFin3Z fun a => sumFin3Z fun b => sumFin3Z fun c =>
    sumFin3Z fun ap => sumFin3Z fun cp =>
      ZSqrt3.smul (w27_U a b c * w27_U ap b cp) (scaledB3 ap cp a c)

/-- Exact evaluation: `3 * <w27 | B_AB | w27> = 1164 + 552 * sqrt(3)`. -/
theorem d3_householder_AB_exact : quadBAB w27 = ⟨1164, 552⟩ := by
  decide

/-- Exact evaluation: `27 * <w27 | B_AC(U_H) | w27> = 10476 + 4968 * sqrt(3) = 9 * (1164 + 552*sqrt(3))`. -/
theorem d3_householder_AC_exact : quadBAC_UH = ZSqrt3.smul 9 (quadBAB w27) := by
  decide

/-- Core reduced integer certificate: `(97 + 46*sqrt(3)) > 2 * 88 = 176`, via `3 * 46^2 = 6348 > 6241 = 79^2`. -/
theorem d3_householder_reduced_gt_two :
    ZSqrt3.Gt ⟨97, 46⟩ (ZSqrt3.ofInt (2 * 88)) := by
  exact ZSqrt3.pos_of_neg_pos (by decide) (by decide) (by decide)

/-- Theorem 1(a) in Lean: BOTH `<w27 | B_AB | w27> > 2 * ||w27||^2` AND `<w27 | B_AC(U_H) | w27> > 2 * ||w27||^2`. -/
theorem d3_householder_violates_monogamy :
    ZSqrt3.Gt (quadBAB w27) (ZSqrt3.ofInt (3 * 2 * norm2_3 w27)) ∧
    ZSqrt3.Gt quadBAC_UH (ZSqrt3.ofInt (27 * 2 * norm2_3 w27)) := by
  rw [d3_householder_AC_exact, d3_householder_AB_exact, w27_norm2]
  constructor
  · exact ZSqrt3.pos_of_neg_pos (by decide) (by decide) (by decide)
  · exact ZSqrt3.pos_of_neg_pos (by decide) (by decide) (by decide)

/-- Unnormalized reduced density matrix entries `352 * rho_AB(a1,b1; a2,b2)` and `352 * rho_AC(a1,c1; a2,c2)`. -/
def rhoAB_num (a1 b1 a2 b2 : Fin 3) : Int :=
  sumFin3 fun c => w27 a1 b1 c * w27 a2 b2 c

def rhoAC_num (a1 c1 a2 c2 : Fin 3) : Int :=
  sumFin3 fun b => w27 a1 b c1 * w27 a2 b c2

/-- Exact twisted-symmetry relation `9 * rho_AC = (M_H ⊗ I) rho_AB (M_H ⊗ I)`. -/
theorem d3_householder_twisted_rdm :
    ∀ a1 c1 a2 c2 : Fin 3,
      9 * rhoAC_num a1 c1 a2 c2 =
      sumFin3 fun p => sumFin3 fun q =>
        householderMat a1 p * rhoAB_num p c1 q c2 * householderMat a2 q := by
  decide

/-- The state is NOT a 2-symmetric extension: `rho_AB ≠ rho_AC` (explicitly at `(0,0; 0,0)`: `99 ≠ 51`). -/
theorem d3_householder_not_symmetric_extension :
    rhoAB_num 0 0 0 0 ≠ rhoAC_num 0 0 0 0 := by
  decide

end CglmpMonogamy
