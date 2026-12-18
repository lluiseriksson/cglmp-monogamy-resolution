"""Adversarial pytest suite (-W error) for CGLMP_d monogamy disproof and symmetric-extendibility dichotomy."""
import ast
import os
import sys
from math import factorial
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verify"))
from witnesses import (
    W_D3_HOUSEHOLDER,
    W_D3_KGM9,
    W_D3_KGM9_SMALL,
    W_SMALL_D,
    BERNSTEIN_DEG5_COEFFS,
)


def build_fourier_projectors(d):
    alpha = [0.0, 0.5]
    beta = [0.25, -0.25]
    A = []
    for x in range(2):
        projs = []
        for k in range(d):
            v = np.array([np.exp(2j * np.pi * j * (k + alpha[x]) / d) / np.sqrt(d) for j in range(d)])
            projs.append(np.outer(v, v.conj()))
        A.append(projs)
    B = []
    for y in range(2):
        projs = []
        for l in range(d):
            v = np.array([np.exp(2j * np.pi * j * (-l + beta[y]) / d) / np.sqrt(d) for j in range(d)])
            projs.append(np.outer(v, v.conj()))
        B.append(projs)
    return A, B


def build_cglmp_from_projs(d, A_list, B_list):
    Op = np.zeros((d * d, d * d), dtype=complex)
    for k in range(d // 2):
        w = 1.0 - 2.0 * k / (d - 1.0)
        for a in range(d):
            Op += w * np.kron(A_list[0][a], B_list[0][(a - k) % d])
            Op += w * np.kron(A_list[1][a], B_list[0][(a + k + 1) % d])
            Op += w * np.kron(A_list[1][a], B_list[1][(a - k) % d])
            Op += w * np.kron(A_list[0][a], B_list[1][(a + k) % d])
            Op -= w * np.kron(A_list[0][a], B_list[0][(a + k + 1) % d])
            Op -= w * np.kron(A_list[1][a], B_list[0][(a - k) % d])
            Op -= w * np.kron(A_list[1][a], B_list[1][(a + k + 1) % d])
            Op -= w * np.kron(A_list[0][a], B_list[1][(a - k - 1) % d])
    return Op


def lift_AB_AC(d, Op_AB, Op_AC):
    Full_AB = np.kron(Op_AB, np.eye(d))
    Full_AC = np.transpose(
        np.kron(Op_AC, np.eye(d)).reshape(d, d, d, d, d, d), (0, 2, 1, 3, 5, 4)
    ).reshape(d ** 3, d ** 3)
    return Full_AB, Full_AC


def test_povm_validity_canonical_and_relabeled():
    for d in (2, 3, 4, 5):
        A, B = build_fourier_projectors(d)
        for family in (A, B):
            for setting in family:
                assert np.allclose(sum(setting), np.eye(d), atol=1e-12)
                for i in range(d):
                    for j in range(d):
                        expected = setting[i] if i == j else np.zeros((d, d))
                        assert np.allclose(setting[i] @ setting[j], expected, atol=1e-12)


def test_negative_control_shared_settings_monogamy_all_d():
    """Adversarial negative control: with U_A = I_d (same labeling), B_AB + B_AC <= 4I for d=2,3,4."""
    for d in (2, 3, 4):
        A, B = build_fourier_projectors(d)
        Op = build_cglmp_from_projs(d, A, B)
        Full_AB, Full_AC = lift_AB_AC(d, Op, Op)
        lmax = np.linalg.eigvalsh(Full_AB + Full_AC)[-1]
        assert lmax <= 4.0 + 1e-11
        assert abs(lmax - 4.0) < 1e-10


def test_negative_control_common_shift_absorbable():
    """Adversarial negative control: common shift (s1=+1, s2=+1) stays <= 4 for d=3,4."""
    for d in (3, 4):
        A, B = build_fourier_projectors(d)
        A_common = [[A[0][(a + 1) % d] for a in range(d)], [A[1][(a + 1) % d] for a in range(d)]]
        Op_AB = build_cglmp_from_projs(d, A, B)
        Op_AC = build_cglmp_from_projs(d, A_common, B)
        Full_AB, Full_AC = lift_AB_AC(d, Op_AB, Op_AC)
        lmax = np.linalg.eigvalsh(Full_AB + Full_AC)[-1]
        assert lmax <= 4.0 + 1e-11


def test_negative_control_d2_chsh_immune_to_twists_and_opp_shift():
    """Adversarial negative control: at d=2, BOTH arbitrary U_A in U(2) and opposite shift (-1,+1) stay <= 4."""
    A, B = build_fourier_projectors(2)
    Op_can = build_cglmp_from_projs(2, A, B)
    # Opposite shift at d=2: (-1, +1) == (+1, +1) mod 2
    A_opp = [[A[0][(a - 1) % 2] for a in range(2)], [A[1][(a + 1) % 2] for a in range(2)]]
    Op_opp = build_cglmp_from_projs(2, A_opp, B)
    Full_AB, Full_AC_opp = lift_AB_AC(2, Op_can, Op_opp)
    assert np.linalg.eigvalsh(Full_AB + Full_AC_opp)[-1] <= 4.0 + 1e-11

    # Random unitaries U_A in U(2)
    rng = np.random.default_rng(2026)
    for _ in range(30):
        Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        U, _ = np.linalg.qr(Z)
        Op_U = np.kron(U, np.eye(2)) @ Op_can @ np.kron(U.conj().T, np.eye(2))
        _, Full_AC_U = lift_AB_AC(2, Op_can, Op_U)
        assert np.linalg.eigvalsh(Full_AB + Full_AC_U)[-1] <= 4.0 + 1e-10


def test_negative_control_symmetric_extendible_states_respect_cglmp():
    """Adversarial negative control: 2-symmetrically extendible states (rho_AB == rho_AC) never violate CGLMP_d."""
    rng = np.random.default_rng(137)
    for d in (3, 4):
        A, B = build_fourier_projectors(d)
        Op_can = build_cglmp_from_projs(d, A, B)
        for _ in range(25):
            # Random pure state symmetric under B <-> C -> guarantees rho_AB == rho_AC!
            psi = rng.normal(size=(d, d, d)) + 1j * rng.normal(size=(d, d, d))
            psi = psi + np.transpose(psi, (0, 2, 1))
            psi /= np.linalg.norm(psi)
            rho_AB = np.einsum("abc,dec->abde", psi, psi.conj()).reshape(d * d, d * d)
            rho_AC = np.einsum("abc,adc->acbd", psi, psi.conj()).reshape(d * d, d * d)  # wait: trace B
            rho_AC = np.einsum("abc,dbe->acde", psi, psi.conj()).reshape(d * d, d * d)
            assert np.allclose(rho_AB, rho_AC, atol=1e-12)
            # Test under random local unitaries U_A x U_B
            Za = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            Zb = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            Ua, _ = np.linalg.qr(Za)
            Ub, _ = np.linalg.qr(Zb)
            Op_rot = np.kron(Ua, Ub) @ Op_can @ np.kron(Ua.conj().T, Ub.conj().T)
            val = np.real(np.trace(Op_rot @ rho_AB))
            assert val <= 2.0 + 1e-10


def test_d3_householder_witness_and_controls():
    A, B = build_fourier_projectors(3)
    Op_can = build_cglmp_from_projs(3, A, B)
    U_H = np.eye(3) - (2.0 / 3.0) * np.ones((3, 3))
    Op_UH = np.kron(U_H, np.eye(3)) @ Op_can @ np.kron(U_H.T, np.eye(3))
    Full_AB, Full_AC = lift_AB_AC(3, Op_can, Op_UH)

    w = np.array(W_D3_HOUSEHOLDER, dtype=float)
    w_unit = w / np.linalg.norm(w)
    eab = np.real(w_unit.conj() @ Full_AB @ w_unit)
    eac = np.real(w_unit.conj() @ Full_AC @ w_unit)
    exact = (97.0 + 46.0 * np.sqrt(3.0)) / 88.0
    assert abs(eab - exact) < 1e-12
    assert abs(eac - exact) < 1e-12
    assert eab > 2.0076 and eac > 2.0076

    # Negative control: same witness under U_A = I_3 cannot violate BOTH (sum <= 4)
    _, Full_AC_I = lift_AB_AC(3, Op_can, Op_can)
    eac_I = np.real(w_unit.conj() @ Full_AC_I @ w_unit)
    assert eab + eac_I <= 4.0 + 1e-11
    assert eac_I < 2.0  # fails!


def test_d3_kgm9_witness_from_raw_projectors():
    d = 3
    w3 = np.exp(2j * np.pi / 3)
    def build_B_phases(p1, p2, v1, v2):
        Ap = []
        for ph in (p1, p2):
            ps = []
            for k in range(3):
                v = np.array([np.exp(1j * ph[j]) * (w3 ** (j * k)) / np.sqrt(3) for j in range(3)])
                ps.append(np.outer(v, v.conj()))
            Ap.append(ps)
        Bp = []
        for vp in (v1, v2):
            ps = []
            for l in range(3):
                v = np.array([np.exp(1j * vp[j]) * (w3 ** (-j * l)) / np.sqrt(3) for j in range(3)])
                ps.append(np.outer(v, v.conj()))
            Bp.append(ps)
        return build_cglmp_from_projs(3, Ap, Bp)

    v1c = [0.0, np.pi / 6, np.pi / 3]
    v2c = [0.0, -np.pi / 6, -np.pi / 3]
    B_can = build_B_phases([0.0, 0.0, 0.0], [0.0, np.pi / 3, 2 * np.pi / 3], v1c, v2c)
    B_kgm = build_B_phases([0.0, 4 * np.pi / 3, np.pi / 3], [0.0, 0.0, np.pi / 3], v1c, v2c)
    Full_AB, Full_AC = lift_AB_AC(3, B_can, B_kgm)

    for w9, exp_ab, exp_ac in [
        (W_D3_KGM9, (144.0 + 84.0 * np.sqrt(3.0)) / 143.0, 288.0 / 143.0),
        (W_D3_KGM9_SMALL, (216.0 + 140.0 * np.sqrt(3.0)) / 229.0, 460.0 / 229.0),
    ]:
        psi = np.zeros(27, dtype=complex)
        for b in range(3):
            for c in range(3):
                a = (b + c) % 3
                val = w9[3 * b + c]
                # Undo gauge D = diag(1, -i, 1) on c -> multiply c=1 by -i!
                psi[9 * a + 3 * b + c] = (-1j * val) if c == 1 else val
        psi /= np.linalg.norm(psi)
        eab = np.real(psi.conj() @ Full_AB @ psi)
        eac = np.real(psi.conj() @ Full_AC @ psi)
        assert abs(eab - exp_ab) < 1e-12
        assert abs(eac - exp_ac) < 1e-12
        assert eab > 2.0 and eac > 2.0

        # Negative control: flipping sign of imaginary gauge breaks <B_AC> > 2!
        psi_bad = psi.conj()
        assert np.real(psi_bad.conj() @ Full_AC @ psi_bad) < 2.0


def test_d4_d5_opp_shift_from_raw_3qudit_projectors():
    """Verify d=4 and d=5 integer witnesses directly in full d^3 Hilbert space using raw projectors."""
    for d in (4, 5):
        A, B = build_fourier_projectors(d)
        A_opp = [[A[0][(a - 1) % d] for a in range(d)], [A[1][(a + 1) % d] for a in range(d)]]
        Op_AB = build_cglmp_from_projs(d, A, B)
        Op_AC = build_cglmp_from_projs(d, A_opp, B)
        Full_AB, Full_AC = lift_AB_AC(d, Op_AB, Op_AC)

        W = W_SMALL_D[d]
        psi = np.zeros(d ** 3, dtype=complex)
        for b in range(d):
            for c in range(d):
                a = (b + c) % d
                val = W[b][c]
                psi[a * d * d + b * d + c] = val if (b + c <= d - 1) else (1j * val)
        psi /= np.linalg.norm(psi)
        eab = np.real(psi.conj() @ Full_AB @ psi)
        eac = np.real(psi.conj() @ Full_AC @ psi)
        assert eab > 2.02 and eac > 2.05


def test_ast_zero_float_invariant():
    verify_dir = os.path.join(os.path.dirname(__file__), "..", "verify")
    for fname in ("verify_zero_float.py", "witnesses.py"):
        with open(os.path.join(verify_dir, fname), "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=fname)
        for node in ast.walk(tree):
            assert not (isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"float", "complex"}
