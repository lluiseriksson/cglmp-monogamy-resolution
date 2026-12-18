#!/usr/bin/env bash
set -euo pipefail

python3 verify/verify_zero_float.py
python3 verify/hp_check.py
python3 verify/check_tex_parity.py
pytest -W error -v tests/test_adversarial.py

(
  cd lean
  lake clean
  lake build --wfail
  lake env lean CglmpMonogamy/AuditAxioms.lean
  lake env leanchecker --fresh CglmpMonogamy
)

echo "ALL_FIVE_LAYERS_PASS"
