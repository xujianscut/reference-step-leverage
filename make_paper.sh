#!/usr/bin/env bash
# Regenerate every table and figure in paper/ from the stored raw outputs.
# Scripts that need quimb (harness/mkhead.py) are skipped if it is not installed.
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"; export RSL_ROOT="$ROOT" MPLBACKEND=Agg
OUT="$ROOT/paper"; cd "$ROOT/experiments"
python3 mktables_main.py res_c399 results_mps "$OUT" res_faith
python3 mkscen2tab.py res_scen res_scen2 res_noisy "$OUT"
python3 heldout.py res_scen res_scen2 "$OUT/tab_heldout.tex" >/dev/null
python3 wallclock.py res_c399 results_mps res_faith res_scen res_scen2 "$OUT/tab_wall.tex"
python3 mkfig_curves.py res_c399 "$OUT"
cd "$ROOT"
for s in harness/mktables.py harness/mkdetails.py harness/mklr.py harness/mkfig2.py \
         hardware/mkhw2.py hardware/mkduel2.py; do python3 "$s" >/dev/null; done
python3 -c "import quimb" 2>/dev/null && python3 harness/mkhead.py >/dev/null || echo "quimb not installed: skipped harness/mkhead.py (tab_head)"
rm -f "$OUT/tab_rebut.tex"
echo "done"
