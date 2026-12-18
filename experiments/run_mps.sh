#!/bin/bash
# local MPS replica of the n=8 E1 cells, to check the device does not bias PALQO
cd "$(dirname "$0")"; export RES_DIR=results_mps
for s in 2025 7 42 11 99; do python3 estar.py 8 $s > /dev/null 2>&1; done
for e in 0.01 0.1 0.3; do for s in 2025 7 42 11 99; do echo "python3 palqo_eta.py --nq 8 --seed $s --eta $e"; done; done | \
  xargs -P 3 -I{} bash -c '{} > /dev/null 2>&1'
echo MPS_DONE
