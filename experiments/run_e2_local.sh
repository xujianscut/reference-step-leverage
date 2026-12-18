#!/bin/bash
cd "$(dirname "$0")"; export RES_DIR=results_mps
until grep -q MPS_DONE results_mps/run.log; do sleep 30; done
mkdir -p results_mps/logs
cat -n jobs_e2_local.txt | xargs -P 3 -L 1 bash -c 'id=$0; "$@" > results_mps/logs/e2_$id.log 2>&1; echo "EXIT $?" >> results_mps/logs/e2_$id.log'
echo E2_DONE
