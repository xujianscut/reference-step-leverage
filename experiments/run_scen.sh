#!/bin/bash
cd "$(dirname "$0")"; mkdir -p res_scen
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cat jobs_scen.txt | nice -n 10 xargs -P 10 -L 1 bash -c '"$@" >> res_scen/run.log 2>&1' _
echo SCEN_DONE >> res_scen/run.log
