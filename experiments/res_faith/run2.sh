#!/bin/bash
cd experiments
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
nl -ba res_faith/jobs2.txt | xargs -P 9 -L 1 bash -c 'id=$0; log=res_faith/logs/b$id.log; grep -q "^EXIT 0" $log 2>/dev/null && exit 0; echo "$@" > $log; nice -n 5 "$@" >> $log 2>&1; echo "EXIT $?" >> $log'
echo FAITH2_DONE
