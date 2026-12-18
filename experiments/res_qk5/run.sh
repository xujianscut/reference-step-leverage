#!/bin/bash
cd experiments
export RES_DIR=experiments/res_qk5 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
nl -ba res_qk5/jobs_o.txt | xargs -P 9 -L 1 bash -c 'id=$0; log=res_qk5/logs/$id.log; grep -q "^EXIT 0" $log 2>/dev/null && exit 0; echo "$@" > $log; nice -n 10 "$@" >> $log 2>&1; echo "EXIT $?" >> $log'
echo QK5_LOCAL_DONE
