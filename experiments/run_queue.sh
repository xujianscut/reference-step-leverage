#!/bin/bash
# usage: run_queue.sh jobs.txt NPAR  -- runs each line once, logs per job, skips finished ones
cd "$(dirname "$0")"; R="${R:-$PWD/run}"; mkdir -p "$R/tmp"; export RSL_ROOT="$(cd .. && pwd)"
export RES_DIR=$R/res JAX_CACHE=$R/res/jaxcache TORCH_THREADS=${TORCH_THREADS:-2} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export XLA_FLAGS="${XLA_FLAGS:---xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2}"
export TMPDIR=$R/tmp PYTHONUNBUFFERED=1
mkdir -p $R/res/logs
nl -ba $1 | xargs -P $2 -L 1 bash -c 'id=$0; log=$RES_DIR/logs/$(basename '$1' .txt)_$id.log;
  grep -q "^DONE\|alone:\|QuACK:" $log 2>/dev/null && grep -q "^EXIT 0" $log && exit 0;
  export CUDA_VISIBLE_DEVICES=$((id % 4)); echo "$@" > $log; "$@" >> $log 2>&1; echo "EXIT $?" >> $log'
