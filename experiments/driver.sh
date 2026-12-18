#!/bin/bash
cd "$(dirname "$0")"; R="${R:-$PWD/run}"; mkdir -p "$R/tmp"; export RSL_ROOT="$(cd .. && pwd)"
export RES_DIR=$R/res OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2"
mkdir -p $R/res/logs
for n in 8 20; do for s in 2025 7 42 11 99; do python estar.py $n $s > $R/res/logs/estar_${n}_$s.log 2>&1 & done; done
for s in 2025 7 42; do python estar.py 40 $s > $R/res/logs/estar_40_$s.log 2>&1 & done
./run_queue.sh jobs_qk.txt 40 > $R/res/logs/queue_qk.out 2>&1 &
wait $(jobs -p | head -10)        # n=8 and n=20 references done
./run_queue.sh jobs_pal.txt 64 > $R/res/logs/queue_pal.out 2>&1
