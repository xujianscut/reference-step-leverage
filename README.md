# Reference-step leverage

Code, raw outputs and table/figure generators for

> **Reference-step leverage: what learned surrogates save over a tuned optimizer in variational quantum algorithms**
> Jian Xu, Delu Zeng, Qibin Zhao

Learned trajectory surrogates for VQAs (a physics-informed rollout network, PALQO, and a Koopman/DMD extrapolator, QuACK) report large speedups over gradient descent. This repository measures where those speedups come from: every arm is charged on one resource axis (circuit evaluations, with energy and gradient channels counted separately), the reference optimizer is tuned, and each surrogate is also run on top of the tuned optimizer.

## Layout

| folder | contents |
|---|---|
| `harness/` | instrumented two-channel counter, arms for the physics-informed surrogate and the classical baselines (GD, heavy-ball, Adam, L-BFGS-B, SPSA), theory checks, finite-sampling runs, and their raw JSON/log outputs |
| `experiments/` | tuned-base experiments, Koopman surrogate on its released problem and on the scenario sweep, Gaussian-shot runs, wall-clock model, job lists, and raw outputs (`res_*`, `results_mps`) |
| `hardware/` | IBM Quantum runs (noise characterisation and on-device head-to-head) with their raw job records |
| `paper/` | every table (`tab_*.tex`) and figure (`fig_*.pdf`) of the paper, as written by the scripts |

## Setup

```bash
python3 -m pip install -r requirements.txt
mkdir -p third_party
git clone https://github.com/Yajie-Hao/PALQO third_party/PALQO
git clone https://github.com/qkoopman/QuACK  third_party/QuACK
```

The two surrogate codebases are used as released and are not redistributed here. Paths are resolved relative to the repository root; set `RSL_ROOT` to override.

## Regenerate the paper's tables and figures

```bash
./make_paper.sh
```

This rebuilds `paper/` from the stored raw outputs only (no circuit simulation). `harness/mkhead.py` (Table `tab_head`) needs `quimb` and is skipped if it is missing.

| output | script |
|---|---|
| `tab_eta`, `tab_tols`, `tab_knobs`, `tab_qbase`, `tab_quack`, `tab_noisy` | `experiments/mktables_main.py` |
| `tab_scen`, `tab_scen_noisy` | `experiments/mkscen2tab.py` |
| `tab_heldout` | `experiments/heldout.py` (add `--post` for the second accounting convention) |
| `tab_wall` | `experiments/wallclock.py` |
| `fig_curves` | `experiments/mkfig_curves.py` |
| `tab_speedup` | `harness/mktables.py` |
| `tab_head` | `harness/mkhead.py` |
| `tab_opt`, `tab_cfg`, `tab_sw` | `harness/mkdetails.py` |
| `tab_lrsens`, `fig_lrsens` | `harness/mklr.py` |
| `fig_theory_shots` | `harness/mkfig2.py` |
| `tab_hw`, `tab_bias` | `hardware/mkhw2.py` |
| `tab_duel` | `hardware/mkduel2.py` |

## Accounting conventions

Costs are circuit evaluations, `G*n_energy + 2pG*n_grad` (G = 2 for TFIM, 3 for Heisenberg). By default a run's cost to a target is the count at the first evaluation whose true energy meets it. `experiments/rescore.py` re-scores the Koopman runs under a second convention: an iterate produced by k gradient calls costs k gradients, and an energy scan is charged in full.

## Rerun the experiments

The job lists in `experiments/jobs_*.txt` contain one command per line; `experiments/run_queue.sh jobs_X.txt NPAR` runs a list in parallel and skips finished jobs (`experiments/driver.sh` runs the tuned-base suite). Main entry points:

* `experiments/palqo_eta.py`: physics-informed surrogate on a tuned GD base, with Adam, GD and L-BFGS arms.
* `experiments/quack_faith.py`, `quack_faith_base.py`: Koopman surrogate on its released 5-qubit problem, on the released base and on tuned bases.
* `experiments/qscen.py`, `qscen2.py`: depth and field sweep for the Koopman surrogate, with L-BFGS and line-search GD arms.
* `experiments/qnoisy.py`: Gaussian-shot version of the sweep; the reported energy is the true energy of the committed iterate.
* `harness/harness.py`, `opt20.py`, `opt_heis.py`, `noisy_head.py`, `shots.py`: head-to-head runs at 8, 20 and 40 qubits (MPS simulation via `quimb`).

Hardware scripts read the IBM Quantum credentials from the environment:

```bash
IBM_TOKEN=... IBM_INSTANCE=... IBM_BACKEND=ibm_kawasaki python3 hardware/hw_noise2.py
```

## License

MIT (this repository's code). The surrogate codebases in `third_party/` keep their own terms.
