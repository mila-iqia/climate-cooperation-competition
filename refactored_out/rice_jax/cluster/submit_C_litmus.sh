#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Submit the Experiment C seed sweep: an array of N_SEEDS single-seed jobs,
# plus a merge job chained with --dependency=afterany so the pooled figure is
# produced even if some seeds fail (the merge reports which ones are missing).
#
# Usage (from anywhere):
#     ./cluster/submit_C_litmus.sh                    # 25 seeds, 1M steps
#     N_SEEDS=10 TIMESTEPS=200000 ./cluster/submit_C_litmus.sh   # smaller probe
#
# Env overrides: N_SEEDS TIMESTEPS NUM_ENVS TESTS SAVINGS SWEEP_ROOT JAX_CACHE_DIR
#
# TIMESTEPS defaults to 1000000 to match CANONICAL_TRAIN_KWARGS.  With
# learning_rate_end=0.0 the LR reaches zero exactly at the end of the run, so
# training longer than this only refines the observation normalizer.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # -> rice_jax/
[[ -f run_cbam_experiment.py ]] || { echo "not in rice_jax/" >&2; exit 2; }

N_SEEDS="${N_SEEDS:-25}"
TIMESTEPS="${TIMESTEPS:-1000000}"
NUM_ENVS="${NUM_ENVS:-8}"
TESTS="${TESTS:-m1,m2,m3,m4,c1,c2,c3}"
SAVINGS="${SAVINGS:---free-savings}"
SWEEP_ROOT="${SWEEP_ROOT:-cbam/experiment_results/C_litmus_sweep_$(date +%Y%m%d_%H%M%S)}"

# Shared XLA compilation cache — lives outside SWEEP_ROOT on purpose so it is
# reused across sweeps.  All seeds compile the same graphs; see the comment in
# slurm_C_litmus.sbatch.
JAX_CACHE_DIR="${JAX_CACHE_DIR:-${HOME}/scratch/tmp/jax_cache}"

mkdir -p cluster/logs "${SWEEP_ROOT}" "${JAX_CACHE_DIR}"

# NOTE: sbatch --export is itself comma-separated, so a comma-containing value
# cannot travel inside it: "TESTS=m1,m2,m3" arrives as TESTS=m1 plus bare names
# m2/m3 pulled from the environment.  TESTS is therefore passed as a positional
# argument to the batch script instead.  Everything below is comma-free.
COMMON="SWEEP_ROOT=${SWEEP_ROOT},TIMESTEPS=${TIMESTEPS},NUM_ENVS=${NUM_ENVS}"
COMMON="${COMMON},SAVINGS=${SAVINGS},N_SEEDS=${N_SEEDS}"
COMMON="${COMMON},JAX_CACHE_DIR=${JAX_CACHE_DIR}"

for v in SWEEP_ROOT SAVINGS JAX_CACHE_DIR; do
    if [[ "${!v}" == *,* ]]; then
        echo "ERROR: ${v} contains a comma; sbatch --export cannot carry it." >&2
        exit 2
    fi
done

echo "sweep root : ${SWEEP_ROOT}"
echo "jax cache  : ${JAX_CACHE_DIR}"
echo "seeds      : 0..$((N_SEEDS - 1))   (${N_SEEDS} array tasks)"
# Trainings per test: m1 and c2 each train twice (ctrl/diff, costless/costly),
# the rest once; n1 is not part of Experiment C.  All 7 tests => 9 trainings.
N_TRAIN=0
for t in ${TESTS//,/ }; do
    case "$t" in
        m1|c2) N_TRAIN=$((N_TRAIN + 2)) ;;
        m2|m3|m4|c1|c3) N_TRAIN=$((N_TRAIN + 1)) ;;
        *) echo "warning: unknown test '${t}' in TESTS" >&2 ;;
    esac
done
echo "per seed   : ${TIMESTEPS} steps x ${N_TRAIN} training runs (${TESTS}), ${NUM_ENVS} envs"

ARRAY_JOB=$(sbatch --parsable \
    --array="0-$((N_SEEDS - 1))" \
    --export="ALL,${COMMON}" \
    cluster/slurm_C_litmus.sbatch "${TESTS}")
echo "array job  : ${ARRAY_JOB}"

MERGE_JOB=$(sbatch --parsable \
    --dependency="afterany:${ARRAY_JOB}" \
    --export="ALL,${COMMON}" \
    cluster/slurm_C_litmus_merge.sbatch)   # no TESTS: merge unions what it finds
echo "merge job  : ${MERGE_JOB}  (afterany:${ARRAY_JOB})"
echo
echo "watch:   squeue -j ${ARRAY_JOB},${MERGE_JOB}"
echo "result:  ${SWEEP_ROOT}/merged/cbam_C_litmus_merged_*.png"
echo "curves:  ${SWEEP_ROOT}/merged/cbam_C_litmus_merged_*_learning_curves.png"
