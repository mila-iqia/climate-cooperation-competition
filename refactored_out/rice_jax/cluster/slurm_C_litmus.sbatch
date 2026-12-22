#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Experiment C (multi-seed litmus) — one SLURM array task per seed.
#
# Each task runs the driver for a SINGLE seed into its OWN results directory,
# so the run-folder timestamps can never collide (run_cbam_experiment.py names
# folders by second, and 50 tasks starting at once would otherwise share one).
# The per-seed pkls are pooled afterwards by cbam/posthoc/cbam_merge_C_litmus.py.
#
# Submit via cluster/submit_C_litmus.sh (recommended — it also queues the merge
# job with a dependency), or directly FROM THE rice_jax/ DIRECTORY:
#
#     mkdir -p cluster/logs
#     sbatch --array=0-49 cluster/slurm_C_litmus.sbatch
#
# Tunables, all overridable via --export (see submit_C_litmus.sh):
#     SWEEP_ROOT  shared parent dir for all seeds  (default: keyed to array id)
#     TIMESTEPS   PPO steps per training run       (default: 1000000)
#     NUM_ENVS    parallel envs                    (default: 8)
#     TESTS       litmus subset                    (default: all 7, m1-m4+c1-c3)
#     SAVINGS     --free-savings | --fixed-savings (default: --free-savings)
#
# EDIT ME: partition / gres / time / mem are cluster-specific placeholders.
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=C_litmus
#SBATCH --output=cluster/logs/C_litmus_%A_%a.out
#SBATCH --error=cluster/logs/C_litmus_%A_%a.err
#SBATCH --array=0-49
#SBATCH --time=20:00:00
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:A4000-Ada:1

module purge
unset LD_LIBRARY_PATH
module load cuda13.0/toolkit/13.0
module load cuDNN/cuda13.0/9.21.1.3


nvidia-smi
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

set -euo pipefail

# Uncomment whatever your cluster needs to put `uv` and CUDA on PATH.
# module load ALICE/default
# module load CUDA/12.4.0

cd "${SLURM_SUBMIT_DIR:-.}"
if [[ ! -f run_cbam_experiment.py ]]; then
    echo "ERROR: submit this job from the rice_jax/ directory " \
         "(SLURM_SUBMIT_DIR='${SLURM_SUBMIT_DIR:-unset}')." >&2
    exit 2
fi

TIMESTEPS="${TIMESTEPS:-1000000}"
NUM_ENVS="${NUM_ENVS:-8}"
# $1 (from submit_C_litmus.sh) wins: a comma-separated list cannot be carried
# through sbatch --export, which is comma-separated itself.
TESTS="${1:-${TESTS:-m1,m2,m3,m4,c1,c2,c3}}"
SAVINGS="${SAVINGS:---free-savings}"
SWEEP_ROOT="${SWEEP_ROOT:-cbam/experiment_results/C_litmus_sweep_${SLURM_ARRAY_JOB_ID}}"

SEED="${SLURM_ARRAY_TASK_ID}"
RESULTS_DIR="${SWEEP_ROOT}/seed_$(printf '%03d' "${SEED}")"
mkdir -p "${RESULTS_DIR}"

# Don't let JAX grab the whole device — lets several tasks share a GPU if the
# scheduler packs them, and keeps the footprint honest if it doesn't.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg

# ── Persistent XLA compilation cache ─────────────────────────────────────────
# Every seed compiles the SAME ~12 graphs: 4 trainings (c1/c2a/c2b/c3) plus 8
# eval envs (cbam on/off x 4), because every env knob that branches in Python
# (zero_abatement_cost, no_mitigation, delta_max, cbam_tariff_rate) is an
# eqx.field(static=True).  The graphs do not depend on the seed, so once one
# task has compiled them the other tasks read the binaries back instead.
# Cache writes are atomic (temp file + rename), so array tasks sharing this
# directory concurrently is safe.  Enabling the cache also turns on XLA's
# per-fusion autotune cache, which is the expensive part on GPU.
export JAX_COMPILATION_CACHE_DIR="${JAX_CACHE_DIR:-${HOME}/scratch/tmp/jax_cache}"
export JAX_COMPILATION_CACHE_MAX_SIZE=$((20 * 1024 * 1024 * 1024))   # 20 GiB cap
mkdir -p "${JAX_COMPILATION_CACHE_DIR}"

echo "host=$(hostname)  seed=${SEED}  results=${RESULTS_DIR}"
echo "timesteps=${TIMESTEPS}  num_envs=${NUM_ENVS}  tests=${TESTS}  ${SAVINGS}"
echo "jax cache : ${JAX_COMPILATION_CACHE_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# --depth train only: the post-hoc runs once on the MERGED pkl, so running it
# per-seed here would just burn time on a 1-seed diagnostic.
srun uv run run_cbam_experiment.py cbam/drivers/cbam_experiment_C_litmus.py \
    --depth train \
    --num-envs "${NUM_ENVS}" \
    --results-dir "${RESULTS_DIR}" \
    -- \
    --seeds "${SEED}" \
    --tests "${TESTS}" \
    --timesteps "${TIMESTEPS}" \
    "${SAVINGS}"

echo "seed ${SEED} done"
