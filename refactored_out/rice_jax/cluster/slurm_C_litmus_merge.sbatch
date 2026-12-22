#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# Pool every per-seed Experiment C pkl under $SWEEP_ROOT into one bundle, then
# run the per-region post-hoc on it.  Also writes learning-curve figures from
# the train() metrics stored in those same pkls (no extra training).  CPU-only
# and quick.
#
# Normally queued automatically by cluster/submit_C_litmus.sh with
# --dependency=afterany, so it still runs (and reports which seeds are missing)
# when some array tasks fail.  Manually, from rice_jax/:
#
#     sbatch --export=ALL,SWEEP_ROOT=cbam/experiment_results/C_litmus_sweep_XXX \
#            cluster/slurm_C_litmus_merge.sbatch
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --job-name=C_litmus_merge
#SBATCH --output=cluster/logs/C_litmus_merge_%j.out
#SBATCH --error=cluster/logs/C_litmus_merge_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2

set -euo pipefail

# module load ALICE/default

cd "${SLURM_SUBMIT_DIR:-.}"
if [[ -z "${SWEEP_ROOT:-}" ]]; then
    echo "ERROR: SWEEP_ROOT is not set — pass it via --export." >&2
    exit 2
fi

N_SEEDS="${N_SEEDS:-50}"
export JAX_PLATFORMS=cpu   # merging only reads pkls; never touch a GPU
export MPLBACKEND=Agg

uv run python cbam/posthoc/cbam_merge_C_litmus.py \
    --runs-root "${SWEEP_ROOT}" \
    --expect-seeds "${N_SEEDS}" \
    --posthoc

echo "merged outputs → ${SWEEP_ROOT}/merged"
echo "  (robustness fig + learning curves + posthoc)"
