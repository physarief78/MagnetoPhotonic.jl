#!/bin/bash
# Strong scaling of a Yee grid of 512³ cells on 1, 2 and 4 cards of one node. Set the partition, the modules and the environment of your cluster:
#   sbatch --partition=<name> examples/slurm/strong_scaling_4gpu.sh
#SBATCH --job-name=mp-strong
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00

# module load julia openmpi cuda
# Configure MPI.jl to use the MPI library supported by this cluster's srun.
set -euo pipefail
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK
PROJECT=${PROJECT:-$PWD/scaling_env}      # an environment with MagnetoPhotonic, MPI and CUDA
ON=${ON:-yee}
case "$ON" in
    yee) CELLS=${CELLS:-512} ;;
    dg)  CELLS=${CELLS:-24} ;;
    *)   echo "Use ON=yee or ON=dg" >&2; exit 2 ;;
esac
export MP_SCALING_CSV=${MP_SCALING_CSV:-scaling-strong-$SLURM_JOB_ID.csv}

for n in 1 2 4; do
    MP_EXPECT_RANKS="$n" srun --ntasks=$n --ntasks-per-node=$n julia --project="$PROJECT" examples/scaling_benchmark.jl strong "$CELLS" cuda float32 "$ON"
done
