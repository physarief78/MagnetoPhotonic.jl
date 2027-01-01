#!/bin/bash
# Weak scaling with 384³ cells on each of 1, 2, 4 and 8 cards, on two nodes with four cards. Set the partition, the modules and the environment of your
# cluster:
#   sbatch --partition=<name> examples/slurm/weak_scaling_8gpu.sh
#SBATCH --job-name=mp-weak
#SBATCH --nodes=2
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
    yee) CELLS=${CELLS:-384} ;;
    dg)  CELLS=${CELLS:-24} ;;
    *)   echo "Use ON=yee or ON=dg" >&2; exit 2 ;;
esac
export MP_SCALING_CSV=${MP_SCALING_CSV:-scaling-weak-$SLURM_JOB_ID.csv}

for n in 1 2 4; do
    MP_EXPECT_RANKS="$n" srun --nodes=1 --ntasks=$n --ntasks-per-node=$n julia --project="$PROJECT" examples/scaling_benchmark.jl weak "$CELLS" cuda float32 "$ON"
done
MP_EXPECT_RANKS=8 srun --nodes=2 --ntasks=8 --ntasks-per-node=4 julia --project="$PROJECT" examples/scaling_benchmark.jl weak "$CELLS" cuda float32 "$ON"
