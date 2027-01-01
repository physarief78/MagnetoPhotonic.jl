# Restart files and several processes

## Restart files

When HDF5 is loaded, `solve!` can write a restart file at regular intervals:

```julia
using MagnetoPhotonic, HDF5
solve!(ws; tstop = 200e-15, checkpoint_path = "run.h5", checkpoint_every = 5000)
```

[`resume_from`](@ref) continues from this file, either on the processor or on a graphics card:

```julia
ws = resume_from("run.h5", model, settings)
solve!(ws; tstop = 400e-15)
```

- The file contains the fields, the state of every term and monitor, the random numbers and the current mesh. On the same backend, the continued run
  is identical to an uninterrupted one.
- A new file replaces the previous one only once it is complete, so a failed write leaves the last valid file intact. Protection against a loss of
  power is not guaranteed.
- The package compares the model and the settings with those stored in the file. It cannot detect changes within user-defined functions or in the data
  that they read.
- [`checkpoint_info`](@ref) reports the contents of a file without loading the fields.
- A [`MagneticState`](@ref) or a [`SpinState`](@ref) can be saved separately with [`save_checkpoint`](@ref).

## Several processes

With MPI, several processes share one run, and each computes its part of the grid or mesh on its own processor or card:

```julia
using MagnetoPhotonic, HDF5, MPI

MPI.Init()
ws = discretize(model, YeeFDTD(dx = 5e-9); ranks = mpi_ranks())
solve!(ws; tstop = 200e-15, checkpoint_path = "run.h5", checkpoint_every = 5000)
r = results(ws)                                   # the same on every process
```

```
mpiexec -n 4 julia --project script.jl
```

All processes have to call the same functions in the same order. `results` returns the complete result on every process, whereas `fields` returns only
the part that belongs to the calling process. Restart files are independent of the number of processes.

On machines with several graphics cards, each process should be assigned its own card before the workspace is built:

```julia
using CUDA
node = MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(MPI.COMM_WORLD))
CUDA.device!(MPI.Comm_rank(node) % length(CUDA.devices()))
ws = discretize(model, settings; backend = CUDABackend(), ranks = mpi_ranks())
```

If the MPI library cannot access the memory of a card, `mpi_ranks(device_arrays = false)` routes the data through the host.

## What has been tested

!!! warning "Scaling on many cards has not been measured"
    The results have been tested, but the speed on several cards has not. All tests were performed on one computer with one graphics card, and no run
    has yet been made on several cards or several computers.

- Runs with 2 and 4 MPI processes agree with a single process. On meshes the fields are identical bit for bit, and on Yee grids they differ by at most
  1.3e-14.
- Restarts with a different number of processes produce the same fields.
- When one card exchanges data with itself, without a network, a mesh of 48,000 elements of degree 3 retains 79 % of its speed, and one of 10,368
  elements retains 57 %.

`examples/scaling_benchmark.jl` measures strong and weak scaling, and `examples/slurm` contains job scripts for clusters. Reports from such machines
are welcome.

## Limits

- Hybrid runs, [`SheetFilmGSTC`](@ref), [`design_gradient`](@ref) and [`roofline_report`](@ref) are restricted to one process.
- Every process builds the entire mesh and stores the entire magnet.
- To write a restart file, the first process collects the complete run in its memory.
- User-defined terms and monitors run on one process unless they declare support for several. The [Developer guide](@ref) explains how this is done.
