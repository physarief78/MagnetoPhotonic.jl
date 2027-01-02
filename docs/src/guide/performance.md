# Performance

## Precision

| Policy | Fields | Sums and time |
|:--|:--|:--|
| [`Float64Precision`](@ref) (default) | double | double |
| [`MixedPrecision`](@ref) | single | double |

Consumer cards perform double-precision arithmetic at a small fraction of their single-precision speed, which makes mixed precision the appropriate
choice for them. One run should nevertheless be repeated in double precision to verify the values that are reported. This check is most important for
weak effects, such as the Kerr rotation of a thin film or a small absorption.

## Before a run

`discretize` prints the grid, the memory, the time step and the estimated work per step. It also warns if the arrays occupy more than 95 % of the free
memory of the card. Under Windows, the driver then transfers memory to the host, and the run slows down considerably without reporting an error.

If the time step is short, the summary identifies the cause, which may be the smallest elements, an absorbing layer or the poles of a medium.

## Ways to a faster run

- On a graphics card, use mixed precision. On the processor, start Julia with `-t auto` to enable all threads.
- Restrict the number of wavelengths and the size of the monitor surfaces, since each wavelength of a [`FluxSpectrum`](@ref) requires memory and time
  at every sample.
- Choose [`ADER_LTS`](@ref) if a few elements are much smaller than the rest, and [`HybridFDTD_DGTD`](@ref) if the curved region is small.
- On a mesh, prefer a thick absorbing layer. A thin one requires small elements, which then determine the time step.
- Select `tstop` with care, because a run ends only at that time. A [`FieldTrace`](@ref) shows when the light has left the scene.

## Measure it

[`step_work`](@ref) estimates the memory traffic and the number of operations per step. [`roofline_report`](@ref) measures the time of a step and
relates it to the capability of the card:

```julia
report = roofline_report(ws; measure_stream = true)
println(report)
```

As the report advances `ws`, it should be given a separate workspace. The step times are measured, whereas bandwidth and operations are derived from a
model of the work; reports are therefore comparable only for the same problem.

The following values were measured on an RTX 3050 with 6 GB:

| Problem | Precision | Result |
|:--|:--|:--|
| Yee, 128³ cells | mixed | 1.09 ms per step |
| Yee, 192³ cells | mixed | 4.33 ms per step |
| Straight tetrahedra, degree 4, 10,368 elements | mixed | 59 % of the nominal bandwidth |
| Straight tetrahedra, degree 4, 24,576 elements | mixed | 61 % of the nominal bandwidth |

`examples/roofline_benchmark.jl` repeats the measurement on other hardware.
