# Mathematical formulation

## Conventions

Fields vary as ``e^{-iωt}``. Every spectrum is ``\tilde f(ω) = \sum_n f(t_n)\, e^{+iωt_n} Δt``, a wave along +x has the factor ``e^{i(kx - ωt)}``, and loss gives ``\mathrm{Im}\, ε > 0``.

All inputs and results are in SI units. Internally, lengths are measured in units of ``L_0 = 1`` µm and electric fields in units of ``E_0 = 1`` V/m,
with ``ε_0 = μ_0 = c_0 = 1``. The equations below are written in these units, and [`OpticalUnits`](@ref) lists the remaining ones. The physical
constants are those of CODATA 2022. [Notation and conventions](@ref) lists the symbols and their names in the code.

## Equations

```math
ε_∞ ∂_t \mathbf E = ∇ × \mathbf H - \mathbf J, \qquad ∂_t \mathbf H = -∇ × \mathbf E - ∂_t \mathbf M .
```

Here ``\mathbf J`` comprises the currents of the poles and the dipoles, and ``\mathbf M`` is the magnetization of a [`DynamicLLG`](@ref). The
permeability is that of vacuum everywhere.

Each pole of a dispersive medium with magnetization **m** obeys

```math
∂_t \mathbf P = \mathbf J, \qquad ∂_t \mathbf J = S\, \mathbf E + S_1\, ∂_t \mathbf E - ω_0^2\, \mathbf P - γ\, \mathbf J + ω_c\, \mathbf m × \mathbf J .
```

with constants given by [`Drude`](@ref), [`Lorentz`](@ref) or [`CriticalPoint`](@ref). The poles store the energy ``(J^2 + ω_0^2 P^2)/2S`` and
dissipate ``γ J^2/S``, whereas the product ``\mathbf m × \mathbf J`` does no work.

The equations for the heat and the magnetization of a ferrimagnet are given at [`FourTemperatureLLB`](@ref), those for a ferromagnet at
[`DynamicLLG`](@ref), and the effective field of circularly polarized light at [`InverseFaradayTorque`](@ref).

## The Yee grid

E and H are staggered in space and in time. One step consists of three parts:

1. H advances from ``t - Δt/2`` to ``t + Δt/2`` with the curl of E.
2. E advances from ``t`` to ``t + Δt`` with the curl of H, and the pole currents follow from a trapezoidal rule that is solved at each site.
3. Slow processes, such as the heating of a magnet, are updated.

In vacuum, the step is stable up to ``Δt = 1/\sqrt{\sum_a 1/Δ_a^2}``. With ``\mathbf H`` taken half a step before and half a step after, the energy

```math
W = \sum_{\text{E sites}} ε_∞ E^2 \frac{V}{2} + \sum_{\text{H sites}} H(t - \tfrac{Δt}{2})\, H(t + \tfrac{Δt}{2}) \frac{V}{2}
```

together with the energy of the poles, the losses and the outflow is constant to rounding error. [`EnergyLedger`](@ref) reports the individual
contributions. For a smooth field the error decreases as ``Δx^2``, although interfaces reduce this rate, as described at
[`AnisotropicSubpixel`](@ref).

## Discontinuous Galerkin

In each element, every field component is represented by a polynomial of degree N, with nodes on the faces of the element. Neighbouring elements do
not share values but exchange the upwind flux. At a face with the outward normal **n**, this flux adds the following terms to ``ε_∞ ∂_t \mathbf E``
and ``∂_t \mathbf H`` of an element:

```math
\mathbf f_E = \frac{Z^+\, \mathbf n × [\mathbf H] + [\mathbf E]_∥}{Z^- + Z^+}, \qquad
\mathbf f_H = Z^-\, \frac{Z^+\, [\mathbf H]_∥ - \mathbf n × [\mathbf E]}{Z^- + Z^+},
```

where ``[\,·\,]`` denotes the exterior value minus the interior one, ``∥`` the component along the face, and ``Z = 1/\sqrt{ε_∞}`` the impedance on
either side. The flux removes energy from jumps and never adds any, so it damps the part of the field that the mesh cannot resolve. The
[`EnergyLedger`](@ref) records this as a loss of [`LinearMaxwell`](@ref), which provides a direct measure of how well the mesh resolves the fields.

Elements at a curved interface are themselves curved. Their mass matrices are weight-adjusted according to Chan, Hewett and Warburton (2017), which
preserves the stability of the scheme.

Two methods are available for the integration in time:

- [`RungeKutta`](@ref) is a fourth-order low-storage method. It has the fourteen stages of Niegemann, Diehl and Busch (2012) in 3D with double
  precision, and the five of Carpenter and Kennedy (1994) otherwise.
- [`ADER_LTS`](@ref) uses a Taylor series of order N + 1 in each element, with steps of Δt, Δt/2, Δt/4 and so on. Neighbouring elements exchange the
  time integrals of their fluxes, which ensures that whatever leaves one element enters the other.

For a smooth field, the error decreases as ``h^{N+1}``.

## Absorbing layers

In a [`CPML`](@ref), each derivative across the layer is divided by the complex stretching factor

```math
s(ω) = κ + \frac{σ}{α - iω} .
```

where σ rises from zero to ``σ_\max = -(m + 1) \ln R / 2nd`` at the outer wall of a layer of thickness d, in a medium of index n. R is the amplitude
reflected at normal incidence in the continuum. At an angle θ the amplitude becomes ``R^{\cos θ}``, and the reflected power is accordingly
``R^{2\cos θ}``. [Numerical limits](@ref) compares this expression with the results of both solvers.

## Two solvers in one run

In [`HybridFDTD_DGTD`](@ref), the mesh receives the fields of the grid through the upwind flux at the faces of the box. The grid in turn takes the
fields of the mesh within a collar inside the box, where the weights rise smoothly from 0 to 1. As the mesh performs an even number of steps in each
step of the grid, both fields are known at the same times.

## Derivatives

[`design_gradient`](@ref) is based on Lorentz reciprocity. A second run sends light back from the monitors with the magnetization reversed, since
``\mathbf ε(\mathbf m)^\mathsf{T} = \mathbf ε(-\mathbf m)``, and the product of the two light fields yields all derivatives at once. If light changes
a magnet, the steps of the magnet are traversed in reverse order with the exact transpose of each step.

## References

- K. S. Yee, IEEE Trans. Antennas Propag. 14, 302 (1966).
- J. A. Roden and S. D. Gedney, Microw. Opt. Technol. Lett. 27, 334 (2000): CPML.
- C. Kottke, A. Farjadpour and S. G. Johnson, Phys. Rev. E 77, 036611 (2008): anisotropic smoothing.
- J. S. Hesthaven and T. Warburton, *Nodal Discontinuous Galerkin Methods* (Springer, 2008).
- J. Chan, R. J. Hewett and T. Warburton, SIAM J. Sci. Comput. 39, A2395 (2017): curved elements.
- M. H. Carpenter and C. A. Kennedy, NASA TM-109112 (1994); J. Niegemann, R. Diehl and K. Busch, J. Comput. Phys. 231, 364 (2012): Runge–Kutta methods.
- M. Dumbser, M. Käser and E. F. Toro, Geophys. J. Int. 171, 695 (2007): local time steps.
- A. Vial and T. Laroche, Appl. Phys. B 93, 139 (2008): the permittivity of gold.
- J. Gorchon et al., Phys. Rev. B 94, 184406 (2016); I. Radu et al., Nature 472, 205 (2011): constants of GdFeCo.
