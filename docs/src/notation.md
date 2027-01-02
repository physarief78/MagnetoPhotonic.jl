# Notation and conventions

The code uses the symbols of the equations. This page lists them together with their names in the code, so that both can be compared line by line. The
equations themselves are given in [Mathematical formulation](@ref).

## Unicode characters

In the Julia REPL and in editors with Julia support, a symbol is entered by its LaTeX name followed by the tab key: `\omega` gives ω, `\_0` gives ₀ and
`\^x` gives ˣ. The help mode of the REPL explains how to enter a character that has been pasted after `?`. Public keywords consist of plain letters, so
scripts can be written without special characters.

| Mark | Meaning | Examples |
|:--|:--|:--|
| ˣ ʸ ᶻ | components of a vector in comments and docstrings; variables in the code are named `Ex`, `Ey`, `Ez` | Eˣ, Hᶻ |
| ⁻ ⁺ on a quantity | its values before and after the step; at a face of a mesh, the values inside and outside the element | J⁻, J⁺; Z⁻, Z⁺ |
| ⁻ ⁺ on an index | the previous and the next index | i⁻, i⁺ |
| Δ | a difference or a step | ΔE, Δt |
| `_si` | a value in SI units within a solver | `nodes_si` |
| `!` at the end of a name | the function changes at least one of its arguments | `step!` |

## Units

Inputs and results are in SI units. The solvers use the units of [`OpticalUnits`](@ref), in which ``ε_0 = μ_0 = c_0 = 1``.
[`MagnetoPhotonic.internal`](@ref) and [`MagnetoPhotonic.si`](@ref) convert between the two. The equations of the magnets are an exception and are
solved in SI units. The constants are named `c₀`, `ε₀`, `μ₀`, `Z₀`, `k_B`, `μ_B` and `γ_e`, where the last is the gyromagnetic ratio of the electron.

## Light and media

| Symbol | Quantity | Name in the code | Public keyword | SI unit |
|:--|:--|:--|:--|:--|
| ``\mathbf E, \mathbf H`` | electric and magnetic field | `E`, `H` | | V/m, A/m |
| ``t, Δt`` | time and time step | `t`, `dt` | `tstop` | s |
| ``λ, ω`` | wavelength in vacuum, angular frequency ``2π c_0/λ`` | `λ`, `ω` | `wavelength` | m, rad/s |
| ``k_a`` | component of the Bloch wavevector | `k` | `x`, `y`, `z` of [`BlochPeriodic`](@ref) | rad/m |
| ``β`` | propagation constant of a guided mode | `β` | | rad/m |
| ``ε_∞`` | permittivity without the poles | `eps_inf` | `eps_inf` | 1 |
| ``\mathbf P, \mathbf J`` | polarization and current of a pole | `P`, `J` | | C/m², A/m² |
| ``ω_p, γ`` | plasma frequency and damping of a [`Drude`](@ref) pole | `omega_p`, `gamma` | `omega_p`, `gamma` | rad/s |
| ``Δε, ω_0, γ`` | strength, resonance and damping of a [`Lorentz`](@ref) pole | `delta_eps`, `omega_0`, `gamma` | the same | 1, rad/s, rad/s |
| ``S, S_1`` | coefficients of ``\mathbf E`` and ``∂_t \mathbf E`` in the equation of a pole | `S`, `S₁` | | rad²/s², rad/s |
| ``ω_c`` | rotation rate of a current about the magnetization | `omega_c` | `omega_c` | rad/s |
| ``\mathbf m`` | magnetization relative to its saturation | `m` | | 1 |

The kernels use ``S``, ``S_1``, ``ω_0^2`` and ``γ`` for every type of pole. `pole_parameters` calculates them from the public parameters.

## Yee grid

The arrays `E` and `H` have the size (Nˣ, Nʸ, Nᶻ, 3), and the last index numbers the component. The entry with the indices i, j, k lies at the following
position, where a half denotes the centre between two nodes:

| Component | Position | Component | Position |
|:--|:--|:--|:--|
| Eˣ | (i + ½, j, k) | Hˣ | (i, j + ½, k + ½) |
| Eʸ | (i, j + ½, k) | Hʸ | (i + ½, j, k + ½) |
| Eᶻ | (i, j, k + ½) | Hᶻ | (i + ½, j + ½, k) |

After a step, E is known at the time t and H at ``t - Δt/2``.

## Meshes

The fields of a mesh are stored in the array `q`, whose indices number the node, the component and the element. The components are (Eˣ, Eʸ, Hᶻ) in 2D and
(Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ) in 3D. All of them are known at the same time.

| Symbol | Quantity | Name in the code |
|:--|:--|:--|
| ``N`` | degree of the polynomials, `degree` of [`NodalDGTD`](@ref) | `N` |
| ``N_p`` | nodes of an element: ``(N+1)(N+2)/2`` in 2D, ``(N+1)(N+2)(N+3)/6`` in 3D | `Np` |
| ``N_{fp}`` | nodes of a face: ``N+1`` in 2D, ``(N+1)(N+2)/2`` in 3D | `Nfp` |
| ``K, K_c`` | number of elements, number of curved elements | `K`, `Kc` |
| ``r, s, t`` | coordinates in the reference element | `r`, `s`, `t` |
| ``\mathcal D_r, \mathcal D_s, \mathcal D_t`` | matrices of the derivatives along them | `Dr`, `Ds`, `Dt` |
| ``\mathcal M`` | mass matrix | `mass` |
| ``J, J^s`` | size of an element and of a face relative to the reference element | `J`, `sJ` |
| ``\mathbf n`` | outward normal of a face | `nx`, `ny`, `nz` |
| ``Z`` | impedance ``1/\sqrt{ε_∞}`` | `Z⁻` inside, `Z⁺` outside |

## Absorbing layers

| Symbol | Quantity | Keyword of [`CPML`](@ref) | SI unit |
|:--|:--|:--|:--|
| ``d`` | thickness of a layer | `thickness` | m |
| ``R`` | reflected amplitude at normal incidence | `reflection` | 1 |
| ``m`` | exponent of the profile | `order` | 1 |
| ``κ, σ, α`` | stretch, damping and shift of the layer | `kappa_max`, from `reflection`, `alpha_max` or `alpha` | 1, rad/s, rad/s |
| ``ψ`` | memory of a derivative across the layer | | |

## Magnets

| Symbol | Quantity | Public keyword | SI unit |
|:--|:--|:--|:--|
| ``\mathbf M, M_s`` | magnetization and its saturation, ``\mathbf m = \mathbf M/M_s`` | `saturation` | A/m |
| ``α`` | Gilbert damping | `damping` | 1 |
| ``γ`` | gyromagnetic ratio | `gyromagnetic_ratio` | rad/(s T) |
| ``F`` | density of a [`MagnetoPhotonic.MagneticEnergy`](@ref) | `energies` | J/m³ |
| ``\mathbf B`` | field that turns the magnetization, including ``-∂F/∂\mathbf m\,/M_s`` | | T |
| ``K`` | anisotropy energy | argument of [`UniaxialAnisotropy`](@ref) | J/m³ |
| ``A`` | exchange stiffness | argument of [`Exchange`](@ref) | J/m |
| ``β`` | strength of the [`InverseFaradayTorque`](@ref) | `strength` | T m²/W |

In a ferrimagnet, TM denotes the transition metal and RE the rare earth. A pair of values belongs to (TM, RE), and the first component of a vector lies
along the easy axis. [`Ferrimagnet`](@ref) lists the remaining symbols.

## Symbols with several meanings

Some symbols are established for different quantities in optics, magnetism and numerical mathematics. The code retains them, and the docstring of a
function defines the meaning that applies to it.

| Symbol | Meanings |
|:--|:--|
| ``γ`` | damping of a pole; gyromagnetic ratio |
| ``γ_e`` | gyromagnetic ratio of the electron (`γ_e` in the code); coefficient of the electronic heat in the equations of [`FourTemperatureLLB`](@ref) (`electron_heat`) |
| ``α`` | Gilbert damping; shift of an absorbing layer; the factor ``1/(Z^- + Z^+)`` of a face in 3D |
| ``β`` | propagation constant; strength of the inverse Faraday effect |
| ``J`` | current of a pole; Jacobian of an element; exchange energy |
| ``K`` | number of elements; anisotropy energy |
| ``M`` | magnetization; mass matrix |
| ``m`` | magnetization; exponent of the profile of a layer |
| ``N`` | degree of the polynomials; demagnetizing factors; number of dimensions |
| ``R`` | reflected amplitude of a layer; rate of the switching rule |
| ``S`` | strength of a pole; spin |
| ``T`` | temperature; number type of the fields |
| ``t`` | time; third coordinate of a reference tetrahedron |
