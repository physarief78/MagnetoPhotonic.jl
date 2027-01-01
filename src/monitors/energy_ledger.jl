"""
    EnergyLedger(; every = 10, box = nothing, sphere = nothing)

Records the energy balance of a box before the first step and every `every` steps
thereafter: the energy stored and dissipated by each term inside the box, the energy that
has left through its faces, and their sum, which remains constant. The energy supplied by a
source counts as negative dissipation. Energies are per unit area (J/m²) in 1D, per unit
length (J/m) in 2D, and in J in 3D.

`box = (from, to)` specifies two opposite corners (m), with one coordinate per axis of the
scene. Along an axis that they cover completely, the box spans the scene. With
[`NodalDGTD`](@ref), `sphere = (center, radius)` (m), a circle in 2D, can replace the box. If
neither is given, the box is the whole scene. Absorbing layers ([`CPML`](@ref),
[`SphericalPML`](@ref), [`MurBoundary`](@ref)) do not report their energy and therefore have
to lie outside the box. All other terms have to report their energy
([`reports_energy`](@ref)).

The balance is exact on the Yee grid. Each site counts with its [`box_weight`](@ref):
1 inside the box, ½ on a face. In each step the energy

    Δt Σ_faces Σ_sites (Ē × H̄) · n̂ dA

leaves through the faces that are not perfectly conducting walls, with Ē the mean of E at
the start and the end of the step, H̄ the mean of the two H values on either side of the
face, n̂ the outward normal and dA the area of each site, weighted ½ on the edges of the
face.

On a DG mesh, the box consists of the elements whose centres lie in it. The powers are exact in this case
as well, and their time integrals are as accurate as the time stepping, of fourth order in Δt. With
[`ADER_LTS`](@ref), the elements of a box take different steps while the ledger is evaluated once in each
longest step. The sum then drifts by 10⁻⁵ to 10⁻² of the largest energy, and more strongly on coarser
meshes. The dissipation of `LinearMaxwell` is the energy that the upwind flux removes at the jumps
between elements, which indicates how well the mesh resolves the fields.
"""
struct EnergyLedger <: AbstractMonitor
    every::Int
    box::Union{Nothing,NTuple{2,Vector{Float64}}}
    sphere::Union{Nothing,Tuple{Vector{Float64},Float64}}
end

function EnergyLedger(; every::Integer = 10, box = nothing, sphere = nothing)
    every ≥ 1 || throw(ArgumentError("EnergyLedger needs every ≥ 1"))
    isnothing(box) || isnothing(sphere) || throw(ArgumentError("give an EnergyLedger either a box or a sphere"))
    return EnergyLedger(Int(every), box_si(box), sphere_si(sphere))
end

function validate_monitor(m::EnergyLedger, model, grid::YeeGrid{N}) where {N}
    m.sphere === nothing || throw(ArgumentError("YeeFDTD does not take an EnergyLedger sphere; use box = (from, to)"))
    m.box === nothing || (length(m.box[1]) == N && length(m.box[2]) == N) || throw(ArgumentError(
        "the corners of an EnergyLedger box in a $(N)D scene need $N coordinates each"))
    return nothing
end

# One face of the box through which energy can leave. E_b and E_c are the two components
# of E on the face, in cyclic order after the normal axis a: Sᵃ = EᵇHᶜ − EᶜHᵇ.
struct LedgerFace{A,Acc}
    axis::Int
    node::Int
    sign::Float64              # outward normal: −1 on the low face, +1 on the high face
    E_prev::A                  # Eᵇ and Eᶜ on the face at the last sample, two other axes × 2
    flux::Acc                  # Σ Δt Ēᵇ H̄ᶜ and Σ Δt Ēᶜ H̄ᵇ so far (Taccum)
    weight::Array{Float64,3}   # box weight × area of the sites of the two products (host)
    number::Int                # which face of the box this is
end

"Box weight × area, on a face normal to axis a, of the site of E component `comp` at I."
function face_weight(grid::YeeGrid, box::BalanceBox, a, comp, I)
    w = 1.0
    for t in 1:3
        t == a && continue
        ax, half = grid.axes[t], t == comp
        len = half ? (I[t] ≤ ncells(ax) ? ax.widths[I[t]] : 0.0) : dual_width(ax, I[t])
        w *= axis_weight(box, t, I[t], half) * len
    end
    return w
end

function ledger_face(grid::YeeGrid, box::BalanceBox, (a, g, sign), number, F, Tacc, backend)
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    sizes = plane_size(map(nsites, grid.axes), a)
    weight = zeros(sizes..., 2)
    for v in 1:sizes[2], u in 1:sizes[1]
        I = place(a, g, u, v)
        weight[u, v, 1] = face_weight(grid, box, a, b, I)      # Ēᵇ H̄ᶜ sits with Eᵇ
        weight[u, v, 2] = face_weight(grid, box, a, c, I)      # Ēᶜ H̄ᵇ sits with Eᶜ
    end
    return LedgerFace(a, g, sign, device_zeros(backend, F, sizes..., 2), device_zeros(backend, Tacc, sizes..., 2), weight, number)
end

struct EnergyLedgerState{F<:Tuple,K,R,B<:BalanceBox}
    ranks::R                              # that share the grid, or nothing
    every::Int
    box::B
    reporting::Vector{Int}                # the states whose energy the ledger lists
    faces::F
    accumulate!::K
    t::Vector{Float64}
    stored::Vector{Vector{Float64}}       # per sample, per listed term
    dissipated::Vector{Vector{Float64}}
    outflow::Vector{Float64}              # per sample, energy that has left through the faces
end

"The terms that a ledger lists. Throws if another one changes the fields inside the box."
function reporting_terms(m::EnergyLedger, box, grid, ctx)
    whole = m.box === nothing && m.sphere === nothing
    reporting = Int[]
    for (i, (term, state)) in enumerate(zip(ctx.terms, ctx.states))
        if reports_energy(term)
            push!(reporting, i)
        elseif any_rank(ranks_of(grid), changes_inside(state, box)::Bool)
            throw(ArgumentError("EnergyLedger: $(term_name(term)) changes the fields inside the balance box" *
                                (whole ? ", here the whole scene; give box = (from, to)" : "") *
                                box_hint(state, grid, ctx.units)))
        end
    end
    return reporting
end

function instantiate_monitor(m::EnergyLedger, grid::YeeGrid, ctx)
    box = m.box === nothing ? whole_grid(grid) : balance_box(grid, m.box...)
    check_tensor_box(ctx.material.tensor, box, grid, ctx.units)
    reporting = reporting_terms(m, box, grid, ctx)
    F, Tacc, backend = field_number(ctx), accum_type(ctx.precision), ctx.backend
    held((a, g, _)) = grid.part === nothing || g in owned_nodes(grid)[a]
    faces = Tuple(ledger_face(grid, box, f, i, F, Tacc, backend) for (i, f) in enumerate(flux_faces(box)) if held(f))
    return EnergyLedgerState(ranks_of(grid), m.every, box, reporting, faces, face_flux!(backend),
                             Float64[], Vector{Float64}[], Vector{Float64}[], Float64[])
end

# One step of the flux through a face, per site: Δt Ēᵇ H̄ᶜ and Δt Ēᶜ H̄ᵇ, with Ē the mean
# of E at the last sample and now, and H̄ the mean of H on the two sides of the face. `back` is
# the factor of H on the lower side: e^{−ikL} for a face at the start of a Bloch-periodic axis.
@kernel function face_flux!(flux, E_prev, @Const(E), @Const(H), a, g, back, dt)
    u, v = @index(Global, NTuple)
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    I = place(a, g, u, v)
    I⁻ = place(a, prev_index(g, size(H, a)), u, v)
    @inbounds begin
        Eb, Ec = E[I..., b], E[I..., c]
        flux[u, v, 1] += mean_product(dt * (E_prev[u, v, 1] + Eb) / 2, shifted(H[I⁻..., c], back) + H[I..., c]) / 2
        flux[u, v, 2] += mean_product(dt * (E_prev[u, v, 2] + Ec) / 2, shifted(H[I⁻..., b], back) + H[I..., b]) / 2
        E_prev[u, v, 1], E_prev[u, v, 2] = Eb, Ec
    end
end

"The factor e^{−ikL} of the fields before node g of an axis if they lie across its end, else 1."
phase_before(grid::YeeGrid, a, g) = g == 1 ? conj(grid.axes[a].wrap) : complex(1.0)

"Energy (internal units) that has left through a face so far."
function face_outflow(f::LedgerFace)
    F = Array(f.flux)
    return f.sign * sum(F[u, v, 1] * f.weight[u, v, 1] - F[u, v, 2] * f.weight[u, v, 2]
                        for u in axes(F, 1), v in axes(F, 2); init = 0.0)
end

function sample!(s::EnergyLedgerState, ws)
    dt = ws.n == 0 ? 0.0 : ws.grid.dt            # the call before the first step only records E
    foreach(s.faces) do f
        s.accumulate!(f.flux, f.E_prev, ws.E, ws.H, f.axis, f.node, phase_before(ws.grid, f.axis, f.node), dt;
                      ndrange = (size(f.E_prev, 1), size(f.E_prev, 2)))
    end
    ws.n % s.every == 0 || return nothing
    KernelAbstractions.synchronize(ws.backend)
    energies = [term_energetics(ws.states[i], ws, s.box) for i in s.reporting]
    push!(s.t, ws.t)
    push!(s.stored, all_sum(s.ranks, [Float64(e.stored) for e in energies]))
    push!(s.dissipated, all_sum(s.ranks, [Float64(e.dissipated) for e in energies]))
    push!(s.outflow, all_sum(s.ranks, Float64(sum(face_outflow, s.faces; init = 0.0))))
    return nothing
end

result(s::EnergyLedgerState, ws::YeeWorkspace{N}) where {N} = ledger_table(s, ws, N)

"The samples of a ledger in SI units, for an N-dimensional scene."
function ledger_table(s, ws, N, weight = 1.0)
    W = weight * unit_scale(ws.units, energy_dimension(N))
    table(rows) = isempty(rows) ? zeros(0, length(s.reporting)) : permutedims(reduce(hcat, rows)) .* W
    stored, dissipated, outflow = table(s.stored), table(s.dissipated), s.outflow .* W
    total = vec(sum(stored; dims = 2) .+ sum(dissipated; dims = 2)) .+ outflow
    return (; t = s.t .* unit_scale(ws.units, Time()), total, terms = ws.term_names[s.reporting],
            stored, dissipated, outflow)
end
