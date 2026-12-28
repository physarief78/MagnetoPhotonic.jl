# Currents with given spectra: the source of the second run of `design_gradient`.
#
# At some sites of a Yee grid or nodes of a mesh and at the frequencies ω_k, the DFTs of the electric current J and of the magnetic current K are
# given,
#
#     ∂ₜH = −∇ × E − K,        ε ∂ₜE = ∇ × H − J .
#
# All currents share a few functions of time, one Gaussian pulse for each frequency,
#
#     J(t) = Re Σ_k c_k g_k(t),        g_k(t) = e^{−(t − t₀)²/2σ²} e^{−iω_k(t − t₀)} ,
#
# with the DFT ½ e^{iω t₀} Σ_k c_k σ√(2π) e^{−(ω − ω_k)²σ²/2} at ω. (Complex fields take the sum itself, without the ½.)
# The field that the second run finds at ω_k is proportional to the currents at that frequency, whatever they are at the others. So
# the given spectra of each frequency may be scaled before the run and the field scaled back after it. With factors
# that make neighbouring frequencies alike the currents become one short pulse; longer ones resolve what is left.

struct SpectralCurrents <: AbstractTerm
    ω::Vector{Float64}                                   # internal units
    σ::Float64
    t₀::Float64
    J::@NamedTuple{site::Vector{Int}, c::Matrix{ComplexF64}}      # sites of E, and the c_k of the current there, frequencies × sites
    K::@NamedTuple{site::Vector{Int}, c::Matrix{ComplexF64}}      # sites of H
end

"The time before and after the peak of the pulses, in units of σ."
const CURRENT_SPAN = 7

acts_on(::SpectralCurrents) = (HStep(), EStep())

"""
    SpectralCurrents(J, K, ω, σ, tolerance, F) -> (currents, scale)

The currents with the DFTs `J.spectrum` at the sites `J.site` of E, frequencies × sites, and the same for K and H, up to a factor for each
frequency: the field of these currents at ω_k times `scale[k]` is that of the given ones. Fields of the type F are real or complex.
The pulses have the duration σ, or twice, four times, … as much if that takes to meet the `tolerance`.
"""
function SpectralCurrents(J, K, ω, σ, tolerance, ::Type{F}) where {F}
    alike, scale = alike_rows([J.spectrum K.spectrum])
    c, longer = pulse_strengths(alike, ω, σ, tolerance)
    c .*= (F <: Real ? 2 : 1) / (longer * sqrt(2π))
    t₀, n = CURRENT_SPAN * longer, length(J.site)
    return SpectralCurrents(ω, longer, t₀, (; J.site, c = c[:, 1:n]), (; K.site, c = c[:, n+1:end])), scale .* cis.(-ω .* t₀)
end

"The rows of B divided by factors that give each the length 1 and the phase of the row before it, and these factors."
function alike_rows(B)
    out, factor = copy(B), ones(ComplexF64, size(B, 1))
    for k in axes(B, 1)
        row = view(out, k, :)
        overlap = k == 1 ? complex(1.0) : dot(view(out, k - 1, :), row)
        size_ = norm(row)
        factor[k] = abs(overlap) > 1e-6 * size_ ? size_ * overlap / abs(overlap) : size_
        row ./= factor[k]
    end
    return out, factor
end

"The largest strength of the pulses relative to the spectra: stronger ones that cancel each other would raise the error of the run."
const LARGEST_STRENGTH = 100

"""
    pulse_strengths(B, ω, σ, tolerance) -> (c, σ)

The c with Σ_k c_k e^{−(ω_j − ω_k)²σ²/2} = B_j at all frequencies, to the `tolerance` for rows of the length 1. Where
the pulses are too short to tell the frequencies apart, σ doubles.
"""
function pulse_strengths(B, ω, σ, tolerance)
    while true
        s, V = eigen(Symmetric([exp(-((a - b) * σ)^2 / 2) for a in ω, b in ω]))            # s increases
        parts = V' * B
        left_out(m) = sqrt(sum(abs2, view(parts, 1:m-1, :)))                               # by the vectors m, m + 1, …
        m = findlast(m -> left_out(m) ≤ tolerance, eachindex(ω))
        c = V[:, m:end] * (parts[m:end, :] ./ s[m:end])
        norm(c) * s[end] ≤ LARGEST_STRENGTH * norm(B) && return c, σ
        σ *= 2
    end
end

struct SpectralCurrentsState{I,C,V,G,K1,K2}
    ω::V
    σ::Float64
    t₀::Float64
    sites::NTuple{2,I}       # of H and of E
    rate::NTuple{2,C}        # the rates of the fields there for each of the pulses
    pulses::G                # g_k now
    elements::Vector{Int32}  # those of a mesh that hold the sites
    pulses!::K1
    add!::K2
end

SpectralCurrentsState(p::SpectralCurrents, sites, rates, elements, T, backend) =
    SpectralCurrentsState(to_device(backend, p.ω), p.σ, p.t₀, map(s -> to_device(backend, Int32.(s)), sites), map(r -> to_device(backend, Complex{T}.(r)), rates),
                          device_zeros(backend, Complex{T}, length(p.ω)), elements, pulses_at!(backend), add_currents!(backend))

function instantiate_term(p::SpectralCurrents, grid::YeeGrid, ctx)
    ε = ctx.material.eps_inf[Int.(Array(ctx.material.class)[p.J.site])]
    return SpectralCurrentsState(p, (p.K.site, p.J.site), (-p.K.c, -p.J.c ./ ε'), Int32[], field_type(ctx.precision), ctx.backend)
end

@kernel function pulses_at!(g, @Const(ω), τ, σ)
    k = @index(Global)
    @inbounds g[k] = exp(-(τ / σ)^2 / 2) * cis(-ω[k] * τ)
end

@kernel function add_currents!(F, @Const(site), @Const(rate), @Const(g), dt)
    i = @index(Global)
    @inbounds begin
        total = zero(eltype(F))
        for k in eachindex(g)
            total += number_of(eltype(F), reim(rate[k, i] * g[k])...)
        end
        F[site[i]] += dt * total
    end
end

apply_term!(s::SpectralCurrentsState, ws, ::HStep, info) = add_currents_to!(ws.H, s, 1, info.t, info.dt)
apply_term!(s::SpectralCurrentsState, ws, ::EStep, info) = add_currents_to!(ws.E, s, 2, info.t + info.dt / 2, info.dt)

function add_currents_to!(F, s::SpectralCurrentsState, i, t, dt)
    τ, sites = t - s.t₀, s.sites[i]
    (isempty(sites) || abs(τ) > CURRENT_SPAN * s.σ) && return nothing
    s.pulses!(s.pulses, s.ω, τ, s.σ; ndrange = length(s.pulses))
    s.add!(F, sites, s.rate[i], s.pulses, real(eltype(F))(dt); ndrange = length(sites))
    return nothing
end

describe(s::SpectralCurrentsState) = " ($(sum(length, s.sites)) sites, $(length(s.pulses)) frequencies)"

# Nodal DGTD: the sites are places in the array of all fields. The two copies of a mesh for complex fields take the real and the imaginary parts of the rates.

supports_dg(::SpectralCurrents) = true
validate_term(::SpectralCurrents, model, ::AbstractDGMesh) = nothing

function instantiate_term(p::SpectralCurrents, m::AbstractDGMesh, ctx)
    ctx.local_steps && throw(ArgumentError("SpectralCurrents need the stepper RungeKutta()"))
    element(site) = (site - 1) ÷ (ncomponents(m) * m.npad) + 1
    ε = [m.media[m.medium[element(s)]].eps_inf for s in p.J.site]
    K, J = (p.K.site, -p.K.c), (p.J.site, -p.J.c ./ ε')
    both((site, rate)) = ncopies(m) == 1 ? (site, rate) : ([site; twin_site.(Ref(m), site)], [rate -im .* rate])
    parts = map(both, (K, J))
    return SpectralCurrentsState(p, map(first, parts), map(last, parts), Int32.(sort!(unique!(map(element, reduce(vcat, map(first, parts)))))),
                                 field_type(ctx.precision), ctx.backend)
end

dg_active_elements(s::SpectralCurrentsState, K::Int) = s.elements

function apply_term!(s::SpectralCurrentsState, ws, ::RKStage, info)
    add_currents_to!(ws.res, s, 1, info.t, info.dt)
    add_currents_to!(ws.res, s, 2, info.t, info.dt)
    return nothing
end
