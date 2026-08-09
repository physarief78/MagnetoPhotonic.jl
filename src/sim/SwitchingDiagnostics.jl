function _diagnostic_sign(x)
    xf = Float64(x)
    return xf > 0.0 ? 1.0 : (xf < 0.0 ? -1.0 : 0.0)
end

"""
    switching_diagnostics(m_TM_x, m_RE_x, m_TM_x0, m_RE_x0;
                          initial_magnetization=nothing, zero_tol=1e-2)

State-relative two-sublattice switching diagnostics. From a nonzero initial
state, a cell is switched when TM lies on the opposite branch from its initial
orientation and RE is antiparallel to it. From an M=0 start, the same mask is
reported as branch occupancy rather than a toggle. Pass `initial_magnetization`
when the caller knows the launch state; otherwise the reference is inferred
from the supplied initial arrays.
"""
function switching_diagnostics(m_TM_x, m_RE_x, m_TM_x0, m_RE_x0;
                               initial_magnetization::Union{Nothing,Symbol}=nothing,
                               zero_tol::Real=1e-2)
    n = length(m_TM_x)
    (length(m_RE_x) == n && length(m_TM_x0) == n && length(m_RE_x0) == n) ||
        throw(DimensionMismatch("switching diagnostic arrays must have the same length"))
    n == 0 && return (;
        switched_fraction=NaN,
        branch_occupancy=NaN,
        tm_reversed_fraction=NaN,
        re_reversed_fraction=NaN,
        switched_mask=Bool[],
        switch_reference=(initial_sign_TM=0.0, target_sign_TM=-1.0, zero_start=true),
    )

    ztol = Float64(zero_tol)
    if initial_magnetization === nothing || initial_magnetization == :equilibrium
        zero_start = maximum(abs, Float64.(m_TM_x0)) <= ztol &&
                     maximum(abs, Float64.(m_RE_x0)) <= ztol
        init_sign = zero_start ? 0.0 : _diagnostic_sign(sum(Float64, m_TM_x0))
    else
        mode_id = initial_magnetization_id(initial_magnetization)
        zero_start = mode_id == INITIAL_MAG_ZERO
        init_sign = mode_id == INITIAL_MAG_UP ? 1.0 :
                    mode_id == INITIAL_MAG_DOWN ? -1.0 : 0.0
    end
    target = zero_start ? -1.0 : -init_sign
    mask = Vector{Bool}(undef, n)
    tm_count = 0
    re_count = 0
    sw_count = 0
    @inbounds for i in 1:n
        tm_rev = target * Float64(m_TM_x[i]) > 0.0
        re_rev = target * Float64(m_RE_x[i]) < 0.0
        mask[i] = tm_rev && re_rev
        tm_count += tm_rev ? 1 : 0
        re_count += re_rev ? 1 : 0
        sw_count += mask[i] ? 1 : 0
    end
    frac = sw_count / n
    return (;
        switched_fraction=frac,
        branch_occupancy=zero_start ? frac : NaN,
        tm_reversed_fraction=tm_count / n,
        re_reversed_fraction=re_count / n,
        switched_mask=mask,
        switch_reference=(initial_sign_TM=init_sign, target_sign_TM=target, zero_start=zero_start),
    )
end
