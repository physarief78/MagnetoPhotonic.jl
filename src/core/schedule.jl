# Phases of a time step and clocks of the terms.

"The half step that advances H from t − dt/2 to t + dt/2, using E at t."
struct HStep end

"The half step that advances E from t to t + dt, using H at t + dt/2."
struct EStep end

"The end of a step: local equations that do not change the fields."
struct EndStep end

"A term that runs at every step."
struct EveryStep end

"""
    Every(n)

A term that runs at every `n`-th step, intended for slow physics such as 4TM-LLB.
"""
struct Every
    n::Int
    function Every(n::Integer)
        n ≥ 1 || throw(ArgumentError("Every(n) needs n ≥ 1, got $n"))
        return new(n)
    end
end

fires(::EveryStep, n) = true
fires(c::Every, n) = n % c.n == 0

"""
    StepInfo(n, t, dt)

The information that `apply_term!` receives about the current step: its index `n` (the step
leads from tₙ to tₙ₊₁), the time tₙ and the time step, in internal units.
"""
struct StepInfo
    n::Int
    t::Float64
    dt::Float64
end
