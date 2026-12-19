"""
    AbstractTerm

A physical effect in a model: the curl equations, dispersion, a source, an absorbing
boundary, later magnetization dynamics. A term is a small builder holding SI parameters.
The discretization turns it into a state with arrays in internal units on the device.

A term implements four methods:

    validate_term(term, model, settings)  # before allocation: a clear error if unsupported
    instantiate_term(term, grid, ctx)     # SI -> internal units; returns the state
    apply_term!(state, ws, phase, info)   # advances the term within one phase of a step
    term_energetics(state, ws)            # (; stored, dissipated) in internal units

and four traits that schedule it: [`acts_on`](@ref), [`clock`](@ref),
[`provides`](@ref) and [`needs`](@ref).
"""
abstract type AbstractTerm end

"""
    validate_term(term, model, settings)

Throw an `ArgumentError` that says what to change if `term` cannot run in `model` with the
discretization `settings`. Runs before anything is allocated.
"""
validate_term(::AbstractTerm, model, settings) = nothing

"""
    instantiate_term(term, grid, ctx) -> state

Build the state of `term` on `grid`: convert its SI parameters with `ctx.units`, and
allocate its arrays on `ctx.backend` in the types of `ctx.precision`. Quantities provided
by terms instantiated earlier are in `ctx.coupling` (arrays) and `ctx.providers` (states).
"""
function instantiate_term end

"""
    apply_term!(state, ws, phase, info::StepInfo)

Advance the term during `phase` (`HStep()`, `EStep()` or `EndStep()`) of the step
described by `info`. Defined for each phase listed in `acts_on(term)`. Must not allocate.
"""
function apply_term! end

"""
    term_energetics(state, ws) -> (; stored, dissipated)

Energy stored in the term's variables and energy it has dissipated so far, in internal
units (per unit area in 1D). Their sum over all terms is constant in a closed domain.
"""
term_energetics(state, ws) = (; stored = 0.0, dissipated = 0.0)

"""
    acts_on(term) -> Tuple

The phases in which the term runs: some of `HStep()`, `EStep()`, `EndStep()`.
"""
acts_on(::AbstractTerm) = (EStep(),)

"""
    clock(term)

How often the term runs: `EveryStep()` or `Every(n)`.
"""
clock(::AbstractTerm) = EveryStep()

"""
    provides(term) -> Tuple{Vararg{Symbol}}

Names of the coupling quantities the term writes for other terms.
"""
provides(::AbstractTerm) = ()

"""
    needs(term) -> Tuple

Coupling quantities the term reads: a `Symbol` for the value written earlier in the same
step, or [`Lagged`](@ref)`(name)` for the value from the previous step.
"""
needs(::AbstractTerm) = ()

"""
    Lagged(name)

A need for the value of `name` from the previous step. A cycle of couplings, such as
field → heating → damping → field, must contain at least one `Lagged` link.
"""
struct Lagged
    name::Symbol
end

need_name(name::Symbol) = name
need_name(l::Lagged) = l.name
is_lagged(::Symbol) = false
is_lagged(::Lagged) = true

"""
    provided(state) -> NamedTuple

The arrays behind the names in `provides(term)`.
"""
provided(state) = (;)

"Short name of a term for messages and the preflight summary."
term_name(t) = string(nameof(typeof(t)))
