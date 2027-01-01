"""
    AbstractTerm

A physical effect in a model, such as the curl equations, dispersion, a source, an absorbing
boundary or the dynamics of a magnet. A term is a small struct that contains SI parameters.
The discretization converts it into a state with arrays in internal units on the device.

A term implements four methods:

    validate_term(term, model, grid)      # before allocation: a clear error if unsupported
    instantiate_term(term, grid, ctx)     # SI -> internal units; returns the state
    apply_term!(state, ws, phase, info)   # advances the term within one phase of a step
    term_energetics(state, ws, box)       # (; stored, dissipated) in a balance box

four traits that determine its schedule, [`acts_on`](@ref), [`clock`](@ref),
[`provides`](@ref) and [`needs`](@ref), and, if it keeps copies of past fields,
[`refresh_term!`](@ref).
"""
abstract type AbstractTerm end

"""
    validate_term(term, model, grid)

Throw an `ArgumentError` that states what has to be changed if `term` cannot run in `model`
on `grid`. The method is called before the fields and the term states are allocated.
"""
validate_term(::AbstractTerm, model, grid) = nothing

"""
    instantiate_term(term, grid, ctx) -> state

Build the state of `term` on `grid`: convert its SI parameters with `ctx.units`, and
allocate its arrays on `ctx.backend` in the types of `ctx.precision`. Quantities provided by
terms that were instantiated earlier are available in `ctx.coupling` (arrays) and
`ctx.providers` (states).
"""
function instantiate_term end

"""
    apply_term!(state, ws, phase, info::StepInfo)

Advance the term during `phase` (`HStep()`, `EStep()` or `EndStep()`) of the step described
by `info`. A method is required for each phase listed in `acts_on(term)`, and it may not
allocate.
"""
function apply_term! end

"""
    term_energetics(state, ws, box) -> (; stored, dissipated)

Return the energy stored in the variables of the term and the energy it has dissipated so
far inside the balance box `box`, with each site weighted by [`box_weight`](@ref), in
internal units (per unit area in 1D, per unit length in 2D). A source reports the energy it
has supplied as negative dissipation. `term_energetics(state, ws)` returns the energy on the
whole grid.
"""
term_energetics(state, ws, box) = (; stored = 0.0, dissipated = 0.0)
term_energetics(state, ws) = term_energetics(state, ws, whole_grid(ws.grid))

"""
    reports_energy(term) -> Bool

Whether [`term_energetics`](@ref) accounts for the complete effect of the term on the
energy, in any balance box. False by default. An [`EnergyLedger`](@ref) accepts a term that
does not report its energy only if the term changes no field inside the box
([`changes_inside`](@ref)), as in the case of absorbing layers outside it.
"""
reports_energy(::AbstractTerm) = false

"""
    changes_inside(state, box) -> Bool

Whether the term changes a field at a site of `box` that has a nonzero weight. This method
is called only for terms that do not report their energy, and it returns true by default.
"""
changes_inside(state, box) = true

# Advice appended to the error when a term changes fields inside a balance box.
box_hint(state, grid, units) = ""

"""
    refresh_term!(state, ws)

Called by [`set_initial_field!`](@ref) after it sets the fields. A term that keeps copies
of past fields, such as E at the previous step, updates them here. Does nothing by default.
"""
refresh_term!(state, ws) = nothing

"""
    acts_on(term) -> Tuple

The phases in which the term runs: some of `HStep()`, `EStep()`, `EndStep()`.
"""
acts_on(::AbstractTerm) = (EStep(),)

"""
    runs_at(state, phase) -> Bool

Whether the instantiated term performs any work in a phase that it lists in `acts_on`. The
schedule omits it from the phases in which it does not. True by default.
"""
runs_at(state, phase) = true

"""
    runs_in_stages(term) -> Bool

Whether the term takes part in the Runge–Kutta stages of a [`NodalDGTD`](@ref) step. A term that
does not, such as slow local physics, runs in the phase `EndStep()` after the step has been
completed. True by default.
"""
runs_in_stages(::AbstractTerm) = true

"""
    just_updated(state, info) -> Bool

Whether the term wrote its provided quantities in the phase `EndStep()` of the step `info`, for the
terms that run after it. True by default.
"""
just_updated(state, info) = true

"""
    clock(term)

How often the term runs: `EveryStep()` or `Every(n)`.
"""
clock(::AbstractTerm) = EveryStep()

"""
    provides(term) -> Tuple{Vararg{Symbol}}

The names of the coupling quantities that the term writes for other terms.
"""
provides(::AbstractTerm) = ()

"""
    needs(term) -> Tuple

The coupling quantities that the term reads: a `Symbol` denotes the value written earlier in
the same step, and [`Lagged`](@ref)`(name)` the value from the previous step.
"""
needs(::AbstractTerm) = ()

"""
    uses(term) -> Tuple{Vararg{Symbol}}

The coupling quantities that the term reads if another term of the model provides them. The providing term
then runs first.
"""
uses(::AbstractTerm) = ()

"""
    check_time_step(state, ws)

Called once the time step of a workspace is known. The method throws an error if the term cannot operate with this step,
and does nothing by default.
"""
check_time_step(state, ws) = nothing

"""
    Lagged(name)

A dependence on the value of `name` from the previous step. A cycle of couplings, such as
field → heating → damping → field, has to contain at least one `Lagged` link.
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

The arrays that correspond to the names in `provides(term)`.
"""
provided(state) = (;)

"Short name of a term for messages and the preflight summary."
term_name(t) = string(nameof(typeof(t)))
