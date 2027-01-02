# Objectives of `design_gradient` that are written in Python.
#
# The package differentiates an objective written in Julia with dual numbers, which NumPy cannot process. An objective in Python is evaluated instead
# at both sides of each number that the monitors provide. The differences for several distances are extrapolated to the distance zero, which leaves
# little more than rounding errors. The function may therefore use any library, and its evaluation takes little time compared with the two runs of the
# simulation.

"The value of a Python objective and its derivatives by the spectra of each run, like the method of the package for a function in Julia."
function MP.objective_slopes(f::PythonFunction{:objective}, runs)
    parts = map(MP.run_spectra, runs)
    numbers_of(i, k) = get(parts[i], MP.monitor_name(k), nothing)
    names = [pylist([String(k) for k in keys(run.monitors)]) for run in runs]
    known = IdDict{Any,Py}()
    seen = [Py[python_result!(known, monitor_result(run, k, numbers_of(i, k))) for k in keys(run.monitors)] for (i, run) in enumerate(runs)]
    evaluate(seen) = returned(Val(:number), f, f.call((RECORD[](n, pylist(r)) for (n, r) in zip(names, seen))...))

    value = evaluate(seen)
    isfinite(value) || throw(ArgumentError("the objective of design_gradient must be finite, got $value"))
    slopes, weight, doubt = [Float64[] for _ in runs], 0.0, 0.0
    pywith(pyimport("numpy").errstate(all = "ignore")) do _
        for (i, run) in enumerate(runs), (j, k) in enumerate(keys(run.monitors)), path in array_paths(numbers_of(i, k))
            "The objective with another array in the place of this one."
            function with_array(a)
                others = copy(seen)
                others[i] = copy(seen[i])
                others[i][j] = python_result(known, monitor_result(run, k, MP.with_arrays(numbers_of(i, k), nested(path, a))))
                return or_nan(() -> evaluate(others))
            end
            new, w, d = array_slopes(with_array, foldl(getindex, path; init = numbers_of(i, k)))
            append!(slopes[i], new)
            weight, doubt = max(weight, w), max(doubt, d)
        end
    end
    all(s -> all(isfinite, s), slopes) || throw(ArgumentError("the objective has no finite derivatives by the results of the monitors at this design"))
    doubt > 1e-6 * weight && @warn "The objective of design_gradient is not smooth at this design, or contains random numbers. Its gradient may be wrong."
    return value, Tuple(MP.with_numbers(p, s) for (p, s) in zip(parts, slopes))
end

"The result of a monitor with other numbers in its spectra."
function monitor_result(run, k, spectra)
    alone = merge(run, (; monitors = NamedTuple{(k,)}((run.monitors[k],)), results = NamedTuple{(k,)}((run.results[k],))))
    new = spectra === nothing ? (;) : NamedTuple{(MP.monitor_name(k),)}((spectra,))
    return only(MP.results_with(alone, new))
end

"The places of the arrays and numbers in nested results, in the order of their `numbers`."
array_paths(::Nothing) = []
array_paths(x) = [()]
array_paths(x::NamedTuple) = [(name, path...) for name in keys(x) for path in array_paths(x[name])]
nested(path, a) = foldr((name, x) -> NamedTuple{(name,)}((x,)), path; init = a)

"""
    python_result(known, x)

The result of a monitor for the objective. Its arrays cannot be changed, since the objective is called many times with them. Those that are `known`
from the first call are used again, and `python_result!` adds new ones.
"""
python_result(known, x) = to_python(x)
python_result(known, x::NamedTuple) = RECORD[](pylist([String(k) for k in keys(x)]), pylist([python_result(known, v) for v in values(x)]))
function python_result(known, x::AbstractArray{<:Number})
    haskey(known, x) && return known[x]
    a = to_python(x)
    a.setflags(write = false)
    return a
end
function python_result!(known, x)
    foreach_array(a -> known[a] = python_result(known, a), x)
    return python_result(known, x)
end
foreach_array(f, x) = nothing
foreach_array(f, x::AbstractArray{<:Number}) = (f(x); nothing)
foreach_array(f, x::NamedTuple) = foreach(v -> foreach_array(f, v), values(x))

"In the place of a monitor that has no derivatives: an object whose use raises an error."
function to_python(x::MP.NoGradient)
    message = try
        MP.no_gradient(x)
    catch e
        e.msg
    end
    return UNAVAILABLE[](message)
end

"The value of f, or NaN if the Python function in it raises an error, as a logarithm does beyond the range in which it is defined."
function or_nan(f)
    try
        return f()
    catch e
        e isa ArgumentError || e isa PyException && pyissubclass(e.t, pybuiltins.Exception) || rethrow()
        return NaN
    end
end

"""
    array_slopes(f, a) -> (slopes, weight, doubt)

The derivatives of the objective f(a) by all `numbers` of an array or number. `weight` is the largest derivative and `doubt` the largest estimated
error, both multiplied by the size of the numbers.
"""
function array_slopes(f, a)
    sizes = entry_sizes(a)
    largest = maximum(sizes; init = 0.0)
    slopes, errors = zeros(length(sizes)), zeros(length(sizes))
    # A joint perturbation can cancel even for a linear contrast of four samples.
    # NumPy objectives are opaque, so check each real degree of freedom separately.
    for i in eachindex(sizes)
        slopes[i], errors[i] = extrapolated(δ -> f(shifted(a, i, δ)), sizes[i], largest)
    end
    slopes, errors = refined(f, a, slopes, errors, largest)
    return slopes, largest * maximum(abs, slopes; init = 0.0), largest * maximum(errors; init = 0.0)
end

"""
    refined(f, a, slopes, errors, largest) -> (slopes, errors)

Repeats the differences that have not converged at much shorter distances. The maximum of a spectrum requires this, for example: its neighbours are
often lower by less than 1 %, so they become the maximum when they are changed by more.

An objective that rounds, or that calculates in single precision, appears to be constant at such distances. The new slopes are therefore used only if
they predict how the objective changes. Otherwise, the former ones remain, with their errors.
"""
function refined(f, a, slopes, errors, largest)
    tolerance = 1e-9 * maximum(abs, slopes; init = 0.0)
    uncertain = findall(>(tolerance), errors)
    (isempty(uncertain) || iszero(largest)) && return slopes, errors
    new, doubts = copy(slopes), copy(errors)
    for i in uncertain, h in (1e-5, 1e-7)
        doubts[i] > tolerance || continue
        slope, error = differences(δ -> f(shifted(a, i, δ)), h * largest)
        error < doubts[i] && ((new[i], doubts[i]) = (slope, error))
    end
    return predicts(f, a, new, largest) ? (new, doubts) : (slopes, errors)
end

"Whether the slopes predict the change of f(a) when all numbers change irregularly, by 1e-9 of the largest one or less."
function predicts(f, a, slopes, largest)
    scale = maximum(abs, slopes; init = 0.0)
    iszero(scale) && return false
    return all(1:2) do k
        u = [(r = sin(1e4 * sin(k + 2i)); copysign(0.5 + abs(r) / 2, r)) for i in eachindex(slopes)]
        δ = 1e-9 * largest
        change = (f(shifted(a, δ * u)) - f(shifted(a, -δ * u))) / 2δ
        abs(change - sum(slopes .* u)) ≤ 1e-5 * scale
    end
end

"The size of each of the `numbers` in a. The real and the imaginary part of a complex number have the size of its modulus."
entry_sizes(a::Real) = [abs(Float64(a))]
entry_sizes(a::AbstractArray{<:Real}) = Vector{Float64}(abs.(vec(a)))
entry_sizes(a::AbstractArray{<:Complex}) = repeat(Vector{Float64}(abs.(vec(a))), 2)

"The array a with δ added to number i. The real parts come first."
shifted(a::Real, i, δ) = a + δ
function shifted(a::AbstractArray, i, δ)
    b = Array{eltype(a) <: Complex ? ComplexF64 : Float64}(a)
    b[mod1(i, length(b))] += i > length(b) ? im * δ : δ
    return b
end

"The array a with δ[i] added to each number i."
shifted(a::Real, δ::Vector) = a + only(δ)
shifted(a::AbstractArray{<:Real}, δ::Vector) = a .+ reshape(δ, size(a))
shifted(a::AbstractArray{<:Complex}, δ::Vector) = a .+ reshape(complex.(δ[1:length(a)], δ[length(a)+1:end]), size(a))

"""
    extrapolated(f, size, largest) -> (slope, doubt)

The derivative of f(δ) at δ = 0 for a number of the given `size`, and an estimate of its error apart from rounding. The distances δ begin at 1 % of
this size. If it is much smaller than that of the `largest` number in the array, they begin at 1 % of the largest one, where rounding disturbs the
differences less, provided that these converge.
"""
function extrapolated(f, size, largest)
    iszero(largest) && return differences(f, 1e-2)
    size ≥ 1e-3 * largest && return differences(f, 1e-2 * size)
    wide = differences(f, 1e-2 * largest)
    (last(wide) ≤ 1e-9 * abs(first(wide)) || iszero(size)) && return wide
    narrow = differences(f, 1e-2 * size)
    return last(narrow) < last(wide) ? narrow : wide
end

"Centred differences at the distances h, h/2, h/4, …. Each halving eliminates one more power of h² from the error (Ridders' method)."
function differences(f, h)
    rounding = 0.0
    function centred(h)
        above, below = f(h), f(-h)
        rounding = 4eps() * max(abs(above), abs(below)) / h
        return (above - below) / 2h
    end
    # A finite objective may only be defined locally. Start the extrapolation
    # table at the first valid pair so a failed probe cannot poison later rows.
    slope = centred(h)
    for _ in 1:20
        isfinite(slope) && break
        h /= 2
        slope = centred(h)
    end
    isfinite(slope) || return NaN, Inf
    previous, doubt = [slope], Inf
    for k in 1:5
        row = [centred(h / 2^k)]
        isfinite(row[1]) || break
        foreach(j -> push!(row, row[j] + (row[j] - previous[j]) / (4^j - 1)), 1:k)
        change = abs(row[end] - previous[end])
        change ≤ 20rounding && return row[end], 0.0
        change < doubt && ((slope, doubt) = (row[end], change))
        doubt ≤ 1e-11 * abs(slope) && break
        previous = row
    end
    return slope, doubt
end

# ---------------------------------------------------------------------------------------
# Objectives that are given as a text in Julia.

"The place in which such a text is evaluated. It knows the names of the package."
module Texts
using MagnetoPhotonic
end

# The same text gives the same function, which Julia compiles once.
const FUNCTIONS = Dict{String,Function}()

function julia_function(text::String)
    f = get!(FUNCTIONS, text) do
        f = Core.eval(Texts, Meta.parse(text))
        f isa Function || throw(ArgumentError("the text of an objective has to be a function in Julia, such as \"r -> r.ahead.flux[1]\", got $(repr(text))"))
        return f
    end
    return pyjl(f)
end

# ---------------------------------------------------------------------------------------

"The gradient of a design, the printed summaries and the warnings."
function design_gradient(request, verbose::Bool, name::String)
    text, (r, found) = with_printed_text(() -> invoke(request; verbose, backend = backend(name)), verbose)
    return pytuple((to_python(merge(r, (; results = counted_from_zero(r.results)))), text, pylist(found)))
end

counted_from_zero(r::NamedTuple) = map(from_zero, r)
counted_from_zero(r::Tuple) = map(counted_from_zero, r)
