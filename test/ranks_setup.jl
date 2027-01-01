# Ranks that are tasks of one process, for tests without MPI. The tests in mpi.jl start real processes.

"What the tasks of a team share: a table for the values of one collective call, and the messages on their way."
mutable struct Team
    count::Int
    lock::ReentrantLock
    changed::Threads.Condition
    slots::Vector{Any}
    given::Int
    taken::Int
    post::Dict{NTuple{4,Int},Any}
    failed::Bool
end
Team(count) = (l = ReentrantLock(); Team(count, l, Threads.Condition(l), Vector{Any}(undef, count), 0, 0, Dict{NTuple{4,Int},Any}(), false))

mutable struct TaskRanks <: MP.Ranks
    team::Team
    index::Int
    sent::Dict{NTuple{3,Int},Int}          # number of messages so far for each (from, to, tag)
    got::Dict{NTuple{3,Int},Int}
end
TaskRanks(team, i) = TaskRanks(team, i, Dict{NTuple{3,Int},Int}(), Dict{NTuple{3,Int},Int}())

MP.rank_index(r::TaskRanks) = r.index
MP.rank_count(r::TaskRanks) = r.team.count

function wait_for(ready, t::Team)
    while !ready()
        t.failed && error("another rank has failed")
        wait(t.changed)
    end
    t.failed && error("another rank has failed")
end

function MP.share_objects(r::TaskRanks, x)
    t = r.team
    lock(t.lock) do
        wait_for(() -> t.taken == 0, t)                   # everyone has left the last call
        t.slots[r.index] = deepcopy(x)
        t.given += 1
        t.given == t.count && notify(t.changed)
        wait_for(() -> t.given == t.count, t)
        all_of_them = deepcopy([t.slots...])
        t.taken += 1
        if t.taken == t.count
            t.given = t.taken = 0
            notify(t.changed)
        else
            wait_for(() -> t.taken == 0, t)
        end
        return all_of_them
    end
end
MP.sum_over_ranks!(r::TaskRanks, A::Array) = copyto!(A, reduce(+, MP.share_objects(r, A)))
MP.gather_objects(r::TaskRanks, x) = (all_of_them = MP.share_objects(r, x); r.index == 1 ? all_of_them : nothing)
MP.scatter_objects(r::TaskRanks, items) = MP.share_objects(r, items)[1][r.index]

function MP.start_exchange!(r::TaskRanks, messages)
    t = r.team
    lock(t.lock) do
        for m in messages
            k = (r.index, m.peer, m.tag_out)
            r.sent[k] = get(r.sent, k, 0) + 1
            t.post[(k..., r.sent[k])] = copy(m.sent)
        end
        notify(t.changed)
    end
    return messages
end
function MP.finish_exchange!(r::TaskRanks, messages)
    t = r.team
    lock(t.lock) do
        for m in messages
            k = (m.peer, r.index, m.tag_in)
            r.got[k] = get(r.got, k, 0) + 1
            wait_for(() -> haskey(t.post, (k..., r.got[k])), t)
            copyto!(m.got, pop!(t.post, (k..., r.got[k])))
        end
    end
    return nothing
end

"The results of `f(ranks)` on every one of `count` ranks."
function on_ranks(f, count)
    team = Team(count)
    tasks = map(1:count) do i
        Threads.@spawn try
            f(TaskRanks(team, i))
        catch err
            lock(() -> (team.failed = true; notify(team.changed)), team.lock)
            err isa ErrorException && err.msg == "another rank has failed" || @error "rank $i" exception = (err, catch_backtrace())
            err
        end
    end
    found = map(fetch, tasks)
    own = findfirst(x -> x isa Exception && !(x isa ErrorException && x.msg == "another rank has failed"), found)
    own === nothing || throw(found[own])
    return found
end

"A case of ranks_models.jl on several ranks: the results have to be those of the run on one, also after a restart with another number of ranks."
function check_on_ranks(name, case)
    mktempdir() do dir
        whole = whole_run(case, dir)
        @test all(maximum(x -> maximum(abs, x), getfield(whole.fields, F)) > 0 for F in (:E, :H))
        one, two = case.splits
        gaps = worst(on_ranks(r -> rank_gaps(case, whole, dir, r, one), prod(one)))
        again = worst(on_ranks(r -> resumed_gaps(case, whole, dir, r, two), prod(two)))
        serial = worst(on_ranks(r -> resumed_gaps(case, whole, dir, r, two; file = "one.h5"), prod(two)))
        @info "ranks: $name" gaps again serial
        @test gaps.field < 1e-13                                             # 7.4-A: the fields
        @test gaps.result < results_within(case)                             # 7.4-B: what the monitors return
        @test gaps.file < 1e-11                                              # 7.4-C: the restart file
        @test again.field < 1e-13 && again.result < results_within(case)     # distributed file, different partition
        @test serial.field < 1e-13 && serial.result < results_within(case)   # serial file, distributed reader
    end
end
