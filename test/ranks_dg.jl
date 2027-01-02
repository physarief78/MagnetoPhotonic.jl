# Checks 7.4-E to 7.4-G: DG meshes on several ranks, which are tasks of this process. mpi/runtests.jl repeats the runs with MPI.
if !isdefined(@__MODULE__, :TaskRanks)
    include("ranks_setup.jl")
    include("ranks_models.jl")
end

@testset "Meshes on several ranks" begin                                     # 7.4-E: static meshes, local steps and meshes that change
    @testset "$name" for (name, build) in pairs(mesh_cases())
        check_on_ranks(name, build())
    end
end

@testset "Parts of a mesh" begin                                             # 7.4-F
    # A step along the Hilbert curve through a square or a cube is a step to a neighbour.
    for (D, bits) in ((2, 3), (3, 2))
        cells = vec([Tuple(I) .- 1 for I in CartesianIndices(ntuple(_ -> 2^bits, D))])
        keys = [MP.hilbert_key(X, bits) for X in cells]
        path = cells[sortperm(keys)]
        @test sort(keys) == 0:length(cells)-1
        @test all(sum(abs, path[i+1] .- path[i]) == 1 for i in 1:length(path)-1)
    end

    case = mesh_cases().ball()
    build(r; kwargs...) = discretize(case.model, case.settings; ranks = r, verbose = false, kwargs...)
    alone, parts = discretize(case.model, case.settings; verbose = false), on_ranks(r -> build(r).mesh, 5)
    own(m) = m.part.elements[1:m.part.owned]
    @test sort(reduce(vcat, own.(parts))) == 1:MP.nelements(alone.mesh)      # every element has one owner
    work = MP.element_costs(case.model, alone.mesh, alone.units, alone.steps.levels.level)
    share = [sum(work[own(m)]) for m in parts] ./ sum(work)
    @test maximum(share) < 1.05 / 5                                          # and all ranks have about the same work
    @test all(m.dt == alone.mesh.dt for m in parts)

    # Without the values of the other ranks the runs would differ: the comparison sees the exchange.
    deaf = on_ranks(3) do r
        ws, whole = build(r), nothing
        foreach(h -> isempty(h.out) || fill!(h.out, first(h.out)), (ws.ghosts.plain, ws.ghosts.predict..., ws.ghosts.correct...))
        fields(go!(ws, 20))
    end
    true_fields = fields(go!(alone, 20))
    @test maximum(i -> maximum(abs, deaf[i].E.x .- true_fields.E.x[:, own(on_ranks(r -> build(r).mesh, 3)[i])]), 1:3) > 1e-6 * maximum(abs, true_fields.E.x)
end

@testset "Set-up of meshes on several ranks" begin                           # 7.4-G
    size = (1208e-9, 300e-9)
    model = MaxwellModel(Scene(s -> add!(s, Box(RANK_METAL; from = (600e-9, 0.0), to = (608e-9, 300e-9))); size); terms = (LinearMaxwell(), DispersivePoles()))
    mesh = cut_mesh(rectangle_mesh(size = (1200e-9, 300e-9), n = (8, 2)), 1, 600e-9, 8e-9)
    build(r; settings = NodalDGTD(; mesh, degree = 2), kwargs...) = discretize(model, settings; ranks = r, verbose = false, kwargs...)
    refused(message, count; kwargs...) = @test_throws message redirect_stderr(() -> on_ranks(r -> build(r; kwargs...), count), devnull)
    refused("SheetFilmGSTC does not run on several ranks yet", 2; settings = NodalDGTD(; mesh, degree = 2, film = SheetFilmGSTC()))
    refused("NodalDGTD finds the parts of its mesh by itself", 2; split = (2, 1))
    refused("use fewer ranks", 50)

    # A dipole in a metal belongs to only one rank. Its peers must reject it too.
    domain = (1200e-9, 300e-9)
    scene = Scene(s -> add!(s, Box(RANK_METAL; from = (300e-9, 0.0), to = (600e-9, 300e-9))); size = domain)
    invalid = MaxwellModel(scene; terms = model.terms, sources = (dg_dipole((488e-9, 110e-9), :x),))
    local_steps = NodalDGTD(mesh = rectangle_mesh(size = domain, n = (8, 2)), degree = 2, stepper = ADER_LTS())
    rejected = on_ranks(2) do r
        try
            discretize(invalid, local_steps; ranks = r, verbose = false)
            false
        catch err
            err isa ArgumentError && occursin("outside dispersive media", sprint(showerror, err))
        end
    end
    @test rejected == [true, true]

    said = sprint(io -> MP.preflight(io, first(on_ranks(build, 2)), NodalDGTD(; mesh, degree = 2)))
    @test occursin(r"ranks     2: parts of 1\d to 1\d elements along a curve", said)
    @test only(on_ranks(r -> fields(go!(build(r), 5)).t, 1)) > 0             # one rank is a run like any other
end
