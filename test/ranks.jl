# Checks 7.4-A to 7.4-D: runs on several ranks against the run on one, with the ranks as tasks of this process. mpi/runtests.jl repeats them with MPI.
# The runs on meshes are in ranks_dg.jl.
if !isdefined(@__MODULE__, :TaskRanks)
    include("ranks_setup.jl")
    include("ranks_models.jl")
end

"Ranks whose author has forgotten the methods."
struct UnfinishedRanks <: MP.Ranks end

@testset "Runs on several ranks" begin
    @testset "$name" for (name, case) in pairs(rank_cases())
        check_on_ranks(name, case)
    end
end

@testset "Set-up of runs on several ranks" begin
    case = rank_cases().box
    build(r; model = case.model, settings = case.settings, kwargs...) = discretize(model, settings; ranks = r, verbose = false, kwargs...)
    refused(message, count; kwargs...) = @test_throws message redirect_stderr(() -> on_ranks(r -> build(r; kwargs...), count), devnull)

    @test MP.split_counts((100, 100, 100), 8, (true, true, true)) == (2, 2, 2)
    @test MP.split_counts((1000, 100, 100), 4, (true, true, true)) == (4, 1, 1)
    @test MP.split_counts((100, 100, 100), 4, (true, true, true)) == (1, 2, 2)          # cuts across x take longer
    @test MP.split_counts((100, 100, 1), 4, (true, true, false)) == (2, 2, 1)
    @test_throws "use fewer ranks" MP.split_counts((10, 10, 1), 16, (true, true, false))
    @test reduce(vcat, [MP.part_cells(23, 5, i) for i in 1:5]) == 1:23

    # Together the ranks own every node of the grid once.
    ws = discretize(case.model, case.settings; verbose = false)
    owned = on_ranks(r -> MP.owned_nodes_whole(build(r).grid), 6)
    seen = zeros(Int, MP.array_size(ws.grid))
    foreach(own -> seen[own...] .+= 1, owned)
    @test all(==(1), seen)

    @test_throws "needs a method of MagnetoPhotonic.rank_count" MP.rank_count(UnfinishedRanks())

    # One rank is a run like any other.
    alone = only(on_ranks(r -> fields(go!(build(r), 20)), 1))
    @test alone.E == fields(go!(ws, 20)).E

    refused("ranks", 4; split = (3, 1, 1))
    refused("positive integer", 2; split = (2, 1, 1, 1))
    refused("positive integer", 2; split = (2.0, 1))
    @test_throws "split needs ranks" resume_from("unused.h5", case.model, case.settings; split = (2,))
    bad = UnfinishedRanks()
    @test_throws "design_gradient does not run" design_gradient(identity, case.model, case.settings; tstop = 1e-15, ranks = bad)
    @test_throws "design_gradient does not run" design_gradient(identity, identity, (a = 1,), case.settings; tstop = 1e-15, ranks = bad)
    dg = NodalDGTD(mesh = rectangle_mesh(size = (1e-6, 1e-6), n = (2, 2)))
    @test_throws "design_gradient does not run" design_gradient(identity, identity, (a = 1,), dg; tstop = 1e-15, ranks = bad)
    @test_throws "split needs ranks" discretize(case.model, case.settings; split = (2, 1, 1), verbose = false)
    refused("does not run on several ranks", 2; model = MaxwellModel(case.model.scene; terms = (LinearMaxwell(), DispersivePoles(), ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 1e-3))))
    @test on_ranks(r -> try roofline_report(build(r)); false catch err; err isa ArgumentError end, 2) == [true, true]
    Base.get_extension(MP, :MagnetoPhotonicMPIExt) === nothing && @test_throws "need MPI" mpi_ranks()

    said = sprint(io -> MP.preflight(io, first(on_ranks(build, 2)), case.settings))
    @test occursin("ranks     2: the grid in 1 × 1 × 2 parts, here the first one with 24 × 24 × 12 cells", said)

    # Each task needs its own workspace. A missing parent directory is
    # created on save. A directory as the destination is a genuine failure.
    mktempdir() do dir
        path = joinpath(dir, ".", "nested", "initial.h5")
        answers = on_ranks(2) do r
            part = build(r)
            saved = save_checkpoint(path, part)
            failed = try
                save_checkpoint(dir, part)
                false
            catch err
                occursin("checkpoint destination is a directory", sprint(showerror, err))
            end
            (saved, failed)
        end
        @test answers == fill((abspath(path), true), 2)
        @test isfile(abspath(path))
    end

    # Failure while assembling a checkpoint occurs before HDF5 opens the file.
    # Neither participant may continue to the next collective on its own.
    missing = on_ranks(2) do r
        try
            MP.gather_array!(zeros(3), MP.ListLayout(1:3), MP.ListLayout([r.index]), [1.0], r)
            false
        catch err
            occursin("no rank holds", sprint(showerror, err))
        end
    end
    @test missing == [true, true]
end
