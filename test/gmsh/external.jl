# Independent MSH 2.2 fixture. Node IDs are sparse and the material is unnamed.
@testset "External physical regions" begin
    mktempdir() do dir
        path = joinpath(dir, "external.msh")
        header = raw"""
        $MeshFormat
        2.2 0 8
        $EndMeshFormat
        $Nodes
        4
        10 0 0 0
        30 1 0 0
        50 1 1 0
        70 0 1 0
        $EndNodes
        $Elements
        """
        write(path, header, "2\n1 2 2 17 4 10 30 50\n2 2 2 17 4 10 50 70\n\$EndElements\n")
        @test_throws ArgumentError read_msh(path)
        regions = Dict(17 => "vacuum")
        mesh = read_msh(path; scale = 1e-6, regions)
        @test mesh.tags.regions == [17, 17]
        g = assemble(Scene(size = (1e-6, 1e-6)), mesh)
        @test sum(g.J) ≈ 0.5
        write(path, header, "1\n1 3 2 17 4 10 30 50 70\n\$EndElements\n")
        @test_throws ArgumentError read_msh(path; regions)
    end
end
