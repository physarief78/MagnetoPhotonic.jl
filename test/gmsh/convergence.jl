# PEC cavity, H_z = cos(πx/L) cos(πct/L). Compare at the actual final time.
function cavity_error(n)
    L = 1e-6
    m = model(Scene(size = (L, L)))
    ws = discretize(m, NodalDGTD(mesh = GmshMesher(h_max = L / n), degree = 2);
                    verbose = false)
    set_initial_field!(ws, (x,y) -> (0., 0., 0.); H = (x,y) -> (0., 0., cospi(x/L)))
    solve!(ws; tstop = 0.3L / 299792458)
    f = fields(ws)
    exact = cospi.(f.x ./ L) .* cospi(299792458 * f.t / L)
    return sqrt(sum(abs2, f.H.z .- exact) / sum(abs2, exact))
end

@testset "Automatic DG cavity refinement" begin
    errors = cavity_error.((4, 8, 16))
    @info "Relative H_z errors on generated meshes" errors
    @test errors[2] < errors[1] / 3
    @test errors[3] < errors[2] / 3
end
