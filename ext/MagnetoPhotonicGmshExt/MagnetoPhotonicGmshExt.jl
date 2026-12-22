module MagnetoPhotonicGmshExt

using MagnetoPhotonic
import MagnetoPhotonic as MP
import Gmsh: gmsh

const cad = gmsh.model.occ
const grid = gmsh.model.mesh
const session_lock = ReentrantLock()

# The Gmsh API owns process-wide state. Keep an existing caller's model and options.
function with_model(f, options = Pair{String,Float64}[])
    lock(session_lock) do
        owner = gmsh.isInitialized() == 0
        owner && gmsh.initialize(String[], false)
        previous = gmsh.model.getCurrent()
        saved = Dict{String,Float64}()
        name = string(gensym("MagnetoPhotonic"))
        gmsh.model.add(name)
        try
            for (key, value) in ("General.Terminal" => 0, options...)
                saved[key] = gmsh.option.getNumber(key)
                gmsh.option.setNumber(key, value)
            end
            return f()
        finally
            gmsh.model.setCurrent(name)
            gmsh.model.remove()
            if owner
                gmsh.finalize()
            else
                for (key, value) in saved
                    gmsh.option.setNumber(key, value)
                end
                previous in gmsh.model.list() && gmsh.model.setCurrent(previous)
            end
        end
    end
end

const attempts = 6         # meshes tried before giving up on a target

include("geometry.jl")
include("groups.jl")

function generate(model, options, degree, save)
    D = MP.dimension(model.scene)
    D in (2, 3) || throw(ArgumentError("DG meshing requires a 2D or 3D scene"))
    save === nothing || check_path(save)
    # Keep CAD lengths near unity, well above OpenCASCADE tolerances.
    scale = maximum(model.scene.size)
    hi = something(options.h_max, minimum(model.scene.size) / 8)
    hi ≥ options.h_min || throw(ArgumentError("h_min exceeds the default h_max"))
    settings = ["Mesh.MeshSizeMax" => hi / scale,
                "Mesh.MeshSizeMin" => options.h_min / scale,
                "Mesh.MeshSizeFromCurvature" => 0,        # sized by the graded fields
                "Mesh.MeshSizeExtendFromBoundary" => 0,
                "Mesh.MeshSizeFromPoints" => 0,
                "Mesh.Algorithm3D" => 10,                 # HXT. Delaunay leaves flat cells on spheres
                "Mesh.ElementOrder" => 1, "Mesh.RecombineAll" => 0,
                "Mesh.MshFileVersion" => 4.1, "Mesh.SaveAll" => 0,
                "Mesh.ScalingFactor" => scale, "General.NumThreads" => 1]
    scene = MP.with_images(model.scene, MP.periodic_axes(model, Val(D)))
    return with_model(settings) do
        layers, walls = geometry(model, scale, hi / scale, options, degree)
        for attempt in 1:attempts
            grid.generate(D)
            mesh = extract(Val(D), scale, Dict{Int,String}())
            region = mismatched_region(scene, mesh)
            ratio = isempty(layers) ? 0.0 : layer_ratio(model, mesh, degree)
            thin = ratio > 1 + 1e-10
            if isnothing(region) && !thin
                save === nothing || gmsh.write(abspath(save))
                return mesh
            end
            if region !== nothing
                # A straight chord can put the centroid of a coarse exterior
                # simplex inside an inclusion. Remesh before elevation.
                if attempt == attempts || isempty(walls)
                    throw(ArgumentError("region mismatch at element $region. Increase curvature_grading or reduce h_max."))
                end
                for f in keys(walls)
                    walls[f] *= 0.75
                    set_wall_size(f, walls[f], hi / scale, options.growth)
                end
            end
            if thin
                attempt == attempts && throw(ArgumentError("PML resolution target missed after $attempts meshes. Reduce h_max or h_min."))
                for f in keys(layers)
                    layers[f] *= clamp(0.95 / ratio, 0.7, 0.95)
                    grid.field.setNumber(f, "VIn", layers[f])
                end
            end
            grid.clear()
        end
    end
end

function check_path(path)
    endswith(lowercase(path), ".msh") || throw(ArgumentError("expected a .msh file"))
end

function read_mesh(path, scale, regions)
    check_path(path)
    isfile(path) || throw(ArgumentError("missing mesh file $path"))
    isfinite(scale) && scale > 0 || throw(ArgumentError("mesh scale must be finite and positive"))
    return with_model() do
        gmsh.merge(abspath(path))
        D = Int(gmsh.model.getDimension())
        D in (2, 3) || throw(ArgumentError("expected a 2D or 3D mesh"))
        return extract(Val(D), Float64(scale), regions)
    end
end

end
