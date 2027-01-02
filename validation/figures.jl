# The figures of the documentation page "Verification", drawn from the files in `validation/data`.
# Needs CairoMakie, in an environment of its own:
#     julia --project=<environment with CairoMakie> validation/figures.jl
using CairoMakie, DelimitedFiles

const DATA = joinpath(@__DIR__, "data")
const ASSETS = mkpath(joinpath(dirname(@__DIR__), "docs", "src", "assets"))
const INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
const BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

read_table(name) = readdlm(joinpath(DATA, name), ','; skipstart = 1)

set_theme!(Theme(fontsize = 14, textcolor = INK, backgroundcolor = :white,
    Axis = (xgridcolor = GRID, ygridcolor = GRID, xtickcolor = MUTED, ytickcolor = MUTED, xticklabelcolor = MUTED, yticklabelcolor = MUTED,
            topspinevisible = false, rightspinevisible = false, leftspinecolor = MUTED, bottomspinecolor = MUTED,
            titlealign = :left, titlefont = :regular, titlesize = 14)))

# The errors of a cavity against the size of the elements, one line for each degree. The degree is an order, so one hue from light to dark.
function convergence()
    table = read_table("convergence.csv")
    shades = ["#9cc4f2", "#6ba6ea", "#257de0", "#1a5cab", "#103b70"]
    figure = Figure(size = (640, 420))
    axis = Axis(figure[1, 1]; xscale = log2, yscale = log10, xlabel = "elements per wavelength", ylabel = "relative error",
                title = "A standing wave in a 2D cavity, on meshes of triangles",
                xticks = [3, 6, 12, 24] |> t -> (t .* (2.828427 / 3), ["2.8", "5.7", "11", "23"]),
                yticks = (10.0 .^ (-8:2:0), ["10⁻⁸", "10⁻⁶", "10⁻⁴", "10⁻²", "1"]))
    for degree in 1:5
        rows = table[table[:, 2] .== "DG degree $degree", :]
        x, y = Float64.(rows[:, 3]), Float64.(rows[:, 4])
        scatterlines!(axis, x, y; color = shades[degree], linewidth = 2, markersize = 9)
        text!(axis, x[end], y[end]; text = "degree $degree", align = (:left, :center), offset = (10, 0), color = INK)
    end
    xlims!(axis, 2.5, 36)
    save(joinpath(ASSETS, "convergence.svg"), figure)
end

# The spectra of a gold particle: the exact series as a line, the finest run of each solver as markers.
function spectra(file, unit, title; scale = 1)
    table = read_table(file)
    styles = (("Yee whole cells", "Yee, whole cells", ORANGE, :utriangle), ("DG", "mesh", BLUE, :circle), ("Hybrid", "hybrid", AQUA, :rect))
    figure = Figure(size = (760, 400))
    exact = table[table[:, 2] .== "exact", :]
    for (column, name) in ((3, "scattered"), (4, "absorbed"))
        axis = Axis(figure[1, column - 2]; xlabel = "wavelength (nm)", ylabel = column == 3 ? unit : "", title = "$title, $name light")
        lines!(axis, Float64.(exact[:, 1]), Float64.(exact[:, column]) ./ scale; color = INK, linewidth = 2, label = "exact")
        for (key, label, color, marker) in styles
            rows = table[table[:, 2] .== key, :]
            isempty(rows) && continue
            size = key == "DG" ? 13 : 8
            scatter!(axis, Float64.(rows[:, 1]), Float64.(rows[:, column]) ./ scale; color = key == "DG" ? :transparent : color,
                     strokecolor = color, strokewidth = key == "DG" ? 2 : 0, marker, markersize = size, label)
        end
        ylims!(axis, 0, nothing)
    end
    Legend(figure[2, 1:2], content(figure[1, 1]); orientation = :horizontal, framevisible = false)
    save(joinpath(ASSETS, replace(file, "_spectra.csv" => ".svg")), figure)
end

convergence()
spectra("gold_cylinder_spectra.csv", "width (nm)", "Cylinder")
spectra("gold_sphere_spectra.csv", "cross section (1000 nm²)", "Sphere"; scale = 1000)
