# The documentation site. Every `@example` block runs during the build, and a broken link, a failing example or a public name
# without an entry in the reference stops it.
#     julia --project=docs docs/make.jl
using Documenter, MagnetoPhotonic

const REPO = Remotes.GitHub("physarief78", "MagnetoPhotonic.jl")

makedocs(;
    sitename = "MagnetoPhotonic.jl",
    authors = "Muhammad Arief Mulyana",
    modules = [MagnetoPhotonic],
    checkdocs = :public,
    build = get(ENV, "DOCS_BUILD_DIR", "build"),
    repo = REPO,
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://physarief78.github.io/MagnetoPhotonic.jl",
        edit_link = "main",
        size_threshold = 600_000,                 # the reference pages are long
        size_threshold_warn = 400_000,
    ),
    pages = [
        "Home" => "index.md",
        "Getting started" => "getting_started.md",
        "Choosing a solver" => "choosing_a_solver.md",
        "Python" => ["Python guide" => "python.md", "Python reference" => "python_reference.md"],
        "Guide" => [
            "Scenes and media" => "guide/scenes_and_media.md",
            "Sources, boundaries and monitors" => "guide/sources_and_monitors.md",
            "Magnetophotonics" => "guide/magnetophotonics.md",
            "Inverse design" => "guide/inverse_design.md",
            "Advanced solvers" => "guide/advanced_solvers.md",
            "Performance" => "guide/performance.md",
            "Restart files and several processes" => "guide/distributed.md",
        ],
        "Mathematical formulation" => "theory.md",
        "Notation and conventions" => "notation.md",
        "Verification" => "verification.md",
        "Numerical limits" => "limits.md",
        "Examples" => "examples.md",
        "Developer guide" => "developer.md",
        "Making a release" => "releasing.md",
        "Coming from v0.3.0" => "migration.md",
        "Reference" => [
            "Models, scenes and media" => "api/models.md",
            "Terms" => "api/terms.md",
            "Sources, boundaries and ports" => "api/sources.md",
            "Monitors" => "api/monitors.md",
            "Solvers and runs" => "api/solvers.md",
            "Design, restart and performance" => "api/tools.md",
            "Extension protocol" => "api/protocol.md",
            "Internals" => "api/internals.md",
        ],
    ],
)

if get(ENV, "DOCS_DEPLOY", "false") == "true"
    deploydocs(; repo = "github.com/physarief78/MagnetoPhotonic.jl.git", devbranch = "main", push_preview = false)
end
