using Documenter

# Pull requests build the site without deployment credentials. Trusted push
# jobs set DOCS_DEPLOY=true and use the job-scoped GITHUB_TOKEN to update the
# gh-pages branch. GH_USER/GH_REPO must match the actual repository.
const GH_USER = "physarief78"        # GitHub username (repo owner)
const GH_REPO = "MagnetoPhotonic.jl" # repository name

makedocs(
    sitename = "MagnetoPhotonic.jl",
    authors = "Muhammad Arief Mulyana",
    build = get(ENV, "DOCS_BUILD_DIR", "build"),
    repo = Remotes.GitHub(GH_USER, GH_REPO),
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://$(GH_USER).github.io/$(GH_REPO)",  # VERIFY
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "Introduction" => "introduction.md",
        "Fundamentals" => "fundamentals.md",
        "Getting Started" => "getting_started.md",
        "Tutorials" => [
            "EM-FDTD" => "em_fdtd.md",
            "Magneto-Optic Switching" => "magneto_optics.md",
        ],
        "Capabilities" => "capabilities.md",
        "API Reference" => "api.md",
    ],
    # Keep the build resilient: missing-docstring / cross-ref issues warn instead of
    # erroring, so a local `docs/make.jl` run always produces a site.
    warnonly = true,
)

# Deployment is opt-in so local and pull-request builds never attempt a push.
if get(ENV, "DOCS_DEPLOY", "false") == "true"
    deploydocs(
        repo = "github.com/$(GH_USER)/$(GH_REPO).git",  # VERIFY
        devbranch = "main",
        push_preview = false,
    )
end
