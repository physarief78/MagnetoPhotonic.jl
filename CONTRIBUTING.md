# Contributing to MagnetoPhotonic.jl

Error reports, corrections to the documentation, comparisons with measurements or other codes, and new physics are all welcome. This page explains how
to submit them, from the first report to the merged change. The [developer guide](https://physarief78.github.io/MagnetoPhotonic.jl/stable/developer/)
complements it: it describes the structure of the code and shows how to write a term, a monitor and a magnetic energy.

- [Principles](#principles)
- [Reporting an error](#reporting-an-error)
- [Before you begin](#before-you-begin)
- [Workflow](#workflow)
- [Tests](#tests)
- [Conventions for the code](#conventions-for-the-code)
- [Documentation](#documentation)
- [Commit messages](#commit-messages)
- [Review](#review)
- [Use of AI assistants](#use-of-ai-assistants)
- [License](#license)

## Principles

**1. Readability and closeness to the mathematics come first.** A physicist who knows the equations should be able to recognize them in the code and
to verify them line by line. This principle takes precedence over brevity, over additional features and, outside the time loop, over speed. In
particular:

- the code follows the order and the symbols of the derivation, and the docstring contains the equation and its source;
- a function performs one step of the calculation and has a name that describes this step;
- a comment explains the reason for a step that the equation does not show, such as a normalization or a shift by half a cell;
- an optimization that obscures the equation is confined to one function, which states the original form and the measured gain.

**2. Contributions are small.** A pull request deals with one subject and can be verified by a person in one sitting. As a guide, it changes at most
about 500 lines of code, without counting tests and documentation. A larger change is agreed in an issue first and then submitted in parts, each of
which works and is tested on its own. A large amount of code without this agreement is returned without a review, irrespective of how it was written.

**3. The core remains simple.** Simplicity takes precedence over the number of features. A feature for one special case does not enter the core, since
[terms, monitors and magnetic energies](https://physarief78.github.io/MagnetoPhotonic.jl/stable/developer/) can also be defined in a script or in a
separate package. A new keyword is justified if the existing ones cannot express the task, and it receives a default value that suits most users.

**4. Results are verified.** A new method is compared with an exact or independent result before it becomes part of the package.

## Reporting an error

Please open an [issue](https://github.com/physarief78/MagnetoPhotonic.jl/issues) that contains:

- a short script that reproduces the problem;
- the complete error message, or the result obtained and the result expected, with the source of the latter;
- the versions in use, as printed by `versioninfo()` and `pkgversion(MagnetoPhotonic)`. For runs on a graphics card, add the output of
  `CUDA.versioninfo()`. In Python, `python -m magnetophotonic` prints all versions.

Incorrect results are worth reporting even if no error message appears. Please first consult
[Numerical limits](https://physarief78.github.io/MagnetoPhotonic.jl/stable/limits/), which describes the cases in which results require particular
care.

Questions about the use of the package can be asked in an issue as well.

## Before you begin

Minor corrections can be submitted directly. For new physics, a new solver or a new public name, please open an issue first, so that the approach can
be agreed before the work begins. The [roadmap](TODO.md) lists planned work.

The following table shows what a change should contain:

| Change | Requirement |
|---|---|
| Correction of an error | a test that fails without the correction |
| New physics or a new numerical method | a comparison with an exact solution, or with an independent calculation if none exists; convergence under refinement; the equations and their source |
| New public name | a docstring that states the units, entries in `test/public_api.jl` and on a page in `docs/src/api`, and a counterpart in Python |
| Change to the time loop | the time per step before and after, measured on the same computer |
| Change of a default value or of existing results | the reason, in the pull request and in `CHANGELOG.md` |

The public names remain valid throughout version 1, so a change that breaks existing scripts has to wait for version 2.

## Workflow

Each change is developed on a branch of its own and enters `main` through a pull request. In the commands below, `upstream` is the official
repository and `origin` is your copy of it.

1. Fork the [repository](https://github.com/physarief78/MagnetoPhotonic.jl) on GitHub, then clone your fork and register the official repository:

   ```
   git clone https://github.com/your-name/MagnetoPhotonic.jl
   cd MagnetoPhotonic.jl
   git remote add upstream https://github.com/physarief78/MagnetoPhotonic.jl
   ```

2. Create a branch from the current state of `main`. Its name should describe the change:

   ```
   git fetch upstream
   git switch --create source-position-message upstream/main
   ```

3. Make the change and add a test for it. If users will notice the change, describe it in `CHANGELOG.md`.
4. Run the affected parts of the [test suite](#tests).
5. Commit the change in logical steps, and push the branch to your fork:

   ```
   git add src/terms/point_dipole.jl test/protocol.jl
   git commit
   git push --set-upstream origin source-position-message
   ```

6. Open a pull request into `main` on GitHub and complete the form. Its size follows from the second [principle](#principles).
7. To correct the pull request, push further commits to the same branch. It is updated automatically and does not have to be closed.
8. After the merge, the branch can be deleted:

   ```
   git switch main
   git branch --delete --force source-position-message
   git push origin --delete source-position-message
   ```

A small correction, for example of a typing error, can also be made in the browser. Open the file on GitHub and select the pencil symbol. GitHub then
creates the fork, the branch and the pull request.

## Tests

The suite is divided into parts, which are listed in `test/runtests.jl`. Start Julia in the folder of the repository with `julia --project` and name
the parts to be run:

```julia
using Pkg
Pkg.test(test_args = ["yee", "quality"])
```

Each part took between 4 and 67 minutes on GitHub, and the whole suite takes several hours in one process. The following parts cover the folders of
the code:

| Changed folder | Parts |
|---|---|
| `src/fdtd` | `yee`, `waves`, `magnets`, `quality` |
| `src/dgtd` | `dg`, `films`, `ports`, `steps`, `refinement`, `quality` |
| `src/hybrid` | `hybrid` |
| `src/geometry`, `src/materials` | `yee`, `dg`, `films`, `magnets` |
| `src/ports` | `ports`, `magnets` |
| `src/terms`, `src/monitors` | `yee`, `dg`, `films`, `ports`, `waves`, `magnets`, `quality` |
| `src/design` | `design`, `shapes`, `switching`, `spins` |
| `src/parallel` | `ranks`, `ranks_dg`, and the tests of several processes |
| `src/core` | `yee`, `dg`, `checkpoint`, `roofline`, `quality` |
| `ext` | `checkpoint`, and the tests of automatic meshes, several processes or graphics cards |

Optional features and the Python package have tests of their own:

| Tests | Commands |
|---|---|
| Automatic meshes | `julia --project=test/gmsh -e "using Pkg; Pkg.instantiate()"`, then `julia --project=test/gmsh test/gmsh/runtests.jl` |
| Several processes | `julia --project=test/mpi -e "using Pkg; Pkg.instantiate()"`, then `julia --project=test/mpi test/mpi/runtests.jl` |
| Graphics cards | the parts above with `MP_TEST_BACKEND=cuda`, in an environment that contains CUDA.jl |
| Python package | `pip install -e "python[test,examples]"`, then `pytest python` |

### Adding a test

Every correction and every new feature requires a test, so that the error does not return and later changes do not impair the feature. Tests are placed
in the file in `test` that covers the subject. A new file is added to one of the parts in `test/runtests.jl`. A test compares a number with a result
that was obtained independently, and states the tolerance:

```julia
@testset "permittivity of a Drude metal" begin
    ω, ωₚ, γ = 2.4e15, 1.3e16, 1e14                                # rad/s
    metal = Medium("metal"; eps_inf = 2.0, poles = (Drude(omega_p = ωₚ, gamma = γ),))
    @test permittivity(metal, ω) ≈ 2.0 - ωₚ^2 / (ω^2 + im * γ * ω) rtol = 1e-12
end
```

Simulations in tests should be as small as the accuracy allows. A tolerance should follow from the expected error of the method, and a comment should
explain it if this is not obvious.

## Conventions for the code

- New code follows the style of the file that contains it, with four spaces per level. Please leave unrelated lines as they are, since no automatic
  formatter is used.
- A line of new code has at most 92 characters, and a function has at most about 50 lines. Older code exceeds these limits in places. It is revised in
  separate pull requests, which leave the results and the speed unchanged.
- Types are written as `NodalDGTD` or `FluxSpectrum`, and functions as `guided_modes`. The name of a function that changes its argument ends with `!`.
- Variables carry the symbols of the equations, such as `ε₀` and `ω`, which the page
  [Notation and conventions](https://physarief78.github.io/MagnetoPhotonic.jl/stable/notation/) lists. Public keywords are written in plain letters,
  such as `omega_p`. Other names are complete words and are not shortened merely to save space.
- An internal function that serves only the code beside it begins with `_` and is placed next to that code.
- A function with several results returns them as a named tuple, `(; flux, power)`, and the caller unpacks them by name, as in
  `(; flux, power) = result(monitor)`. This prevents errors in the order of the values.
- Options are keyword arguments and are separated by a semicolon. Type parameters are written with braces, as in `where {T<:Real}`. Loops are written
  with `in`, for ranges as well.
- Inputs and results are in SI units. Only the solvers use internal units.
- Every public name has a docstring. For functions and types, it begins with the signature and states the units and default values. Internal functions
  require one only if their name and their code do not explain them.
- A step of the time loop allocates no memory. Its kernels are written with KernelAbstractions.jl, so that they run on the processor and on graphics
  cards. Code that needs CUDA, Gmsh, HDF5, MPI or Unitful belongs in `ext`.
- Error messages state what is wrong and how the user can correct it.

### Python package

The package in `python` translates arguments and results, whereas all calculations take place in Julia. The following conventions apply in addition:

- Names follow [PEP 8](https://peps.python.org/pep-0008/), as in `FluxSpectrum` and `guided_modes`. Classes, functions and arguments have the same
  names as in Julia, without the `!`, so that a script can be translated line by line.
- Physical parameters are passed by keyword. The default `None` stands for the default value of Julia, so that a value is defined in one place only.
- Options such as `axis="x"` are strings. Quantities are numbers or NumPy arrays in SI units.
- Docstrings follow the [style of NumPy](https://numpydoc.readthedocs.io/en/latest/format.html). They state the results, the parameters and the units.
- Lines of new code have at most 92 characters, and the code runs with Python 3.10.
- A public name is listed in `__all__` of its module and has a test that compares it with Julia. A Julia name without a counterpart is entered in
  `python/tests/test_coverage.py` together with the reason.

## Documentation

The documentation describes the present behaviour, so a change of the behaviour includes a change of the documentation. The following commands build
the site in `docs/build` and run all of its examples:

```
julia --project=docs -e "using Pkg; Pkg.instantiate()"
julia --project=docs docs/make.jl
```

Two parts of the documentation follow special rules. The page `docs/src/python_reference.md` is generated from the docstrings of the Python package,
and `python docs/python_reference.py` writes it again. The notebooks in `python/notebooks` are stored with their outputs, so they have to be run from
the first to the last cell before a change is committed.

Text is written in plain English with British spelling. A statement about accuracy or speed gives the number and the conditions of the measurement.

### Adding an example

An example shows how one task is solved, and a reader should be able to follow it without further explanation. Julia scripts belong in `examples`,
Python scripts in `python/examples` and notebooks in `python/notebooks`. An example consists of four parts:

1. a comment or docstring at the top that states the aim and the command that runs the script;
2. the media and the scene, with the units and the source of each material constant;
3. the model and the run;
4. the result, printed beside an exact solution, a published value or the result of another solver.

An example should be as short as the task allows and finish within a few minutes on a processor. If it takes longer, the comment at the top states the
time. It generates its figures itself, since image files of scripts are not stored in the repository.

Every example is entered in a table on the page `docs/src/examples.md`. A notebook also requires a function in `python/tests/test_notebooks.py` that
verifies its results. The scripts in `examples` are not run by the tests at present, so the pull request contains their printed results.

## Commit messages

A commit message should be understandable to a reader who has not seen the change, as in this example:

```
State the position of a source outside the scene

The error message named the source but not its position, so users could not
see which value was wrong. It now gives the position and the size of the
scene in metres.

Closes #12
```

- The first line summarizes the change in at most 72 characters and has no full stop at the end.
- A blank line separates it from the description.
- The description explains what was changed and why. The code shows how.
- A reference such as `Closes #12` or `See #12` connects the commit with an issue.

## Review

GitHub runs the tests on Julia 1.12 and on the latest version, tests the Python package, and builds the documentation. All of these jobs have to pass
before a merge. The review first considers whether the code can be read and compared with its equations, and then whether the results are correct and
whether the tests would detect an error. A request for changes is a normal part of this process.

One person maintains the package, so a review can take some time. The page
[Making a release](https://physarief78.github.io/MagnetoPhotonic.jl/stable/releasing/) describes how merged changes are published.

## Use of AI assistants

AI assistants may be used under the conditions in [AI_POLICY.md](AI_POLICY.md). In short, the author of a pull request is responsible for its content,
has verified it and has made a contribution of their own. Each pull request names every AI model that was used, with its version and its task.
[AGENTS.md](AGENTS.md) contains instructions for the assistants themselves.

## License

Contributions are distributed under the license of the package, the [GNU General Public License v3.0 only](LICENSE). Code from other projects requires
a compatible license and a reference to its origin.
