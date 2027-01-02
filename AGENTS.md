# AGENTS.md

Instructions for AI assistants that work on MagnetoPhotonic.jl. The documents listed below are authoritative. This file refers to them and adds
what an assistant in particular needs to know.

## Project

MagnetoPhotonic.jl simulates light in structures that contain magnets. It solves Maxwell's equations in the time domain on a Yee grid (`YeeFDTD`), on
a mesh (`NodalDGTD`) or on both (`HybridFDTD_DGTD`), together with the heat and the magnetization of the magnets. It requires Julia 1.12 or later and
is distributed under the GPL-3.0-only license. The folder `python` contains the package `magnetophotonic`, which calls the Julia package.

Version 1 has a new interface. Scripts written for version 0.3.0, on which the research paper is based, do not run with it, and
`docs/src/migration.md` lists the corresponding names.

## Required reading

Read the complete files before you act, since a title or a summary is not sufficient. If you cannot read them, stop and inform the person you work
for.

| Before | Read |
|---|---|
| any change | `CONTRIBUTING.md` and `AI_POLICY.md` |
| a change to the code | `docs/src/developer.md`: the protocol for terms and monitors, and the folders |
| a change to an equation, a symbol or a unit | `docs/src/theory.md` and `docs/src/notation.md` |
| a statement about accuracy | `docs/src/verification.md` and `docs/src/limits.md` |
| a change to the Python package | `docs/src/python.md` and the section "Python package" of `CONTRIBUTING.md` |
| a new example | the section "Adding an example" of `CONTRIBUTING.md` |
| the preparation of a release | `docs/src/releasing.md` |
| a proposal for new work | `TODO.md` |

`CONTRIBUTING.md` contains the commands for tests and documentation, and a table of the test parts that cover each folder. The first run of an
environment compiles for several minutes with little output, which does not indicate a fault. Run the affected parts instead of the whole suite, which
takes several hours.

## Rules for the code

- **Readability first.** Write code in which a physicist recognizes the equations: the same symbols, the same order, one step per function, and the
  equation with its source in the docstring. Prefer the simple form to the short or the clever one.
- **Small changes.** Change only what the task requires. If the work exceeds about 500 lines of code without tests and documentation, stop, and propose
  to the person you work for how it can be divided.
- **Simplicity.** Add no abstraction, keyword or special case that the task does not need. Search the code for an existing helper before you write a
  new one. Place code that needs a further package in `ext`.
- **Form.** New lines have at most 92 characters and new functions at most about 50 lines. `CONTRIBUTING.md` lists the other conventions. Existing
  code exceeds these limits in places and is not reformatted as a side effect.
- **Units.** Inputs and results are in SI units. `internal(units, x, Dimension())` and `si(units, x, Dimension())` convert them, with a dimension such
  as `ElectricField()` or `Rate()`.
- **Number types.** Fields can have single precision while sums have double precision. Convert constants to the type of the fields, since a literal such
  as `0.5` can otherwise promote a whole kernel to double precision.
- **Memory.** A step allocates no memory, which the part `quality` verifies.
- **Kernels on the processor.** With KernelAbstractions 0.10, a kernel with one element in each group has run twice for each element without an error
  message. The docstring of `group_of` in `src/dgtd/local_steps.jl` explains the remedy.
- **Order of the terms.** It follows from `acts_on`, `provides`, `needs` and `clock`. Code should not depend on the position of a term in the list.
- **Public names.** `test/public_api.jl` lists them. A new name also requires a docstring, a page in `docs/src/api`, and a counterpart in Python or an
  entry in `python/tests/test_coverage.py` that explains its absence.

## Results and tests

- Do not widen a tolerance, shorten a test or remove one in order to make it pass. Find the cause, or report it.
- Do not change a default value, an equation or a calibrated parameter as a side effect of other work.
- Report only numbers that have been computed or measured, with the conditions under which they were obtained. State which tests were not run.
- Take equations and material data from a source that you can name, and cite it.
- Test a derivative against finite differences, including cases in which several contributions cancel.
- Measure the speed before and after a change to the time loop, on the same computer and without other load.

## Files with special rules

- `docs/src/python_reference.md` is generated. Change the docstrings of the Python package and run `python docs/python_reference.py`.
- The notebooks in `python/notebooks` are stored with their outputs. Run them from the first to the last cell after a change.
- `SOURCE` in `python/src/magnetophotonic/_environment.py` names the tag of the Julia package that Python installs. It changes only with a release.
- `.gitignore` lists the files that do not belong in the repository, such as results, local manifests and credentials.

## Branches and commits

- Work on a branch, and do not commit to `main`.
- Commit, push, tag, publish or open a pull request only if the person you work for has asked for it. The same applies to comments in issues and
  reviews, which also state that an assistant wrote them.
- Follow the section "Commit messages" of `CONTRIBUTING.md`. Do not include personal data.
- Do not add an assistant as an author or co-author. Many tools insert a line `Co-authored-by:` by default, which has to be removed before the commit.

## Before a pull request

1. The change deals with one subject, is within the limit of size, and can be read next to its equations.
2. The affected parts of the test suite pass, and a new test covers the change.
3. New public names have docstrings with units.
4. The documentation and `CHANGELOG.md` describe the new behaviour.
5. The text of the pull request explains the reason for the change and refers to the issue.
6. The text names every AI model that was used, with its version and its task, and states what the author contributed, as described in `AI_POLICY.md`.
   Inform the person you work for of your exact model name and version. If you do not know it, say so and do not guess.
7. The person you work for has read the change, can explain it and has made a contribution of their own.
