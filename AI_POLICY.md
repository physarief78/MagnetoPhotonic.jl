# Use of AI assistants

AI assistants can be used for contributions to MagnetoPhotonic.jl. The results of this package support scientific work, and the following rules
therefore ensure that people remain responsible for them. They are modelled on the policies of the
[Atomic Simulation Environment](https://docs.ase-lib.org/development/vibecoding.html) and of
[DFTK.jl](https://github.com/JuliaMolSim/DFTK.jl/blob/master/CONTRIBUTING.md).

## Responsibility and authorship

- The author of a pull request is responsible for all of its content, irrespective of how it was written. They understand the change and can explain
  each part of it.
- The pull request contains a contribution of the author beyond the request to an assistant. This can be the derivation, the choice of the method, a
  test, a measurement or a comparison with a reference. A change that anyone could obtain with the same request is usually not accepted.
- Code from an assistant is verified in the same way as any other code, by a comparison with an exact or independent result. An assistant's statement
  that the code is correct does not replace this comparison.
- Equations, constants and material data are checked against their original source, since assistants can state incorrect values convincingly.
- Assistants are not named as authors or co-authors of a commit. Authorship includes responsibility, which only people can assume.

## Disclosure

If an assistant was used for the research, the code, the tests, the documentation or the preparation of a pull request, the pull request states:

1. the name and the version of every model, such as "Claude Opus 5.6". The name of the program is not sufficient, since one program can use several
   models;
2. the task of each model;
3. the contribution of the author;
4. how the result was verified.

A few sentences are sufficient, for example:

> Claude Opus 5.6 drafted the kernel for graded grids and its tests. I derived the update equation, revised the code and compared the results with the
> exact transmittance of a film.

A pull request that lacks the name of a model is reviewed once the name has been added. Only the completion of single lines and corrections of spelling
or grammar require no statement.

## Sources and licenses

- Assistants often reproduce known methods without naming their origin. The author of the contribution finds the original publication or code and cites
  it in the docstring or in a comment.
- The author ensures that the contribution contains no code whose license is incompatible with the GPL-3.0-only license of this package.

## Review

- The limit on the size of a pull request in [CONTRIBUTING.md](CONTRIBUTING.md#principles) applies in particular to generated code, which is produced
  faster than a person can verify it. Large amounts of it are returned without a review.
- Authors read and revise the generated code before they request a review. They remove what is not needed and adapt the rest to the
  [conventions](CONTRIBUTING.md#conventions-for-the-code) of the package.
- Issues, comments and answers in a review are written by people. Text from an assistant that appears in them is marked as such, which includes
  translations. Imperfect English is no obstacle, and a personal answer is preferred to a polished one.

## Independence of the package

The package does not require an AI service or a proprietary model to run, and contributions should not introduce such a dependency. Clear code is
preferred to clever code, because other researchers have to be able to compare it with the equations.

## Use of AI assistants in this package

Version 1 was developed with extensive use of AI assistants, which wrote large parts of the code, the tests and the documentation according to the
specifications of the author:

| Model | Task |
|---|---|
| Claude Opus 5.5 and, after the model update, Claude Opus 5.6 | management and implementation of the code |
| Gemini Neon 4 | literature research, and the first implementation of the physics in code |
| GPT Astra 6.3 | assessment of the implemented code |

The author is responsible for the physics, the mathematics, the verification and the review. The accuracy of the solvers is documented by comparisons
with exact solutions in `test`, in `validation` and on the page
[Verification](https://physarief78.github.io/MagnetoPhotonic.jl/stable/verification/), which can be repeated independently. This section serves as the
disclosure for all contributions up to version 1.0.0.
