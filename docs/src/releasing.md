# Making a release

This page is intended for maintainers. It describes the steps from the last change to a published version, here called X.Y.Z. In Git commands, `origin`
is the official repository.

## Version number

The public names and keywords remain valid throughout version 1. The number of a release follows from its content:

| Change | Example |
|:--|:--|
| corrections only | 1.0.0 → 1.0.1 |
| new features, while existing scripts continue to run | 1.0.1 → 1.1.0 |
| existing scripts have to be changed | 1.1.0 → 2.0.0 |

A correction that changes results is named in `CHANGELOG.md` together with the size of the change.

## Files to change

The following files are changed on a branch and submitted as one pull request:

| File | Change |
|:--|:--|
| `Project.toml`, `python/pyproject.toml` | the version; a test verifies that both agree |
| `python/src/magnetophotonic/_environment.py` | `SOURCE`, which names the tag `vX.Y.Z` that Python installs |
| `python/README.md`, `docs/src/python.md`, `docs/src/examples.md`, the notebooks | the tag in the installation command, in the links and in stored outputs |
| `CITATION.cff` | `version` and `date-released` |
| `CHANGELOG.md` | the version and the date as the heading of the new section |
| `TODO.md` | removal of completed items |

The next command finds the places that still contain the previous tag:

```
git grep -n "vA.B.C" -- python docs/src
```

## Checks before the release

1. All jobs of the workflows CI, Python and Documentation pass.
2. The parts of the test suite that use a graphics card pass on a computer that has one, since the hosted machines have none. The
   [Developer guide](@ref) contains the command.
3. The time per step of a typical scene has not increased. [`roofline_report`](@ref) measures it.
4. A large release is preceded by a candidate. Its tag `vX.Y.Z-rc1` has no release on GitHub and no record on Zenodo. The installation from this tag is
   tested in Julia and in Python, each in an empty environment, with one example.

## Tag

After the pull request has been merged into `main` and the jobs on `main` have passed, the version receives an annotated tag:

```
git switch main
git pull --ff-only
git tag -a vX.Y.Z -m "MagnetoPhotonic.jl vX.Y.Z"
git push origin vX.Y.Z
```

The tag publishes the documentation, and the address `stable` then leads to the new version. A published tag is not moved. An error that is discovered
later is corrected in the next version.

## Publication on PyPI and in the General registry

Both registries are permanent: the files of a published version cannot be exchanged, and a version cannot be registered twice.

1. Start the workflow **PyPI** under "Actions" on GitHub with the tag and the index `testpypi`, and inspect the page of the trial version. Then start it
   again with the index `pypi`. PyPI recognizes the workflow as a trusted publisher, so neither a password nor a token is stored on GitHub.
2. Write the comment `@JuliaRegistrator register` on the commit of the tag. The pull request that it opens in the
   [General registry](https://github.com/JuliaRegistries/General) is merged automatically if all conditions are fulfilled, after three days for a new
   package and after 15 minutes for a new version. Questions of the reviewers are answered by a person, in their own words.

## Publication on GitHub and Zenodo

1. Create a release from the tag on GitHub, with the new section of `CHANGELOG.md` as its description.
2. Create the archive of the source code from the tag:

   ```
   git archive --format=zip --prefix=MagnetoPhotonic.jl-X.Y.Z/ -o MagnetoPhotonic.jl-X.Y.Z.zip vX.Y.Z
   ```

3. Open the record of the previous version on [Zenodo](https://doi.org/10.5281/zenodo.21866442) and select "New version". A "New upload" would receive
   an unrelated DOI. Replace the archive, and enter the version, the date and the description. Zenodo is not connected to GitHub, so this step does not
   take place automatically.
4. Inspect the draft before its publication, because the files of a published record cannot be exchanged.
5. Add the DOI of the new version to `identifiers` in `CITATION.cff` on `main`. The DOI in the README covers all versions and remains valid.
