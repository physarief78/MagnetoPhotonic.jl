# MagnetoPhotonic.jl v0.2.0 release checklist

This checklist intentionally leaves all index, commit, tag, push, GitHub, and
Zenodo actions to the repository owner. Run the commands from the repository
root in PowerShell.

The local `main` history was rewritten before v0.2.0 to replace a private
commit email with `physarief78@users.noreply.github.com` and remove a historical
host-specific output path. The guarded push in section 4 is therefore
intentionally different from an ordinary release push. Never publish the
private pre-redaction backup or copy its `.git` directory into a release
artifact.

## 0. Session setup

Set these once per shell; every later block refers to them. `$paper` is wherever
the campaign writes its HDF5 outputs — it is passed to the run through
`PAPER_DATA_DIR`, so it does not have to sit beside the repository.

```powershell
$repo  = $PWD                                   # run from the repository root
$julia = (Get-Command julia).Source             # or an explicit path to julia.exe
$paper = Join-Path (Split-Path $repo -Parent) 'PaperData'
```

## 1. Review and test the final tree

```powershell
git status --short
git diff --check
& $julia --project=. -e "using Pkg; Pkg.test()"
```

Run both working-tree and full-history secret scans with Gitleaks v8.29.1, the
version verified during this release preparation:

```powershell
gitleaks dir --redact --no-banner $repo
gitleaks git --redact --no-banner --log-opts='--all' $repo
```

Review the commit identities without printing commit messages or patches:

```powershell
git log --all --format='%ae%n%ce' | Sort-Object -Unique
git config --local --get user.email
```

Both commands must show only the intended public/noreply identity. If a private
address or a Gitleaks finding appears, stop before staging.

Confirm before staging:

- `Project.toml` reports `version = "0.2.0"`.
- `CHANGELOG.md` covers reflected Kerr subtraction and MO decomposition.
- `CITATION.cff` still has a commented DOI placeholder.
- `examples/replicate_validation.jl` is the exact tree that will produce P5.
- No generated HDF5, figure, log, or GPU-output files appear in `git status`.
- Pull-request CI and documentation jobs have read-only permissions and persist no
  checkout credential; documentation receives no deployment secret, and only
  trusted push jobs set `DOCS_DEPLOY=true`.
- HDF5 provenance and example logs contain basenames rather than host-specific
  absolute paths.
- `load_state` is documented for trusted serialized files only.

The long P5 campaign is intentionally not part of `Pkg.test()`. Once the final
tree is frozen (before or after tagging), run it separately and validate the
result:

Before launching, clear any stale probe overrides from the shell (P5 honours
them silently if set) and make sure no partial output from a crashed earlier
attempt is present — the frame streamer cannot append to an existing file:

```powershell
Remove-Item Env:MAG_SOURCE_H5, Env:GOLDSTD_OUT_H5 -ErrorAction SilentlyContinue
$stale = Join-Path $paper 'M0_GOLDSTD_TRA_seed1001_package.h5'
if (Test-Path $stale) { Rename-Item $stale ($stale + '.previous') }
```

```powershell
$env:PAPER_DATA_DIR = $paper
& $julia --project=. examples/replicate_validation.jl P5
& $julia --project=. examples/verify_p5_output.jl
```

For a detached background run that survives closing the launching PowerShell
window, use the following instead of the foreground P5 command:

```powershell
$env:PAPER_DATA_DIR = $paper
$logDir = Join-Path $env:PAPER_DATA_DIR 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$stdout = Join-Path $logDir "P5-$stamp.stdout.log"
$stderr = Join-Path $logDir "P5-$stamp.stderr.log"
$process = Start-Process -FilePath $julia `
    -ArgumentList @('--project=.', 'examples/replicate_validation.jl', 'P5') `
    -WorkingDirectory $repo -WindowStyle Hidden `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
$process | Select-Object Id, StartTime
Get-Content -LiteralPath $stderr -Wait
```

After the process exits, return to the repository root and run
`examples/verify_p5_output.jl` as shown above. Preserve both log files with the
campaign provenance.

Do not interrupt P5 or run another GPU job concurrently. The verifier must
report finite reflected Kerr for the initial and switched shots and the
contrast (the bare reference shot has no reference-subtracted Kerr by
construction); 903 frames with skip 59; a 459 fs frame 691; schema
compatibility; and a field-map comparison below its hard guard.

## 2. Stage and inspect

```powershell
git add -A
git diff --cached --check
git diff --cached --stat
git status --short
```

Review the complete staged patch before committing:

```powershell
git diff --cached
```

## 3. Commit and tag

```powershell
git commit -m "Release MagnetoPhotonic.jl v0.2.0"
git tag -a v0.2.0 -m "MagnetoPhotonic.jl v0.2.0"
git show --stat --oneline HEAD
git show --no-patch --decorate v0.2.0
```

Do not move or recreate the annotated tag after it has been published.

Build any uploadable source archive from the reviewed tag, never by zipping the
working directory (which could include `.git`, ignored outputs, or private
backups):

```powershell
$artifactDir = Join-Path (Split-Path $repo -Parent) 'ReleaseArtifacts'
New-Item -ItemType Directory -Force -Path $artifactDir | Out-Null
$archive = Join-Path $artifactDir 'MagnetoPhotonic.jl-v0.2.0.zip'
git archive --format=zip --output=$archive v0.2.0
Get-FileHash -Algorithm SHA256 $archive
```

## 4. Push

The public remote currently points to the pre-redaction history. Verify its
expected tip and use an exact `--force-with-lease`; this refuses to overwrite a
remote change made after the rewrite was prepared.

```powershell
$expectedRemoteMain = '3cae4bb3ffeeb209fe4471239822933b3aefb3de'
$remoteLine = git ls-remote --refs origin refs/heads/main
if (-not $remoteLine) { throw 'origin/main was not found' }
$actualRemoteMain = ($remoteLine -split '\s+')[0]
if ($actualRemoteMain -ne $expectedRemoteMain) {
    throw "origin/main changed; review it before any history-rewriting push"
}

git push --force-with-lease="refs/heads/main:$expectedRemoteMain" origin main
git push origin v0.2.0
```

Verify that both `main` and `v0.2.0` are visible on GitHub before creating the
release. Ask collaborators with an existing clone to re-clone or explicitly
reset to the rewritten branch; an ordinary pull will not reconcile the replaced
commit IDs. Do not push `--all`, backup refs, or the private backup directory.

## 5. GitHub Release

Create a release from tag `v0.2.0`, title it `MagnetoPhotonic.jl v0.2.0`, and
use the following draft notes.

```markdown
## MagnetoPhotonic.jl v0.2.0

This release adds the validated stochastic all-optical-switching and
magneto-optical readout features used by the associated manuscript.

### Highlights

- Runtime-selectable `:forced`, `:physical`, and `:physical_calibrated` AOS
  switching models.
- Langevin thermal fields with FDT scaling and reproducible CPU/CUDA RNG hooks.
- `:zero`, `:up`, and `:down` initial magnetization modes plus state-relative
  switching diagnostics.
- True reference-subtracted reflected Kerr readout and geometric/MO
  decomposition metrics.
- Production validation phases P1-P6 in
  `examples/replicate_validation.jl`.
- Expanded CPU regression tests and paper-reproduction documentation.

Defaults remain backward compatible with v0.1.0: forced switching, stochastic
noise disabled, and equilibrium initial magnetization.

See `CHANGELOG.md` and `README.md` for details.
```

## 6. Zenodo archival DOI

1. Sign in to Zenodo using GitHub.
2. Open the Zenodo GitHub integration and enable
   `physarief78/MagnetoPhotonic.jl` before publishing the GitHub Release.
3. Publish the GitHub Release for `v0.2.0`.
4. Wait for Zenodo to archive the release, then review the generated record's
   title, author, license, keywords, description, and related identifiers.
5. Record both the version DOI and the concept DOI. Use the version DOI when
   citing v0.2.0 and the concept DOI for a version-independent project link.
6. Add the version DOI to the manuscript and the Zenodo data deposit metadata.

## 7. Post-DOI metadata backfill

After Zenodo mints the DOI, update `CITATION.cff` on `main` by uncommenting and
replacing the placeholder:

```yaml
doi: "10.5281/zenodo.REPLACE_ME"
```

Then commit and push the metadata update without moving the published v0.2.0
tag:

```powershell
git add CITATION.cff README.md
git commit -m "Backfill Zenodo DOI metadata"
git push origin main
```

If the README is given a DOI badge or DOI citation, update it in the same
post-release commit.
