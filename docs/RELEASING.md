# Releasing

Nothing in this repository publishes by itself. The owner does it with these steps.

1. **Version.** Change it in `sdk/python/vein/__init__.py`, `sdk/cli/main.blood`, `docs/manual/00-index.md` and `docs/llms.txt`. A test compares them.
2. **Check.** Keep a file with words that must never appear outside the repository, one regular expression on each line.

   ```sh
   VEIN_PRIVATE_WORDS=~/private-words.txt scripts/verify_release.sh
   ```

3. **Build.** Start the `release` workflow by hand, or push a tag such as `v0.1.0`. It checks again, builds on Linux x86-64, Linux arm64 and macOS arm64, and keeps the files with the run for 14 days under `vein-release`, with their SHA-256 sums. On a public repository anyone signed in to GitHub can download them.
4. **Look at the files.** Install the wheel on a clean machine and follow the [quick start](manual/02-quickstart.md).
5. **Publish**, if and where you want: attach the files to a GitHub release, or upload the wheels to an index.

## The name on PyPI

The Python package is `vein-cv`; the import is `vein`. `vein` on PyPI is another project. `vein-cv` was free on 1 January 2027, but only an upload reserves a name, so check again before you publish. Once the package is there, change the installation steps in the README, `docs/manual/01-installation.md`, `docs/llms.txt` and `docs/SKILL.md` to `pip install vein-cv`.
