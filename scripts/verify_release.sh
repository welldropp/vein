#!/usr/bin/env bash
# Checks that this commit could be released: licences, version, README, the size of vein.wasm, a
# clean installation of the wheel, and the whole history of git. Prints a line for each check and
# stops with status 1 if one failed. It uploads nothing.
#
#   scripts/verify_release.sh
#
# VEIN_PRIVATE_WORDS names a file, kept outside the repository, with one regular expression on each
# line. None of them may occur anywhere in the history.
set -uo pipefail
cd "$(dirname "$0")/.."
failed=0
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

check() { # NAME COMMAND...
    if "${@:2}" >"$work/said" 2>&1; then
        echo "ok      $1"
    else
        echo "FAILED  $1"
        tail -20 "$work/said" | cut -c1-200 | sed 's/^/        /'
        failed=1
    fi
}

mit() { grep -q "MIT License" "$1" && grep -q "Permission is hereby granted" "$1"; }

readme() {
    local banner
    banner=$(sed -n 's/.*<img src="\([^"]*banner[^"]*\)".*/\1/p' README.md | head -1)
    [ -s "$banner" ] && grep -q "^## Quick start" README.md && grep -q "^## Licence" README.md
}

versions() {
    local v
    v=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' sdk/python/vein/__init__.py)
    [ -n "$v" ] || return 1
    grep -q "name: \"vein\", version: \"$v\"" sdk/cli/main.blood || { echo "sdk/cli/main.blood has another version"; return 1; }
    grep -q "^Vein $v " docs/manual/00-index.md || { echo "the manual has another version"; return 1; }
    grep -q "Version $v," docs/llms.txt || { echo "docs/llms.txt has another version"; return 1; }
    [ "$v" = "0.0.1" ] || return 1
    grep -Fq "#define VEIN_VERSION \"$v\"" sdk/include/vein.h || return 1
    grep -Fq 'name = "vein-cv"' sdk/python/pyproject.toml || return 1
    local manifest
    while IFS= read -r manifest; do
        grep -Fq "version: \"$v\"" "$manifest" || { echo "$manifest has another version"; return 1; }
    done < <(git ls-files '*package.blood' | grep -v '^third_party/')
    # On a tag, the tag must say the same.
    if [ "${GITHUB_REF_TYPE:-}" = tag ] && [ "$GITHUB_REF_NAME" != "v$v" ]; then echo "tag $GITHUB_REF_NAME, version $v"; return 1; fi
}

wasm() {
    blood build vein.wasm --target wasm32-unknown-unknown --emit cdylib -o "$work/vein.wasm" || return 1
    local n
    n=$(wc -c <"$work/vein.wasm")
    echo "$n bytes"
    [ "$n" -lt 500000 ]
}

wheel() {
    local name=libvein.so home=$work/env
    [ "$(uname -s)" = Darwin ] && name=libvein.dylib
    [ -f "$work/$name" ] || blood build vein.native --emit cdylib -o "$work/$name" || return 1
    VEIN_LIB=$work/$name python3 -m pip wheel -q --no-deps --no-build-isolation -w "$work/wheel" sdk/python || return 1
    python3 -m venv --system-site-packages "$home" || return 1
    env -u PYTHONPATH "$home/bin/python" -m pip install -q --force-reinstall --no-deps --no-index "$work/wheel"/vein_cv-*.whl || return 1
    (cd "$work" && env -u VEIN_LIB -u PYTHONPATH "$home/bin/python" -c "
import sys, numpy as np, vein
assert vein.__file__.startswith(sys.prefix), vein.__file__
with vein.load(vein.reference('mobilenet_v3_small', 4, (64, 64))) as net:
    assert net.run(np.zeros((1, 64, 64, 3), np.float32)).shape == (1, 4)")
}

whole_history() { [ "$(git rev-parse --is-shallow-repository)" = false ]; }

# Every line that was ever added, in any commit on any branch.
git log --all -p --no-color --format='%n%B' >"$work/history" 2>/dev/null

nowhere() { ! grep -anE -m 5 "$@" "$work/history"; }

secrets() {
    nowhere -e '-----BEGIN [A-Z ]*PRIVATE KEY' -e '\bAKIA[0-9A-Z]{16}\b' -e '\bgh[pousr]_[A-Za-z0-9]{36}' -e '\bgithub_pat_[A-Za-z0-9_]{40}' \
        -e '\bxox[abprs]-[A-Za-z0-9-]{10}' -e '\bAIza[A-Za-z0-9_-]{35}' -e '\bhf_[A-Za-z0-9]{30}' -e '\bpypi-[A-Za-z0-9_-]{50}' -e '\bnpm_[A-Za-z0-9]{36}' \
        -e '\bsk-[A-Za-z0-9_-]{32}' -e 'eyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.'
}

# Both identities belong to the owner. Only the two historical web edits used
# GitHub as committer. Reject other authors, committers and credit trailers.
owner_records() {
    local sha author committer seen=0
    local local_id='Durgamani S <durgamani.d.e.c.e.50@gmail.com>'
    local app_id='Durgamani Sasikumar <213774615+tedo001@users.noreply.github.com>'
    while IFS=$'\t' read -r sha author committer; do
        seen=1
        if [[ "$author" == "$local_id" && "$committer" == "$local_id" ]]; then continue; fi
        if [[ "$author" == "$app_id" ]]; then
            if [[ "$committer" == "$app_id" ]]; then continue; fi
            if [[ "$committer" == 'GitHub <noreply@github.com>' ]]; then
                case "$sha" in
                    9ad25b384ef848912aa35b2ed2e6327ddbb706c0|6fe001db813cdd45d4561cad20dde351e0daf14c) continue ;;
                esac
            fi
        fi
        echo "Unexpected author or committer at $sha"
        return 1
    done
    [ "$seen" -eq 1 ]
}

one_author() {
    git log --all --format='%H%x09%an <%ae>%x09%cn <%ce>' | owner_records || return 1
    git log --all --format=%B >"$work/messages" || return 1
    if grep -iE '^[a-z-]+-by: ' "$work/messages"; then return 1; else [ "$?" -eq 1 ]; fi
}

no_local_files() {
    ! git log --all --format= --name-only | sort -u | grep -E '(^|/)(\.env|id_rsa|credentials)|\.(pem|key|p12|safetensors|onnx|gguf|pt|pth|ckpt|wasm|so|dylib|whl)$'
}

no_large_files() {
    local large
    large=$(git rev-list --all --objects | git cat-file --batch-check='%(objecttype) %(objectsize) %(rest)' | awk '$1 == "blob" && $2 > 2000000')
    echo "$large"
    [ -z "$large" ]
}

no_private_words() { [ -s "$VEIN_PRIVATE_WORDS" ] && nowhere -i -f "$VEIN_PRIVATE_WORDS"; }

check "LICENSE is the MIT licence" mit LICENSE
check "image/LICENSE is the MIT licence" mit image/LICENSE
check "every component and file has its licence recorded" python3 tools/check_licenses.py
check "README.md with its banner" readme
check "one version everywhere" versions
check "vein.wasm is below 500,000 bytes" wasm
check "the vein-cv wheel installs and runs" wheel
check "the history is complete here" whole_history
check "no secrets in the history" secrets
check "one author, and nobody else credited" one_author
check "no local, trained or built files in the history" no_local_files
check "no file over 2 MB in the history" no_large_files
if [ -n "${VEIN_PRIVATE_WORDS:-}" ]; then
    check "no private words in the history" no_private_words
else
    echo "left out: private words, because VEIN_PRIVATE_WORDS isn't set"
fi
git diff --quiet HEAD && [ -z "$(git status --porcelain)" ] || echo "note: there are changes that aren't committed; the history checks don't see them"

[ $failed = 0 ] && echo "ready" || echo "not ready"
exit $failed
