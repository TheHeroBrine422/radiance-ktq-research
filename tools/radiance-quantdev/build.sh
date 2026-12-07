#!/bin/bash
# Quant-dev build of radiance: stock radiance 2.6.0 + the manifest/ and kld/ patch series, built.
#
#   build.sh RADIANCE_CHECKOUT [BUILD_DIR]
#
# RADIANCE_CHECKOUT is a clean git checkout of upstream radiance at 9daa52a9 (the commit after the v2.6.0 tag:
# "docs: bring README, spec.md, and docs/ up to date with 2.6.0"). The series are applied with `git am` on a new
# branch `quantdev-2.6.0` (an already patched checkout, i.e. one at the expected tree, is built as it is), the
# resulting tree is checked against the one the series were exported from, then cmake + ninja build it.
# BUILD_DIR defaults to RADIANCE_CHECKOUT/build.
#
# Environment: CMAKE_ARGS (extra cmake arguments, e.g. "-DRAD_WITH_HIP=OFF"), JOBS (ninja -j, default nproc),
#              NO_BUILD=1 (apply and verify only), GIT_COMMITTER_NAME / GIT_COMMITTER_EMAIL (identity for `git am`;
#              default: the repo's configured one, else "quantdev").
set -euo pipefail

BASE=9daa52a91e309dd98982d2e9cb3209eae2bbc734
EXPECTED_TREE=cf154c1797e1560eeaac821622eb3386ac3ba72a      # tree of the checkout after manifest/ then kld/ (README: "Reproducing")
HERE=$(cd "$(dirname "$0")" && pwd)

src=${1:?usage: build.sh RADIANCE_CHECKOUT [BUILD_DIR]}
src=$(cd "$src" && pwd)
build=${2:-$src/build}
git -C "$src" rev-parse --git-dir >/dev/null 2>&1 || { echo "build.sh: $src is not a git checkout" >&2; exit 1; }

head=$(git -C "$src" rev-parse HEAD)
if [ "$(git -C "$src" rev-parse 'HEAD^{tree}')" = "$EXPECTED_TREE" ]; then
    echo "build.sh: $src already is the quant-dev tree"
else
    [ "$head" = "$BASE" ] || { echo "build.sh: HEAD is $head, expected radiance 2.6.0 ($BASE)" >&2; exit 1; }
    [ -z "$(git -C "$src" status --porcelain --untracked-files=no)" ] || { echo "build.sh: $src has local changes" >&2; exit 1; }
    git -C "$src" checkout -q -b quantdev-2.6.0
    ident=()
    git -C "$src" config user.name  >/dev/null || ident+=(-c user.name="${GIT_COMMITTER_NAME:-quantdev}")
    git -C "$src" config user.email >/dev/null || ident+=(-c user.email="${GIT_COMMITTER_EMAIL:-quantdev@localhost}")
    git -C "$src" "${ident[@]}" am --3way --quiet "$HERE"/manifest/0*.patch "$HERE"/kld/0*.patch
    [ "$(git -C "$src" rev-parse 'HEAD^{tree}')" = "$EXPECTED_TREE" ] || {
        echo "build.sh: the patched tree differs from the one the series were exported from" >&2; exit 1; }
fi
[ -z "${NO_BUILD:-}" ] || exit 0

# shellcheck disable=SC2086
cmake -S "$src" -B "$build" -G Ninja ${CMAKE_ARGS:-}
ninja -C "$build" -j "${JOBS:-$(nproc)}"
echo "build.sh: built in $build; tests: ctest --test-dir $build -R 'kld|format|config' (README)"
