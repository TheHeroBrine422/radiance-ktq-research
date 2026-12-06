#!/bin/bash
# w296 sync.sh NAME [REV|WT] -- (VM) the radiance-exl3-oot tree at REV (default HEAD; WT = HEAD + the working tree's edits) -> $H's
# $W/src-NAME as a git clone of a bundle (REV + the release tags: keptn's tools test runs `git log <tag>..HEAD`). w286's sync.sh.
set -eu
cd "$(dirname "$0")"; . ./hosts.sh
N=$1; REV=${2:-HEAD}; R=${OOT:-/workspace/forks/radiance-exl3-oot-3}
cd $R
C=$REV; [ "$REV" = WT ] && C=HEAD
H2=$(git rev-parse --short $C); T=$(mktemp -d)
git branch -f w296-sync $C >/dev/null
git bundle create -q $T/src.bundle refs/heads/w296-sync $(git tag -l 'exl3-*' | sed 's|^|refs/tags/|')
git branch -D w296-sync >/dev/null
D=$W/src-$N
$S "mkdir -p $W/bundles && cat > $W/bundles/$N.bundle" < $T/src.bundle
$S "rm -rf $D && git clone -q -b w296-sync $W/bundles/$N.bundle $D && echo $H2 > $D/REV"
if [ "$REV" = WT ]; then
  git ls-files -z --cached --others --exclude-standard | xargs -0 tar c --ignore-failed-read 2>/dev/null | $S "tar x -C $D && echo $H2+wt > $D/REV"
  H2=$H2+wt
fi
rm -r $T; echo synced $H $N $H2
