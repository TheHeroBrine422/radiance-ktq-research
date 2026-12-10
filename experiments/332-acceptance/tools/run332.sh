#!/bin/bash
# run332.sh FILE.rad TAG [PROFILE=greedy] [extra run332.py args...] -- THE one command for a new container (dad1: card 0 behind its lock; box2: CARD=n LOCK=/data/q27/locks/cardN.lock)
# prerequisites (dad1, built once, see README): $SDK = stock radiance 2.7.0 (gfx1201), $HOME_DIR = keptn ktq-2.7.0-r0.6.3 oot home with the stock plugins linked in.
F=$1 T=$2 P=${3:-greedy}; shift 3 2>/dev/null || shift $#
W=${W:-/data/w332}; LOCK=${LOCK:-/root/card0.lock}; CARD=${CARD:-0}
H=$(dirname "$(readlink -f "$0")")
exec flock "$LOCK" python3 -I "$H/run332.py" --file "$F" --tag "$T" --profile "$P" --card "$CARD" --res "${RES:-$W/res}" --sdk "${SDK:-$W/sdk270}" --home "${HOME_DIR:-$W/home-r063}" \
  --prompts "$H/../data/prompts332.jsonl" "$@"
