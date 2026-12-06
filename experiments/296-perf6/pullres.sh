#!/bin/bash
# w296 pullres.sh [GLOB] -- (VM) copy box2 $W/res/GLOB.{jsonl,bench.log,yaml,prof.json} (default b-*) into data/res/
H=${H:-box2}; . "$(dirname "$0")/hosts.sh"
G=${1:-w-*}
cd "$(dirname "$0")"; mkdir -p data/res
$S "cd $W/res && ls $G.jsonl $G.bench.log $G.yaml $G.prof.json $G.greedy.json 2>/dev/null | tar c -T -" | tar x -C data/res
