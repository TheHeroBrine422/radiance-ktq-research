#!/bin/bash
# w296 pull.sh TAG -- (VM) copy box2 $W/bench/TAG-* into data/bench/
H=${H:-box2}; . "$(dirname "$0")/hosts.sh"
cd "$(dirname "$0")"; mkdir -p data/bench; $S "cd $W/bench && tar c $1-*.txt" | tar x -C data/bench
