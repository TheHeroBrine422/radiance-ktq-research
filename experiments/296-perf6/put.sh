#!/bin/bash
# w296 put.sh FILE... -- (VM) copy this folder's scripts to $H's work dir (H=box2 default | dad1), via a temp dir + mv (a running bash script
# keeps its inode). w293's put.sh with w291's hosts.sh.
cd "$(dirname "$0")"; H=${H:-box2}; . ./hosts.sh
tar c "$@" | $S "mkdir -p $W/logs $W/.put && tar x -C $W/.put && cd $W/.put && for f in \$(find . -type f); do mkdir -p ../\$(dirname \$f); mv -f \$f ../\$f; done"
