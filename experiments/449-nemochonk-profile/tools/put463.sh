#!/bin/bash
# push the w463 tools to box2
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/card_session_ed25519 -p 2241"
rsync -a -e "$S" /workspace/radiance-ktq-research/experiments/449-nemochonk-profile/tools/ root@127.0.0.1:/hero/q27/w463/tools/
