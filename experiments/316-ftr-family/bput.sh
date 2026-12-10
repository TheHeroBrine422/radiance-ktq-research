#!/bin/bash
# bput.sh DEST < file -- write stdin to DEST on box2 (plain ssh: ssh-box2.sh eats stdin)
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 "cat > $1"
