#!/bin/bash
# bput.sh LOCAL REMOTE : copy a file to box2 (the container's ssh, stdin)
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1 "cat > '$2'" < "$1"
