#!/bin/bash
# colo enc-gptq -> box2 /hero/q27/w375/enc-gptq (via the VM), then a .done marker
B2="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/creds/card_session_ed25519 -p 2241 root@127.0.0.1"
$B2 'rm -rf /hero/q27/w375/enc-gptq' </dev/null
/workspace/rad-local/bin/ssh-r640.sh 'cd /data/work/w375 && tar -cf - enc-gptq' </dev/null | $B2 'cd /hero/q27/w375 && tar xf - && [ $(ls enc-gptq | wc -l) = 30 ] && touch enc-gptq/.done && du -sh enc-gptq'
echo XFER rc $?
