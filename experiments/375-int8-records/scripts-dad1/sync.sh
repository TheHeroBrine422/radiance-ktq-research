#!/bin/bash
# sync the w375 worktree to dad1 /data/w375/src (tracked + modified files)
cd /workspace/forks/radiance-ktq-w375 && { git ls-files -z; git ls-files -z --others --exclude-standard; } | tar --null -T - -czf /tmp/w375src.tgz && cat /tmp/w375src.tgz | /workspace/rad-local/bin/ssh-dad1.sh 'cd /data/w375/src && tar xzf - && echo synced'
