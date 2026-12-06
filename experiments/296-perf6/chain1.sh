#!/bin/bash
# w296 chain1.sh -- box2, restartable: the rebased branch (h6 = 423e238) and its base (b6 = afe284d, PR #150) on stock radiance 2.6.0:
# bench builds, full installs, verify.sh h6 (card 3), digests b6 vs h6 (card 3).
cd /data/q27/w296; export J=${J:-16}
for n in b6 h6; do grep -q BK_RC=0 logs/bk-$n.log 2>/dev/null || TARGETS="test_aq test_rerank test_moe" bash bk.sh $n; done
for n in b6 h6; do grep -q INSTALL_SH_RC=0 logs/inst-$n.log 2>/dev/null || bash inst.sh $n; done
grep -q VERIFY_DONE logs/verify-h6.sum 2>/dev/null || CARD=3 bash verify.sh h6
echo CHAIN1 DONE
