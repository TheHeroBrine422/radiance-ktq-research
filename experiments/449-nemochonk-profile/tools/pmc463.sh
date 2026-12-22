#!/bin/bash
# pmc463.sh -- L2-to-memory read counters per kernel (merged build). Counter collection serialises dispatches, so chaining is off (it hangs chained launches);
# use these runs for BYTES per kernel only, never for times. Caller holds the locks.
set -u
T=/hero/q27/w463/tools
export RADIANCE_AQL_CHAIN=0
C="GL2C_EA_RDREQ_32B_sum GL2C_EA_RDREQ_64B_sum GL2C_EA_RDREQ_128B_sum GL2C_EA_RDREQ_256B_sum"
rm -rf /hero/q27/w463/res/trace/pmc-*
timeout 900 $T/trace463.sh pmc-dec1-off merged off dec:1 $C
timeout 900 $T/trace463.sh pmc-dec8-on merged on dec:8 $C
timeout 900 $T/trace463.sh pmc-pf8k merged on pf:8192 $C
echo PMC_DONE
