#!/usr/bin/env python3
"""w296 pmcsum.py PATTERN... -- per rocprofv3 --pmc dir (run_results.db): the median per dispatch of each counter, by kernel (prefix match
'gemm_nt' etc. on the symbol); prints one line per dir and kernel."""
import glob, re, sqlite3, statistics, sys
for pat in sys.argv[1:]:
    for d in sorted(x for x in glob.glob(pat) if not x.endswith(".log")):
        c = sqlite3.connect(d + "/run_results.db")
        q = ("select s.kernel_name, k.id, e.pmc_id, e.value from rocpd_pmc_event e join rocpd_kernel_dispatch k on k.event_id = e.event_id "
             "join rocpd_info_kernel_symbol s on s.id = k.kernel_id join rocpd_info_pmc p on p.id = e.pmc_id")
        try:
            rows = list(c.execute(q))
        except Exception as ex:
            print(d, "ERR", ex); continue
        names = {r[0]: r[1] for r in c.execute("select id, name from rocpd_info_pmc")}
        agg = {}
        for kn, kid, cid, v in rows:
            agg.setdefault(kn, {}).setdefault(cid, {}).setdefault(kid, 0.0)
            agg[kn][cid][kid] += v
        for kn, cs in agg.items():
            if "gemm_nt_kernel" not in kn and "gemv" not in kn and "gemmd" not in kn and "moe" not in kn: continue
            s = re.sub(r"^_Z\d+", "", kn)[:60]
            print(d.split("/")[-1], s, " ".join(f"{names.get(cid, cid)}={statistics.median(v.values()):.4g}" for cid, v in sorted(cs.items(), key=lambda x: str(names.get(x[0])))))
