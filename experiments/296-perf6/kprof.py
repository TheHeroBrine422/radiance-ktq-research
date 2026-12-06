#!/usr/bin/env python3
"""w296 kprof.py DIR... -- per rocprofv3 --kernel-trace output dir (run_results.db): median / count of each kernel's dispatch duration (us),
grouped by (kernel symbol, grid)."""
import sqlite3, statistics, sys, re
for d in sys.argv[1:]:
    c = sqlite3.connect(d + "/run_results.db")
    q = ("select s.kernel_name, k.grid_size_x, k.grid_size_y, k.grid_size_z, k.end - k.start from rocpd_kernel_dispatch k "
         "join rocpd_info_kernel_symbol s on s.id = k.kernel_id")
    g = {}
    for name, gx, gy, gz, dt in c.execute(q):
        g.setdefault((name, gx, gy, gz), []).append(dt / 1000)
    print(d)
    for (name, gx, gy, gz), v in sorted(g.items(), key=lambda x: -sum(x[1])):
        if len(v) < 5: continue
        n = re.sub(r"^_Z\d+", "", name)[:110]
        print(f"  {statistics.median(v):9.2f} us x{len(v):4d} grid {gx}x{gy}x{gz}  {n}")
