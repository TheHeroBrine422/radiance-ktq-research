"""pw.py NAME..: vector instructions a weight in the hot block of the real kernels (compile only): GEMV 1 / 8 rows, fp16 and int8 prefill GEMM"""
import subprocess,re,sys
S=(("c1",r"gemv_kernel<R, 2, 1, true, r4dchain>",128),("c8",r"gemv_kernel<R, 2, 8, true, r4dchain>",128),("fp16",r"gemm_nt_kernel<R, 2, 4, true, 1, true, false, r4dchain, false>",64),("int8",r"gemm_nt_i8_kernel<R, 2, 2, true, true, r4dchain>",8))
for v in sys.argv[1:]:
    for t,rs in (("int",("RateInt<2, 0>","RateInt<3, 0>","RateInt<4, 0>")),("frac",("RateFrac<0, 0, true>","RateFrac<0, 0, false>"))):
        try: o=subprocess.run(["python3","asmstat.py",f"asm/{v}_{t}.s","gemv|gemm"],capture_output=True,text=True).stdout.split("\n")
        except Exception: continue
        for r in rs:
            q=[]
            for n,p,w in S:
                m=[l for l in o if p.replace("R",r,1) in l]; q.append(f"{n} {int(re.search(r'VALU (\d+)',m[0]).group(1))/w:.2f}" if m else n+" -")
            print(f"{v:8s} {r:22s}"," ".join(q))
