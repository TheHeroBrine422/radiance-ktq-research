# 478 CPU tiny-model KL guard (w491)
Report: `REPORT.md` (final: crash test only). Rules: `PREREG.md`. Raw results and tables: `data/cpu-tiny-guard-478/`.
- `build.sh KTQ_SRC OUT`: ktquant's `exl3v3_tool` and `tinytool` for CPU (`shim/`, `engine.cpp`; `HOSTCPU_HALF=1` = the card's fp16 arithmetic). `cmprec.py`, `synth.py`: record check, benchmark input.
- `prep.py MODEL TEXT.parquet PACK`; `mkqueue.py > queue.txt`; `runq.py ROOT queue.txt N` (restartable; `ROOT/NW`, `ROOT/STOP`); `guard.py` = one job; `badperm.patch` builds `ROOT/build-badperm`.
- `analyze.py ROOT/res` (tables), `readout.py RESULTS.jsonl.gz` (seed-paired read-out, reject rule).
