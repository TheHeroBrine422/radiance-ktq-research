# sourced by the labq steps (the card is labq's: never set ROCR_ / HIP_VISIBLE_DEVICES here)
cd /hero/q27/w481; export PYTHONPATH=/data/w395/pylib:/data/w400/repo:$PWD/code KTQAR_VJP=/data/w400/vjp LD_LIBRARY_PATH=/opt/rocm/lib PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True; ulimit -Sn 65536
