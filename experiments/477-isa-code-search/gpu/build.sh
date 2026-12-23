#!/bin/bash
# build.sh: on box2 in /data/w490/gx with the files of gpu/ and search/{core.h,ops.h,trellis355.h,...,lab484.cpp}
cd /data/w490/gx; export PATH=/opt/rocm/bin:$PATH; set -e; g++ -O3 -march=native -ffast-math -fno-finite-math-only -std=c++20 -c gx_host.cpp; hipcc -O3 -std=c++20 --offload-arch=gfx1201 -Wno-unused-result -c gx.hip -o gx.o; hipcc --offload-arch=gfx1201 gx.o gx_host.o -o gx; hipcc -O3 -std=c++20 --offload-arch=gfx1201 -Wno-unused-result -c gs.hip -o gs.o; hipcc --offload-arch=gfx1201 gs.o gx_host.o -o gs; echo BUILT
