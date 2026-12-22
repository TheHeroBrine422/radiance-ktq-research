#!/bin/bash
# build.sh: on box2, in a directory holding api.h, the .cpp / .hip files here and w490's core.h, ops.h, trellis355.h
set -e; export PATH=/opt/rocm/bin:$PATH
g++ -O3 -march=native -ffast-math -fno-finite-math-only -std=c++20 -c cpu_score.cpp; g++ -O3 -march=native -std=c++20 -c cpu_exact.cpp
hipcc -O3 -std=c++20 --offload-arch=gfx1201 -Wno-unused-result -c gpu.hip -o gpu.o; hipcc --offload-arch=gfx1201 gpu.o cpu_score.o cpu_exact.o -o gpubench; echo BUILT
