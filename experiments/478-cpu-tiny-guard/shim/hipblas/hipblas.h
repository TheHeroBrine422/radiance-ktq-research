// SPDX-License-Identifier: GPL-3.0-or-later
// host stand-in: the one BLAS call the quantiser makes (column-major SGEMM), engine.cpp.
#pragma once
#include <cstdio>
#include <cstdlib>
typedef void* hipblasHandle_t;
enum hipblasStatus_t { HIPBLAS_STATUS_SUCCESS = 0 };
enum hipblasOperation_t { HIPBLAS_OP_N, HIPBLAS_OP_T };
inline hipblasStatus_t hipblasCreate(hipblasHandle_t*) { return HIPBLAS_STATUS_SUCCESS; }
inline hipblasStatus_t hipblasDestroy(hipblasHandle_t) { return HIPBLAS_STATUS_SUCCESS; }
hipblasStatus_t hipblasSgemm(hipblasHandle_t, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k, const float* alpha,
                             const float* a, int lda, const float* b, int ldb, const float* beta, float* c, int ldc);
/* C9's double-precision product: not used by the recipe tested here. */
inline hipblasStatus_t hipblasDgemm(hipblasHandle_t, hipblasOperation_t, hipblasOperation_t, int, int, int, const double*, const double*, int,
                                    const double*, int, const double*, double*, int) { std::fprintf(stderr, "hostcpu: DGEMM (C9) is not built\n"); std::abort(); }
