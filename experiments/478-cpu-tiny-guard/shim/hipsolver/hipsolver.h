// SPDX-License-Identifier: GPL-3.0-or-later
// host stand-in: Cholesky (column-major upper = row-major lower) and its solve, engine.cpp.
#pragma once
typedef void* hipsolverHandle_t;
enum hipsolverStatus_t { HIPSOLVER_STATUS_SUCCESS = 0 };
enum hipsolverFillMode_t { HIPSOLVER_FILL_MODE_UPPER, HIPSOLVER_FILL_MODE_LOWER };
inline hipsolverStatus_t hipsolverCreate(hipsolverHandle_t*) { return HIPSOLVER_STATUS_SUCCESS; }
inline hipsolverStatus_t hipsolverDestroy(hipsolverHandle_t) { return HIPSOLVER_STATUS_SUCCESS; }
inline hipsolverStatus_t hipsolverSpotrf_bufferSize(hipsolverHandle_t, hipsolverFillMode_t, int, float*, int, int* l) { *l = 1; return HIPSOLVER_STATUS_SUCCESS; }
inline hipsolverStatus_t hipsolverSpotrs_bufferSize(hipsolverHandle_t, hipsolverFillMode_t, int, int, float*, int, float*, int, int* l) { *l = 1; return HIPSOLVER_STATUS_SUCCESS; }
hipsolverStatus_t hipsolverSpotrf(hipsolverHandle_t, hipsolverFillMode_t, int n, float* a, int lda, float* work, int lwork, int* info);
hipsolverStatus_t hipsolverSpotrs(hipsolverHandle_t, hipsolverFillMode_t, int n, int nrhs, float* a, int lda, float* b, int ldb, float* work, int lwork, int* info);
