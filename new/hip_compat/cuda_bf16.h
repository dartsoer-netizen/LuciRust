#pragma once

#include <hip/hip_bf16.h>

// The CUDA name of the type, which one kernel file spells out.
using __nv_bfloat16 = __hip_bfloat16;
