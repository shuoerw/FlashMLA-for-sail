/******************************************************************************
 * Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/
#pragma once

#include "common.h"

at::Tensor sparse_indices_to_physical(
    const at::Tensor &indices, const at::Tensor &lengths,
    const at::Tensor &block_table, int64_t page_size);
