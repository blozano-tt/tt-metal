// SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>

#include "dataflow_api.h"
#include "hostdevcommon/common_values.hpp"
#include "debug/dprint.h"

void kernel_main() {
    // Runtime args
    uint32_t rt_args_idx = 0;
    uint32_t noc = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t master_reducer = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t reducer_idx = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t master_reducer_core_noc_x = get_arg_val<uint32_t>(rt_args_idx++);
    uint32_t master_reducer_core_noc_y = get_arg_val<uint32_t>(rt_args_idx++);

    // Compile time args
    constexpr uint32_t shard_width_in_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t shard_height_in_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);

    constexpr uint32_t num_reducer_partials = get_compile_time_arg_val(3);
    constexpr uint32_t out_block_num_tiles = get_compile_time_arg_val(4);
    uint32_t reducer_semaphore_addr = get_semaphore(get_compile_time_arg_val(5));


    constexpr uint32_t cb_id_in1 = 1;
    constexpr uint32_t reducer_cb_id = tt::CB::c_intermed1;

    constexpr uint32_t shard_size_in_tiles = shard_width_in_tiles * shard_height_in_tiles;
    constexpr uint32_t out_block_size_in_bytes = out_block_num_tiles * get_tile_size(reducer_cb_id);

    for (uint32_t b = 0; b < batch; ++b) {
        cb_reserve_back(cb_id_in1, shard_size_in_tiles);
        cb_push_back(cb_id_in1, shard_size_in_tiles);
    }

    // DPRINT some info
    DPRINT << "[reader]: master_reducer: " << master_reducer << ENDL();
    DPRINT << "[reader]: reducer_idx: " << reducer_idx << ENDL();
    DPRINT << "[reader]: master_reducer_core_noc_x: " << master_reducer_core_noc_x << ENDL();
    DPRINT << "[reader]: master_reducer_core_noc_y: " << master_reducer_core_noc_y << ENDL();
    DPRINT << "[reader]: num_reducer_partials: " << num_reducer_partials << ENDL();
    DPRINT << "[reader]: out_block_num_tiles: " << out_block_num_tiles << ENDL();
    DPRINT << "[reader]: reducer_semaphore_addr: " << reducer_semaphore_addr << ENDL();
    DPRINT << "[reader]: out_block_size_in_bytes: " << out_block_size_in_bytes << ENDL();

    if (master_reducer == 0) {
        DPRINT << "[reader]: Waiting for data from the compute kernel" << ENDL();
        /*
        1. Wait front on the tiles in the output buffer.
            Here, the wait front must be at the same granularity as the out_block_num_tiles (for now)
        2. noc_async_write the tiles to the reducer core
        3. noc_semaphore_inc the semaphore on the reducer core
        */

        uint64_t remote_reducer_semaphore_addr = get_noc_addr(master_reducer_core_noc_x, master_reducer_core_noc_y, reducer_semaphore_addr, noc);
        // NOTE: Using read ptr as address to the start of the buffer is needed
        uint32_t local_l1_write_addr = get_read_ptr(reducer_cb_id) + out_block_size_in_bytes * reducer_idx;
        uint64_t remote_l1_write_addr = get_noc_addr(master_reducer_core_noc_x, master_reducer_core_noc_y, local_l1_write_addr, noc);

        DPRINT << "[reader]: cb_wait_front on " << reducer_cb_id << ENDL();
        cb_wait_front(reducer_cb_id, out_block_num_tiles);
        DPRINT << "[reader]: cb_wait_front done" << ENDL();
        noc_async_write(get_read_ptr(reducer_cb_id), remote_l1_write_addr, out_block_size_in_bytes, noc);
        DPRINT << "[reader]: noc_async_write done" << ENDL();
        noc_semaphore_inc(remote_reducer_semaphore_addr, 1, noc);
        DPRINT << "[reader]: noc_semaphore_inc done" << ENDL();
    } else {
        /*
        1. noc_semaphore wait on the semaphore to wait for all incoming data to reduce
        2. push_back on the correct amount of data in the reducer_cb,
            so that the compute kernel can start the reduction process
        */

        volatile tt_l1_ptr uint32_t* l1_reducer_sem_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reducer_semaphore_addr);

        noc_semaphore_wait_min(l1_reducer_sem_addr, num_reducer_partials - 1);
        cb_push_back(reducer_cb_id, out_block_num_tiles * (num_reducer_partials - 1));

        // NOTE: Future optimization: change the granularity for the the wait and push
    }
}
