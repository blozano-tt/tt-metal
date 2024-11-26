// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// NOTE: This should ideally be merged with `ccl_send_reader` when we are able to support compile time args
//       that don't require macros to function

#include "dataflow_api.h"
#include "impl/buffers/buffer_constants.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/shared_with_host/hetergeneous_data_structs.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/types/ccl_types.hpp"
#include "tt_metal/impl/buffers/buffer_constants.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/shared_with_host/sharded_tensor_addr_gen.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/uops/ccl_command_device.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/types/ccl_types_device.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/kernel_common/worker_edm_adapters.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/all_gather/device/kernels/dataflow/worker_ring_gather_utils.hpp"

#include "ttnn/cpp/ttnn/operations/ccl/common/kernels/command_processor.hpp"

#include "ttnn/cpp/ttnn/tensor/enum_types.hpp"
#include <cstdint>

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr TensorMemoryLayout in0_tensor_layout = static_cast<TensorMemoryLayout>(get_compile_time_arg_val(0));
constexpr BufferType in0_buffer_type = static_cast<BufferType>(get_compile_time_arg_val(1));
constexpr Layout in0_page_layout = static_cast<Layout>(get_compile_time_arg_val(2));
constexpr uint32_t in0_cb_id = get_compile_time_arg_val(3);
constexpr TensorMemoryLayout in1_tensor_layout = static_cast<TensorMemoryLayout>(get_compile_time_arg_val(4));
constexpr BufferType in1_buffer_type = static_cast<BufferType>(get_compile_time_arg_val(5));
constexpr Layout in1_page_layout = static_cast<Layout>(get_compile_time_arg_val(6));
constexpr uint32_t in1_cb_id = get_compile_time_arg_val(7);

struct sharded_addrgen_fields {
    bool is_sharded = false;
    uint32_t tensor_shard_grid_height = 0;
    uint32_t tensor_shard_grid_width = 0;
    uint32_t tensor_shard_grid_start_y_logical = 0;
    uint32_t tensor_shard_grid_start_x_logical = 0;
    uint32_t tensor_shard_pages_per_shard_y = 0;
    uint32_t tensor_shard_pages_per_shard_x = 0;
    bool tensor_shard_grid_transposed = 0;
};


#ifdef IN0_SHARDED_MEM_LAYOUT
constexpr sharded_addrgen_fields in0_sharded_addrgen_fields = {
    true,
    get_compile_time_arg_val(8),
    get_compile_time_arg_val(9),
    get_compile_time_arg_val(10),
    get_compile_time_arg_val(11),
    get_compile_time_arg_val(12),
    get_compile_time_arg_val(13),
    get_compile_time_arg_val(14) != 0
};
#else
constexpr sharded_addrgen_fields in0_sharded_addrgen_fields = {0, 0, 0, 0, 0, 0, 0, 0};
#endif

#if defined(IN1_SHARDED_MEM_LAYOUT)
#if defined(IN0_SHARDED_MEM_LAYOUT)
constexpr sharded_addrgen_fields in1_sharded_addrgen_fields = {
    true,
    get_compile_time_arg_val(15),
    get_compile_time_arg_val(16),
    get_compile_time_arg_val(17),
    get_compile_time_arg_val(18),
    get_compile_time_arg_val(19),
    get_compile_time_arg_val(20),
    get_compile_time_arg_val(21) != 0};
#else
// Then we are only consuming ct args for second operand and we resume from operation 8
constexpr sharded_addrgen_fields in1_sharded_addrgen_fields = {
    true,
    get_compile_time_arg_val(8),
    get_compile_time_arg_val(9),
    get_compile_time_arg_val(10),
    get_compile_time_arg_val(11),
    get_compile_time_arg_val(12),
    get_compile_time_arg_val(13),
    get_compile_time_arg_val(14) != 0};
#endif
#else
constexpr sharded_addrgen_fields in1_sharded_addrgen_fields = {0, 0, 0, 0, 0, 0, 0, 0};
#endif


template <tt::tt_metal::TensorMemoryLayout tensor_layout, tt::tt_metal::BufferType buffer_type, tt::tt_metal::Layout page_layout>
auto build_source_address_generator(std::size_t &arg_idx, address_t tensor_address, std::size_t page_size, sharded_addrgen_fields const& tensor_sharded_addrgen_fields, uint32_t cb_id_in) -> typename source_tensor_addrgen<tensor_layout, buffer_type, page_layout>::type {
    constexpr bool is_sharded = is_sharded_tensor_layout(tensor_layout);
    constexpr bool is_interleaved = tensor_layout == tt::tt_metal::TensorMemoryLayout::INTERLEAVED;
    constexpr bool is_tile_page_layout = page_layout == tt::tt_metal::Layout::TILE;
    constexpr bool is_row_major_layout = page_layout == tt::tt_metal::Layout::ROW_MAJOR;
    static_assert(is_sharded || is_interleaved, "Only sharded and interleaved tensor layouts are supported but the unified address generator. A tensor layout not matching TensorMemoryLayout::WIDTH_SHARDED, TensorMemoryLayout::HEIGHT_SHARDED, TensorMemoryLayout::BLOCK_SHARDED, or TensorMemoryLayout::INTERLEAVED was specified.");

    using addrgen_type = typename source_tensor_addrgen<tensor_layout, buffer_type, page_layout>::type;

    if constexpr (tensor_layout == tt::tt_metal::TensorMemoryLayout::INTERLEAVED) {
        if constexpr (is_row_major_layout) {
            return addrgen_type{
                .bank_base_address = tensor_address, .page_size = page_size};
        } else {
            return addrgen_type{
                .bank_base_address = tensor_address, .page_size = page_size, .data_format = get_dataformat(cb_id_in)};
        }
    } else if constexpr (
        tensor_layout == tt::tt_metal::TensorMemoryLayout::BLOCK_SHARDED ||
        tensor_layout == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED ||
        tensor_layout == tt::tt_metal::TensorMemoryLayout::WIDTH_SHARDED) {
        size_t input_shard_grid_nrows = get_arg_val<uint32_t>(arg_idx++);
        const auto * const input_shard_grid_row_map = reinterpret_cast<const uint32_t * const>(get_arg_addr(arg_idx));
        arg_idx += input_shard_grid_nrows;
        size_t input_shard_grid_ncols = get_arg_val<uint32_t>(arg_idx++);
        const auto * const input_shard_grid_col_map = reinterpret_cast<const uint32_t * const>(get_arg_addr(arg_idx));
        arg_idx += input_shard_grid_ncols;

        return tt::tt_metal::address_generators::build_sharded_addr_gen<tensor_layout>(
            tt::tt_metal::address_generators::HarvestedWormholeWorkerToNocLookup(
                input_shard_grid_nrows,
                input_shard_grid_row_map,
                input_shard_grid_ncols,
                input_shard_grid_col_map),
            typename tt::tt_metal::address_generators::DeviceShardSpecTypeGetter<tensor_layout>::type(
                tensor_sharded_addrgen_fields.tensor_shard_pages_per_shard_y,
                tensor_sharded_addrgen_fields.tensor_shard_pages_per_shard_x,
                tensor_sharded_addrgen_fields.tensor_shard_grid_height,
                tensor_sharded_addrgen_fields.tensor_shard_grid_width,
                tensor_sharded_addrgen_fields.tensor_shard_grid_start_y_logical,
                tensor_sharded_addrgen_fields.tensor_shard_grid_start_x_logical,
                tensor_sharded_addrgen_fields.tensor_shard_grid_transposed
            ),
            page_size,
            tensor_address
        );
    } else {
        ASSERT(false);
    }
}

struct wrapped_worker_slice_read_context {
    shape_t valid_worker_slice_shape;
    shape_t worker_start_offset_global;
    shape_t global_offset;
    uint32_t curr_tile_id;
};
using cmd_specific_context = std::variant<wrapped_worker_slice_read_context>;

template <typename Addrgen>
struct command_context final {
    command_context(
        ttnn::ccl::cmd::CclCommandTensor &command_tensor,
        Addrgen &addrgen,
        size_t num_commands,
        size_t start_arg_idx,
        size_t cb_id,
        size_t local_l1_scratch_buffer_address,
        size_t page_size,
        size_t packet_size_in_pages) :
        command_tensor(command_tensor),
        tensor_addrgen(addrgen),
        num_commands(num_commands),
        arg_idx(start_arg_idx),
        cb_id(cb_id),
        local_l1_scratch_buffer_address(local_l1_scratch_buffer_address),
        page_size(page_size),
        packet_size_in_pages(packet_size_in_pages) {}
    ttnn::ccl::cmd::CclCommandTensor command_tensor;
    ttnn::ccl::cmd::CclCommandHeader current_cmd_header;
    Addrgen tensor_addrgen;
    size_t command_idx = 0;
    size_t num_commands = 0;
    size_t arg_idx = 0;

    size_t cb_id = 0;
    size_t local_l1_scratch_buffer_address = 0;
    size_t page_size = 0;
    size_t packet_size_in_pages = 0;

    bool populated = false;
    cmd_specific_context cmd_specific_ctx;

    bool is_complete() const {
        return command_idx >= num_commands;
    }
    void complete_current_command() {
        command_idx++;
    }
    bool current_command_active() const {
        return populated;
    }

    void fetch_next_command() {
        populated = true;
        current_cmd_header = ttnn::ccl::cmd::update_command_tensor(arg_idx, command_tensor);
        switch (current_cmd_header.code) {
            case ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_EDM:
                cmd_specific_ctx = wrapped_worker_slice_read_context{
                    valid_worker_slice_shape;
    shape_t worker_start_offset_global;
    shape_t global_offset;
    uint32_t curr_tile_id
                };
                break;
            default:
                ASSERT(false);
        }
    }
};


template <typename Addrgen>
void try_advance_read_tensor_to_cb(command_context<Addrgen> &cmd_ctx) {
    if (!cb_pages_reservable_at_back(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages)) {
        return;
    }

    auto &cmd_specific_ctx = std::get<wrapped_worker_slice_read_context>(cmd_ctx.cmd_specific_ctx);

    cb_reserve_back(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages);

    uint32_t n_pages = std::min(cmd_ctx.packet_size_in_pages, cmd_ctx.command_tensor.worker_pages_per_slice - p);
    ASSERT(command_tensor.worker_start_offset_in_slice.w == 0);
    ASSERT(command_tensor.worker_start_offset_in_slice.z == 0);
    ASSERT(valid_worker_slice_shape.w == 1);
    ASSERT(valid_worker_slice_shape.z == 1);
    ASSERT(command_tensor.tensor_shape.w == 1);
    ASSERT(command_tensor.tensor_shape.z == 1);
    ASSERT(command_tensor.tensor_slice_shape.w == 1);
    ASSERT(command_tensor.tensor_slice_shape.z == 1);

    // DPRINT << "iter "<< p << " curr_tile_id: " << curr_tile_id << ENDL();

    read_wrapped_chunk_from_output_tensor_to_address(
        cmd_specific_ctx.cmd_curr_tile_id,
        cmd_specific_ctx.offset_into_worker_slice,
        ttnn::ccl::coord_t(cmd_ctx.command_tensor.worker_start_offset_in_slice.x, cmd_ctx.command_tensor.worker_start_offset_in_slice.y), // Offset into tensor slice
        ttnn::ccl::coord_t(cmd_specific_ctx.valid_worker_slice_shape.x, cmd_specific_ctx.valid_worker_slice_shape.y),
        // In tiles for tile layout
        ttnn::ccl::coord_t(cmd_ctx.command_tensor.tensor_shape.x, cmd_ctx.command_tensor.tensor_shape.y),
        ttnn::ccl::coord_t(cmd_ctx.command_tensor.tensor_slice_shape.x, cmd_ctx.command_tensor.tensor_slice_shape.y),
        cmd_ctx.local_l1_scratch_buffer_address,
        cmd_ctx.tensor_addrgen,
        n_pages,
        cmd_ctx.page_size,
        last_page_of_worker
    );

    cb_push_back(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages);
}

template <typename Addrgen>
FORCE_INLINE void try_advance(command_context &cmd_ctx) {
    switch (cmd_ctx.current_cmd_header.code) {
        case ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_EDM:
            try_advance_read_tensor_to_cb(cmd_ctx);
            break;
        default:
            ASSERT(false);
    };
}


/*
* CCL Send will present various operating modes. Although there is only a single send kernel, it may (compile time) dispatch
* implementations depending on those invocation parameters.
*/
void kernel_main() {
    std::size_t arg_idx = 0;

    ///////////////////////////////////////////////////
    // ARGS
    ///////////////////////////////////////////////////

    // Load the input tensor spec
    address_t tensor_address = get_arg_val<address_t>(arg_idx++);
    size_t in0_num_commands = get_arg_val<address_t>(arg_idx++);
    size_t in0_command_start_offset = get_arg_val<address_t>(arg_idx++);
    size_t in1_num_commands = get_arg_val<address_t>(arg_idx++);
    size_t in1_command_start_offset = get_arg_val<address_t>(arg_idx++);

    // Assuming whole page transmissions (which is the only mode we support at the moment)
    // -> however, wanted to call it out here to make it clear that we need to pull this
    //    out when we start enabling other modes
    const uint32_t packet_size_in_pages = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t in0_page_size = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t in1_page_size = get_arg_val<uint32_t>(arg_idx++);
    auto in0_tensor_addrgen = build_source_address_generator<in0_tensor_layout, in0_buffer_type, in0_page_layout>(arg_idx, tensor_address, in0_page_size, in0_cb_id);
    auto in1_tensor_addrgen = build_source_address_generator<in1_tensor_layout, in1_buffer_type, in1_page_layout>(arg_idx, tensor_address, in1_page_size, in1_cb_id);

    ttnn::ccl::cmd::CclCommandTensor in0_command_tensor;
    ttnn::ccl::cmd::CclCommandTensor in1_command_tensor;

    // Don't use CBs because there appears to be a bug if we have the same producer/consumer core to a given CB
    // Instead, open up the CB and use it as a raw scratch space6
    const uint32_t in0_local_l1_scratch_buffer_address = get_write_ptr(in0_cb_id);
    const uint32_t in1_local_l1_scratch_buffer_address = get_write_ptr(in1_cb_id);

    // #ifdef DEBUG_PRINT_ENABLED
    // DPRINT << "ccl_send_reader has " << (uint32_t)num_commands << " commands" << ENDL();
    // #endif


    std::array<command_context, 2> cmd_ctxs = {
        {in0_command_tensor, in0_num_commands, in0_command_start_offset, in0_cb_id, in0_local_l1_scratch_buffer_address, in0_page_size, packet_size_in_pages, {}},
        {in1_command_tensor, in1_num_commands, in1_command_start_offset, in1_cb_id, in1_local_l1_scratch_buffer_address, in1_page_size, packet_size_in_pages, {}}
    };

    while (!cmd_ctxs[0].is_complete() || !cmd_ctxs[1].is_complete()) {
        for (auto &cmd_ctx : cmd_ctxs) {
            if (!cmd_ctx.is_complete()) {
                if (!cmd_ctx.current_command_active()) {
                    cmd_ctx.fetch_next_command();
                }
                try_advance(cmd_ctx);
            }
        }
    }

    /*
    for (std::size_t i = 0; i < in0_num_commands; ++i) {
        // Generalized would be to get the command header info and then dispatch accordingly - if the command type is singular
        //
        std::size_t old_arg_idx = arg_idx;
        ttnn::ccl::cmd::update_command_tensor(arg_idx, command_tensor);
        std::size_t new_arg_idx = arg_idx;

        {
            // print_tensor_command(i, command_tensor);
            ASSERT(command_tensor.worker_pages_per_slice > 0);

            // CURRENTLY ONLY SUPPORTS WRAPPED TENSOR ITERATION COMMANDS
            // Implemented really inefficiently for now - in the future we can do more efficient packing and also change
            // the tensor read API to require the information in a more efficient way (less intermediate calculations)
            // const shape_t tensor_slice_start_offset = ttnn::ccl::build_from_args<shape_t>(arg_idx); // Should be RT
            shape_t valid_worker_slice_shape = build_wrapped_row_tensor_slice(command_tensor.worker_pages_per_slice); // Parametrizable by ct arg

            shape_t const& worker_start_offset_global = worker_wrapped_offset_to_coord(command_tensor.tensor_slice_shape, command_tensor.worker_start_offset_in_slice);
            shape_t const& global_offset = command_tensor.tensor_slice_offset + worker_start_offset_global;

            uint32_t curr_tile_id = get_flat_index_from_shape(command_tensor.tensor_shape, global_offset);

            // DPRINT << "valid_worker_slice_shape.w: " << valid_worker_slice_shape.w << ENDL();
            // DPRINT << "valid_worker_slice_shape.z: " << valid_worker_slice_shape.z << ENDL();
            // DPRINT << "valid_worker_slice_shape.y: " << valid_worker_slice_shape.y << ENDL();
            // DPRINT << "valid_worker_slice_shape.x: " << valid_worker_slice_shape.x << ENDL();
            // DPRINT << "global_offset.w: " << global_offset.w << ENDL();
            // DPRINT << "global_offset.z: " << global_offset.z << ENDL();
            // DPRINT << "global_offset.y: " << global_offset.y << ENDL();
            // DPRINT << "global_offset.x: " << global_offset.x << ENDL();
            // DPRINT << "curr_tile_id: " << curr_tile_id << ENDL();

            uint32_t offset_into_worker_slice = 0;
            bool last_page_of_worker = false;
            for (uint32_t p = 0; p < command_tensor.worker_pages_per_slice; p += packet_size_in_pages) {
                cb_reserve_back(cb_id, packet_size_in_pages);

                uint32_t n_pages = std::min(packet_size_in_pages, command_tensor.worker_pages_per_slice - p);
                ASSERT(command_tensor.worker_start_offset_in_slice.w == 0);
                ASSERT(command_tensor.worker_start_offset_in_slice.z == 0);
                ASSERT(valid_worker_slice_shape.w == 1);
                ASSERT(valid_worker_slice_shape.z == 1);
                ASSERT(command_tensor.tensor_shape.w == 1);
                ASSERT(command_tensor.tensor_shape.z == 1);
                ASSERT(command_tensor.tensor_slice_shape.w == 1);
                ASSERT(command_tensor.tensor_slice_shape.z == 1);

                // DPRINT << "iter "<< p << " curr_tile_id: " << curr_tile_id << ENDL();

                read_wrapped_chunk_from_output_tensor_to_address(
                    curr_tile_id,
                    offset_into_worker_slice,
                    ttnn::ccl::coord_t(command_tensor.worker_start_offset_in_slice.x, command_tensor.worker_start_offset_in_slice.y), // Offset into tensor slice
                    ttnn::ccl::coord_t(valid_worker_slice_shape.x, valid_worker_slice_shape.y),
                    // In tiles for tile layout
                    ttnn::ccl::coord_t(command_tensor.tensor_shape.x, command_tensor.tensor_shape.y),
                    ttnn::ccl::coord_t(command_tensor.tensor_slice_shape.x, command_tensor.tensor_slice_shape.y),
                    local_l1_scratch_buffer_address,
                    tensor_addrgen,
                    n_pages,
                    page_size,
                    last_page_of_worker
                );

                cb_push_back(cb_id, packet_size_in_pages);
            }
        }
    }
    */
    ////////////////////////////////////////////////////////////////////////////////////

}
