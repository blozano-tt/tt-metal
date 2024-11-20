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
#include <variant>

///////////////////////////////////////////////////
// COMPILE TIME ARGS
///////////////////////////////////////////////////

constexpr TensorMemoryLayout tensor0_layout = static_cast<TensorMemoryLayout>(get_compile_time_arg_val(0));
constexpr BufferType buffer0_type = static_cast<BufferType>(get_compile_time_arg_val(1));
constexpr Layout tensor0_page_layout = static_cast<Layout>(get_compile_time_arg_val(2));
constexpr uint32_t cb0_id = get_compile_time_arg_val(3);
constexpr TensorMemoryLayout tensor1_layout = static_cast<TensorMemoryLayout>(get_compile_time_arg_val(4));
constexpr BufferType buffer1_type = static_cast<BufferType>(get_compile_time_arg_val(5));
constexpr Layout tensor1_page_layout = static_cast<Layout>(get_compile_time_arg_val(6));
constexpr uint32_t cb1_id = get_compile_time_arg_val(7);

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
FORCE_INLINE auto build_source_address_generator(std::size_t &arg_idx, address_t tensor_address, std::size_t page_size, sharded_addrgen_fields const& tensor_sharded_addrgen_fields, uint32_t cb_id_in) -> typename source_tensor_addrgen<tensor_layout, buffer_type, page_layout>::type {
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

// TODO: rename to tensor IO command context
struct wrapped_worker_slice_read_context {
    shape_t valid_worker_slice_shape;
    shape_t worker_start_offset_global;
    shape_t global_offset;
    uint32_t curr_tile_id = 0;
    uint32_t offset_into_worker_slice = 0;
    uint32_t current_page_offset_in_packet = 0;
};
// using cmd_specific_context = std::variant<wrapped_worker_slice_read_context>;
union cmd_specific_context {
    wrapped_worker_slice_read_context wrapped_worker_slice_read_ctx;
    cmd_specific_context(){}
};

template <typename Addrgen>
struct command_context_t final {
    FORCE_INLINE command_context_t(
        // ttnn::ccl::cmd::CclCommandTensor &&command_tensor,
        Addrgen &addrgen,
        size_t num_commands,
        size_t start_arg_idx,
        size_t cb_id,
        size_t local_l1_scratch_buffer_address,
        size_t page_size,
        size_t packet_size_in_pages) :
        // command_tensor(std::move(command_tensor)),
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

    FORCE_INLINE bool is_complete() const {
        return command_idx >= num_commands;
    }

    FORCE_INLINE void complete_current_command() {
        command_idx++;
    }

    FORCE_INLINE bool current_command_active() const {
        return populated;
    }

    FORCE_INLINE void fetch_next_command() {
        populated = true;
        current_cmd_header = ttnn::ccl::cmd::update_command_tensor(arg_idx, command_tensor);
        // TODO: based on command category/class, some of this setup could be shared
        switch (current_cmd_header.code) {
            case ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_EDM: {
                shape_t valid_worker_slice_shape = build_wrapped_row_tensor_slice(command_tensor.worker_pages_per_slice); // Parametrizable by ct arg

                shape_t const& worker_start_offset_global = worker_wrapped_offset_to_coord(command_tensor.tensor_slice_shape, command_tensor.worker_start_offset_in_slice);
                shape_t const& global_offset = command_tensor.tensor_slice_offset + worker_start_offset_global;

                size_t curr_tile_id = get_flat_index_from_shape(command_tensor.tensor_shape, global_offset);
                cmd_specific_ctx.wrapped_worker_slice_read_ctx = wrapped_worker_slice_read_context{
                    valid_worker_slice_shape,
                    worker_start_offset_global,
                    global_offset,
                    curr_tile_id
                };
            } break;
            default:
                ASSERT(false);
        }
    }
};


template <tt::tt_metal::TensorMemoryLayout TENSOR_LAYOUT, tt::tt_metal::Layout MEM_LAYOUT,typename Addrgen>
FORCE_INLINE void try_advance_read_tensor_to_cb(command_context_t<Addrgen> &cmd_ctx) {
    // TODO: future generic implementation:
    // if (!input_ready_check_non_blocking()) // templatized or function ptr arg
    //    return
    // if (!output_ready_check_non_blocking()) // templatized or function ptr arg
    //     return
    //
    // move_tensor_data();
    // notify_output_of_new_data(); // e.g. could be cb_pop_front, notify EDM
    //

    if (!cb_pages_reservable_at_back(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages)) {
        return;
    }

    wrapped_worker_slice_read_context &cmd_specific_ctx = cmd_ctx.cmd_specific_ctx.wrapped_worker_slice_read_ctx;//std::get<wrapped_worker_slice_read_context>(cmd_ctx.cmd_specific_ctx);
    // wrapped_worker_slice_read_context &cmd_specific_ctx = cmd_ctx.cmd_specific_ctx;//std::get<wrapped_worker_slice_read_context>(cmd_ctx.cmd_specific_ctx);

    size_t contig_pages_advanced = 1;
    cb_reserve_back(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages);
    uint32_t l1_read_addr = get_read_ptr(cmd_ctx.cb_id);
    for (size_t i = 0; i < cmd_ctx.packet_size_in_pages; i += contig_pages_advanced) {

        uint32_t n_pages = std::min<size_t>(cmd_ctx.packet_size_in_pages, cmd_ctx.command_tensor.worker_pages_per_slice - cmd_specific_ctx.current_page_offset_in_packet);
        ASSERT(command_tensor.worker_start_offset_in_slice.w == 0);
        ASSERT(command_tensor.worker_start_offset_in_slice.z == 0);
        ASSERT(valid_worker_slice_shape.w == 1);
        ASSERT(valid_worker_slice_shape.z == 1);
        ASSERT(command_tensor.tensor_shape.w == 1);
        ASSERT(command_tensor.tensor_shape.z == 1);
        ASSERT(command_tensor.tensor_slice_shape.w == 1);
        ASSERT(command_tensor.tensor_slice_shape.z == 1);

        auto const [noc_addr, contig_pages_] = get_noc_addr_and_contiguous_pages<TENSOR_LAYOUT, MEM_LAYOUT>(
            cmd_specific_ctx.curr_tile_id,
            cmd_specific_ctx.offset_into_worker_slice,
            cmd_ctx.command_tensor.worker_start_offset_in_slice,
            cmd_ctx.tensor_addrgen,
            cmd_ctx.command_tensor.tensor_slice_shape);

        bool last_page_of_worker = false;  // unused - TODO: remove

        {
            contig_pages_advanced = std::min<int32_t>(cmd_ctx.packet_size_in_pages - i, std::min<int32_t>(contig_pages_, contig_pages_));
            noc_async_read(l1_read_addr, noc_addr, cmd_ctx.page_size * contig_pages_advanced);
        }
        l1_read_addr += cmd_ctx.page_size * contig_pages_advanced;

        ttnn::ccl::v2::advance_worker_global_page(
            cmd_specific_ctx.curr_tile_id, // Updated internally
            cmd_specific_ctx.offset_into_worker_slice,
            cmd_ctx.command_tensor.worker_start_offset_in_slice,
            cmd_specific_ctx.valid_worker_slice_shape,
            cmd_ctx.command_tensor.tensor_slice_shape,
            cmd_ctx.command_tensor.tensor_shape,
            contig_pages_advanced,
            last_page_of_worker
        );
    }

    cmd_specific_ctx.current_page_offset_in_packet = 0;

    noc_async_read_barrier();
    // TODO: Move to tagged reads so we don't need to block here
    cb_push_back(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages);
}




template <tt::tt_metal::TensorMemoryLayout TENSOR_LAYOUT, tt::tt_metal::Layout MEM_LAYOUT,typename Addrgen>
FORCE_INLINE void try_advance_write_tensor_from_cb(command_context_t<Addrgen> &cmd_ctx) {
    // TODO: future generic implementation:
    // if (!input_ready_check_non_blocking()) // templatized or function ptr arg
    //    return
    // if (!output_ready_check_non_blocking()) // templatized or function ptr arg
    //     return
    //
    // move_tensor_data();
    // notify_output_of_new_data(); // e.g. could be cb_pop_front, notify EDM
    //


    if (!cb_pages_available_at_front(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages)) {
        return;
    }

    wrapped_worker_slice_read_context &cmd_specific_ctx = cmd_ctx.cmd_specific_ctx.wrapped_worker_slice_read_ctx;//std::get<wrapped_worker_slice_read_context>(cmd_ctx.cmd_specific_ctx);
    // wrapped_worker_slice_read_context &cmd_specific_ctx = cmd_ctx.cmd_specific_ctx;//std::get<wrapped_worker_slice_read_context>(cmd_ctx.cmd_specific_ctx);

    cb_wait_front(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages);

    ASSERT(cmd_ctx.command_tensor.worker_pages_per_slice >= cmd_specific_ctx.current_page_offset_in_packet);
    uint32_t n_pages = std::min<size_t>(cmd_ctx.packet_size_in_pages, cmd_ctx.command_tensor.worker_pages_per_slice - cmd_specific_ctx.current_page_offset_in_packet);
    ASSERT(command_tensor.worker_start_offset_in_slice.w == 0);
    ASSERT(command_tensor.worker_start_offset_in_slice.z == 0);
    ASSERT(valid_worker_slice_shape.w == 1);
    ASSERT(valid_worker_slice_shape.z == 1);
    ASSERT(command_tensor.tensor_shape.w == 1);
    ASSERT(command_tensor.tensor_shape.z == 1);
    ASSERT(command_tensor.tensor_slice_shape.w == 1);
    ASSERT(command_tensor.tensor_slice_shape.z == 1);

    bool last_page_of_worker = false;  // unused - TODO: remove
    v2::write_wrapped_chunk<TENSOR_LAYOUT, MEM_LAYOUT>(
        cmd_specific_ctx.curr_tile_id,
        cmd_specific_ctx.offset_into_worker_slice,
        cmd_ctx.command_tensor.worker_start_offset_in_slice,
        cmd_specific_ctx.valid_worker_slice_shape,
        // In tiles for tile layout
        cmd_ctx.command_tensor.tensor_shape,
        cmd_ctx.command_tensor.tensor_slice_shape,
        cmd_ctx.local_l1_scratch_buffer_address,
        cmd_ctx.tensor_addrgen,
        n_pages,
        cmd_ctx.page_size,
        last_page_of_worker
    );

    // Advance through the "loop"
    // cmd_specific_ctx.current_page_offset_in_packet += n_pages;
    // if (cmd_specific_ctx.current_page_offset_in_packet == cmd_ctx.command_tensor.worker_pages_per_slice) {
    cmd_specific_ctx.current_page_offset_in_packet = 0;
    // }
    noc_async_writes_flushed();

    // TODO: Move to tagged reads so we don't need to block here
    cb_pop_front(cmd_ctx.cb_id, cmd_ctx.packet_size_in_pages);
}

template <tt::tt_metal::TensorMemoryLayout TENSOR_LAYOUT, tt::tt_metal::Layout MEM_LAYOUT, typename Addrgen>
FORCE_INLINE void try_advance(command_context_t<Addrgen> &cmd_ctx) {
    switch (cmd_ctx.current_cmd_header.code) {
        case ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_EDM: // STREAM TENSOR TO CB
            try_advance_read_tensor_to_cb<TENSOR_LAYOUT, MEM_LAYOUT>(cmd_ctx);
            break;
        case ttnn::ccl::cmd::CclCommandCode::STREAM_CB_TO_TENSOR:
            try_advance_write_tensor_from_cb<TENSOR_LAYOUT, MEM_LAYOUT>(cmd_ctx);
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
    address_t tensor_address0 = get_arg_val<address_t>(arg_idx++);
    address_t tensor_address1 = get_arg_val<address_t>(arg_idx++);
    size_t num_commands0 = get_arg_val<address_t>(arg_idx++);
    size_t command0_start_offset = get_arg_val<address_t>(arg_idx++);
    size_t num_commands1 = get_arg_val<address_t>(arg_idx++);
    size_t command1_start_offset = get_arg_val<address_t>(arg_idx++);

    // Assuming whole page transmissions (which is the only mode we support at the moment)
    // -> however, wanted to call it out here to make it clear that we need to pull this
    //    out when we start enabling other modes
    const uint32_t packet_size_in_pages = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t tensor0_page_size = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t tensor1_page_size = get_arg_val<uint32_t>(arg_idx++);
    auto tensor0_addrgen = build_source_address_generator<tensor0_layout, buffer0_type, tensor0_page_layout>(arg_idx, tensor_address0, tensor0_page_size, in0_sharded_addrgen_fields, cb0_id);
    auto tensor1_addrgen = build_source_address_generator<tensor1_layout, buffer1_type, tensor1_page_layout>(arg_idx, tensor_address1, tensor1_page_size, in1_sharded_addrgen_fields, cb1_id);

    // Don't use CBs because there appears to be a bug if we have the same producer/consumer core to a given CB
    // Instead, open up the CB and use it as a raw scratch space6
    const uint32_t local_l1_scratch_buffer_address0 = get_write_ptr(cb0_id);
    const uint32_t local_l1_scratch_buffer_address1 = get_write_ptr(cb1_id);

    #ifdef DEBUG_PRINT_ENABLED
    DPRINT << "ccl_send_reader has " << (uint32_t)num_commands << " commands" << ENDL();
    #endif

    auto operand_0_cmd_ctx = command_context_t<decltype(tensor0_addrgen)>(
        // std::move(command_tensor0),
        tensor0_addrgen,
        num_commands0,
        command0_start_offset,
        cb0_id,
        local_l1_scratch_buffer_address0,
        tensor0_page_size,
        packet_size_in_pages);

    auto operand_1_cmd_ctx = command_context_t<decltype(tensor1_addrgen)>(
        // std::move(command_tensor1),
        tensor1_addrgen,
        num_commands1,
        command1_start_offset,
        cb1_id,
        local_l1_scratch_buffer_address1,
        tensor1_page_size,
        packet_size_in_pages);
    bool stream0_done = false;
    bool stream1_done = false;
    while (!stream0_done || !stream1_done) {
        stream0_done = operand_0_cmd_ctx.is_complete();
        stream1_done = operand_1_cmd_ctx.is_complete();
        if (!stream0_done) {
            if (!operand_0_cmd_ctx.current_command_active()) {
                operand_0_cmd_ctx.fetch_next_command();
            }
            try_advance<tensor0_layout, tensor0_page_layout>(operand_0_cmd_ctx);
        }
        if (!stream1_done) {
            if (!operand_1_cmd_ctx.current_command_active()) {
                operand_1_cmd_ctx.fetch_next_command();
            }
            try_advance<tensor1_layout, tensor1_page_layout>(operand_1_cmd_ctx);
        }
    }

}
