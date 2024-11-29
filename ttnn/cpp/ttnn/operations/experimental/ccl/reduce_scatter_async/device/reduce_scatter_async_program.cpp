// SPDX-FileCopyrightText: © 2024 Tenstorrent AI ULC.
//
// SPDX-License-Identifier: Apache-2.0
///


#include <atomic>
#include <cstdint>
#include <limits>
#include <vector>
#include <ranges>
#include "kernels/kernel_types.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/erisc_datamover_builder.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "tt_metal/host_api.hpp"
#include "ttnn/operation.hpp"

#include "ttnn/cpp/ttnn/operations/ccl/common/uops/ccl_command.hpp"
// For reduction op
#include "ttnn/cpp/ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_types.hpp"
#include "ttnn/operations/eltwise/binary/common/binary_op_utils.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/uops/ccl_command.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
namespace ttnn::experimental::ccl::reduce_scatter_detail {

using ttnn::ccl::Shape4D;
using ttnn::ccl::cmd::CclCommandTensor;

// TODO: promote to header

struct ReduceScatterCircularBuffers {
    CBHandle reader_to_writer_shortcut_cb = 0;
    CBHandle reader_to_math_operand0_cb = 0;
    CBHandle reader_to_math_operand1_cb = 0;
    CBHandle math_to_writer_cb = 0;
};

struct CircularBufferSpec {
    size_t cb_size;
    size_t page_size;
    uint32_t cb_index;
    tt::DataFormat df;
};

ReduceScatterCircularBuffers create_worker_circular_buffers(
    tt::tt_metal::Program& program,
    CoreRangeSet const& worker_core_range,
    CircularBufferSpec const& shortcut_cb_spec,
    CircularBufferSpec const& reader_to_math_cb_spec,
    CircularBufferSpec const& math_to_writer_cb_spec) {

    TT_FATAL(shortcut_cb_spec.cb_size % shortcut_cb_spec.page_size == 0, "Shortcut circular buffer size must be a multiple of the page size");
    TT_FATAL(reader_to_math_cb_spec.cb_size % reader_to_math_cb_spec.page_size == 0, "Reader to math circular buffer size must be a multiple of the page size");
    TT_FATAL(math_to_writer_cb_spec.cb_size % math_to_writer_cb_spec.page_size == 0, "Math to writer circular buffer size must be a multiple of the page size");

    auto generate_circular_buffer = [&program, &worker_core_range](CircularBufferSpec const& cb_spec) -> CBHandle{
        tt::tt_metal::CircularBufferConfig cb_config =
            tt::tt_metal::CircularBufferConfig(cb_spec.cb_size, {{cb_spec.cb_index, cb_spec.df}})
                .set_page_size(cb_spec.cb_index, cb_spec.page_size);
        CBHandle cb_handle = CreateCircularBuffer(program, worker_core_range, cb_config);
        return cb_handle;
    };

    return ReduceScatterCircularBuffers{
        generate_circular_buffer(shortcut_cb_spec),
        generate_circular_buffer(reader_to_math_cb_spec),
        generate_circular_buffer(reader_to_math_cb_spec),
        generate_circular_buffer(math_to_writer_cb_spec)
    };
}

ReduceScatterCircularBuffers create_worker_circular_buffers(
    tt::tt_metal::Program& program,
    CoreRangeSet const& worker_core_range,
    size_t fabric_buffer_size_pages,
    size_t page_size) {
    size_t buffer_depth_multiplier = 3;
    return create_worker_circular_buffers(
        program,
        worker_core_range,
        CircularBufferSpec{buffer_depth_multiplier * fabric_buffer_size_pages * page_size, page_size, tt::CB::c_in0, tt::DataFormat::Float32},
        CircularBufferSpec{buffer_depth_multiplier * fabric_buffer_size_pages * page_size, page_size, tt::CB::c_in0, tt::DataFormat::Float32},
        CircularBufferSpec{buffer_depth_multiplier * fabric_buffer_size_pages * page_size, page_size, tt::CB::c_in0, tt::DataFormat::Float32});

}



class LineTopology {
   public:
    LineTopology(
        size_t line_size,
        size_t line_index) : _line_size(line_size), _line_index(line_index) {}

    bool is_first_device_in_line(ttnn::ccl::EdmLineFabricOpInterface::Direction direction) const {
        if (direction == ttnn::ccl::EdmLineFabricOpInterface::Direction::FORWARD) {
            return _line_index == 0;
        } else {
            TT_ASSERT(direction == ttnn::ccl::EdmLineFabricOpInterface::Direction::BACKWARD);
            return _line_index == _line_size - 1;
        }
    }
    bool is_last_device_in_line(ttnn::ccl::EdmLineFabricOpInterface::Direction direction) const {
        if (direction == ttnn::ccl::EdmLineFabricOpInterface::Direction::BACKWARD) {
            return _line_index == 0;
        } else {
            TT_ASSERT(direction == ttnn::ccl::EdmLineFabricOpInterface::Direction::FORWARD);
            return _line_index == _line_size - 1;
        }
    }

    bool is_at_end_of_line() const {
        return _line_index == 0 || _line_index == _line_size - 1;
    }

    size_t line_size() const {
        return _line_size;
    }

    size_t line_index() const {
        return _line_index;
    }

    ttnn::ccl::Topology topology() const {
        return ttnn::ccl::Topology::Linear;
    }

   private:
    size_t _line_size;
    size_t _line_index;
};

/*
 * Core range sets for line topology
 * BORROWED FROM REDUCE SCATTER but modified a fair bit
 * TODO: COMMONIZE
 */
CoreRangeSet select_worker_cores_for_line_topology(size_t num_links) {
    static constexpr std::size_t num_directions_per_line = 2;
    return CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_links * num_directions_per_line - 1, 0)));
}

/*
 * Returns 1 or 2 core range sets. Typically returns only one but in the case of a line reduce scatter where we are at the end of the line,
 * then we must split the core range in half (and return 2), one for each direction where half the cores will invoke the ccl::send kernel
 * to implement the start of the line and the others will invoke the typical reduce scatter worker kernels.
 * BORROWED FROM REDUCE SCATTER
 * TODO: COMMONIZE
 */
CoreRangeSet select_worker_cores(ttnn::ccl::Topology const topology, size_t num_links) {
    switch (topology) {
        case ttnn::ccl::Topology::Linear:
            return select_worker_cores_for_line_topology(num_links);

        case ttnn::ccl::Topology::Ring:
            TT_THROW("Ring topology support not yet added to async reduce scatter");
            return select_worker_cores_for_line_topology(num_links);

        default: TT_ASSERT(false, "Unsupported topology"); return CoreRangeSet();
    };
}


// Shape4D<uint32_t> from_tensor_shape(ttnn::Shape const& shape) {
//     constexpr size_t max_rank = 4;
//     TT_FATAL(shape.size() <= max_rank, "Reduce scatter device code only supports tensors up to rank 4. Current tensor rank is {}. The host code calling the program factory must reduce the dimensionality", shape.size());

//     Shape4D<uint32_t> shape4d = {1,1,1,1};
//     size_t output_index = max_rank - 1;
//     for (int i = shape.size() - 1; i >= 0; --i) {
//         shape4d[output_index] = shape[i];
//         output_index--;
//     }
//     return shape4d;
// }

// Pairs of slice size and slice offset
auto compute_evenly_split_sizes(size_t size, size_t num_slices) {

    const int64_t num_larger_slices_total = size % num_slices;
    const bool evenly_divisible = num_larger_slices_total == 0;
    const int64_t smaller_slice_size = size / num_slices;
    const int64_t larger_slice_size = smaller_slice_size + !evenly_divisible;

    auto compute_slice_dim_size =
        [larger_slice_size, smaller_slice_size, num_larger_slices_total](int64_t slice_index) {
            bool is_larger_slice = slice_index < num_larger_slices_total;
            return is_larger_slice ? larger_slice_size : smaller_slice_size;
        };

    auto compute_slice_offset = [num_larger_slices_total, larger_slice_size, smaller_slice_size](int64_t slice_index) {
        int64_t num_larger_slices = std::min(slice_index, num_larger_slices_total);
        int64_t num_smaller_slices = std::min(slice_index - num_larger_slices, 0L);
        return num_larger_slices * larger_slice_size + (slice_index - num_larger_slices) * smaller_slice_size;
    };

    auto compute_slice_size_and_offset = [compute_slice_dim_size,compute_slice_offset](size_t slice_index) -> std::pair<size_t, size_t> {
        return {compute_slice_dim_size(slice_index), compute_slice_offset(slice_index)};
    };
    return std::views::iota(0ul, num_slices) | std::views::transform([compute_slice_size_and_offset](size_t slice_index) {
            return compute_slice_size_and_offset(slice_index);
        });

}

//
// Assumed that the tensor_slice shape is in terms of pages, not elements
std::vector<ttnn::ccl::v2::TensorSlice> compute_page_aligned_slices(
    size_t const num_slices, const Tensor& input_tensor, size_t split_dim) {
    std::vector<ttnn::ccl::v2::TensorSlice> tensor_slices;

    auto const& input_tensor_shape = input_tensor.get_shape();
    tensor_slices.reserve(num_slices);

    // split the input tensor, by shape, into pieces
    ttnn::ccl::v2::TensorSlice reference_tensor = {
        from_tensor_shape(input_tensor_shape), from_tensor_shape(input_tensor_shape), {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
    auto to_cmd_tensor = [&reference_tensor, split_dim](std::pair<size_t, size_t> size_offset) {
        auto cmd_tensor = reference_tensor;
        cmd_tensor.tensor_slice_shape[split_dim] = size_offset.first;
        cmd_tensor.tensor_slice_offset[split_dim] = size_offset.second;
        return cmd_tensor;
    };

    const auto tensor_slices_view = compute_evenly_split_sizes(input_tensor_shape[split_dim], num_slices) |
        std::views::transform([to_cmd_tensor](auto size_offset) { return to_cmd_tensor(size_offset); });

    std::ranges::copy(tensor_slices, std::back_inserter(tensor_slices));

    return tensor_slices;
}

// //
// // Assumed that the tensor_slice shape is in terms of pages, not elements
// std::vector<ttnn::ccl::v2::TensorSlice> split_tensor_slice_across_workers_wrapped_page_aligned(ttnn::ccl::v2::TensorSlice const& tensor_slice, size_t num_workers) {
//     std::vector<ttnn::ccl::v2::TensorSlice> worker_slices;
//     worker_slices.reserve(num_workers);

//     const size_t num_pages = tensor_slice.tensor_slice_shape.volume();

//     auto to_cmd_tensor = [&tensor_slice](std::pair<size_t, size_t> size_offset) {
//         auto cmd_tensor = tensor_slice;
//         cmd_tensor.worker_pages_per_slice = size_offset.first;
//         cmd_tensor.worker_start_offset_in_slice.x = size_offset.second;
//         return cmd_tensor;
//     };

//     const auto worker_slices_view =
//         compute_evenly_split_sizes(num_pages, num_workers) |
//         std::views::transform([to_cmd_tensor](auto size_offset) { return to_cmd_tensor(size_offset); });

//     std::ranges::copy(worker_slices_view, std::back_inserter(worker_slices));

//     return worker_slices;
// }


// TODO: promote to common
std::vector<ttnn::ccl::v2::TensorSlice> generate_tensor_slices(
    const size_t num_slices, const Tensor& tensor, size_t split_dim) {
    return compute_page_aligned_slices(num_slices, tensor, split_dim);
}

// // Outer vector = per worker command stream, inner vector = commands
// std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> split_tensor_slices_across_workers_page_aligned_page_aligned(
//     size_t num_workers, size_t split_dim, std::vector<ttnn::ccl::v2::TensorSlice> const& tensor_slices) {
//     // not split up across workers yet

//     auto worker_slices_streams = std::vector<std::vector<ttnn::ccl::v2::TensorSlice>>();
//     for (auto const& tensor_slice : tensor_slices) {
//         auto const worker_slices = split_tensor_slice_across_workers_wrapped_page_aligned(tensor_slice, num_workers);
//         TT_FATAL(worker_slices.size() == num_workers, "Expected {} worker slices for tensor slice but got {}", num_workers, worker_slices.size());
//         for (size_t i = 0; i < num_workers; i++) {
//             worker_slices_streams[i].push_back(worker_slices[i]);
//         }
//     }

//     return worker_slices_streams;
// }

// Splits into forward and backward direction commands
std::tuple<std::vector<std::vector<ttnn::ccl::v2::TensorSlice>>, std::vector<std::vector<ttnn::ccl::v2::TensorSlice>>> split_worker_slices_by_direction(
    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> const& worker_slices, LineTopology const& topology) {
    size_t const num_slices_forward = topology.line_size() - 1;
    size_t const num_slices_backward = topology.line_size() - num_slices_forward;

    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> forward_direction_commands;
    forward_direction_commands.reserve(num_slices_forward);
    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> backward_direction_commands;
    backward_direction_commands.reserve(num_slices_backward);

    // first num_slices_forward slices are forward, rest are backward
    std::ranges::copy(worker_slices.begin(), worker_slices.begin() + num_slices_forward, std::back_inserter(forward_direction_commands));
    std::ranges::copy(worker_slices.begin() + num_slices_forward, worker_slices.end(), std::back_inserter(backward_direction_commands));

    return {forward_direction_commands, backward_direction_commands};
}

// Splits into forward and backward direction commands
std::tuple<std::vector<ttnn::ccl::v2::TensorSlice>, std::vector<ttnn::ccl::v2::TensorSlice>> split_tensor_slices_by_direction(
    std::vector<ttnn::ccl::v2::TensorSlice> const& tensor_slices, LineTopology const& topology) {
    size_t const num_slices_forward = topology.line_size() - 1;
    size_t const num_slices_backward = topology.line_size() - num_slices_forward;

    std::vector<ttnn::ccl::v2::TensorSlice> forward_direction_slices;
    forward_direction_slices.reserve(num_slices_forward);
    std::vector<ttnn::ccl::v2::TensorSlice> backward_direction_slices;
    backward_direction_slices.reserve(num_slices_backward);

    // first num_slices_forward slices are forward, rest are backward
    std::ranges::copy(tensor_slices.begin(), tensor_slices.begin() + num_slices_forward, std::back_inserter(forward_direction_slices));
    std::ranges::copy(tensor_slices.begin() + num_slices_forward, tensor_slices.end(), std::back_inserter(backward_direction_slices));

    return {forward_direction_slices, backward_direction_slices};
}

/*
// TODO: Commonize as generic generate_read_command_kernel_rt_args function which can be reused by all-gather
std::vector<uint32_t> generate_read_command_kernel_rt_args(
    LineTopology const& topology_config,
    Tensor &intermediates_tensor,
    ttnn::ccl::EdmLineFabricOpInterface const& line_fabric,
    std::vector<CclCommandTensor> const& tensor_read_commands)
{
    TT_ASSERT(topology_config.line_size() - 1 == tensor_read_commands.size());
    auto num_slices = tensor_read_commands.size();

    // Add the command args
    TT_ASSERT(intermediates_tensor.get_shape().size() == 4, "Only 4D tensors are supported for reduce scatter");

    auto const page_size = intermediates_tensor.buffer()->page_size();
    auto const max_whole_pages_per_edm_buffer = line_fabric.get_edm_buffer_size_bytes() / page_size;
    std::vector<uint32_t> args = {
        static_cast<uint32_t>(intermediates_tensor.buffer()->address()),
        static_cast<uint32_t>(tensor_read_commands.size()),
        max_whole_pages_per_edm_buffer,
        page_size
    };

    std::size_t logged_arg_idx = 0;
    log_trace(tt::LogOp, "ccl_send arg[{}]: buffer_address = {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send arg[{}]: num_commands = {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send arg[{}]: max_whole_pages_per_edm_buffer {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send arg[{}]: page_size {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;

    auto const& addr_gen_rt_args = ttnn::ccl::emit_address_generator_runtime_args(intermediates_tensor.device(), intermediates_tensor);
    std::ranges::copy(addr_gen_rt_args, std::back_inserter(args));
    for (auto const& arg : addr_gen_rt_args) {
        log_trace(tt::LogOp, "ccl_send arg[{}]: addr_gen_rt_args[] {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    }

    log_trace(tt::LogOp, "Generating {} ccl send commands", tensor_read_commands.size());
    // TODO: relocate this function to a commonly accessible location
    ttnn::ccl::worker_detail::emit_ccl_send_slice_sequence_commands(tensor_read_commands, args);

    log_trace(tt::LogOp, "Reduce Scatter Sender Worker has {} RT Args: {}", args.size(), args);

    return args;
}
*/

/*
 * Returns the reader, math, and writer kernels, respectively
 */
std::tuple<KernelHandle, KernelHandle, KernelHandle> build_line_reduce_scatter_worker_ct(
        Program& program,
        // 0: local input tensor, 2: (from remote) input tensor
        std::vector<const Tensor*> const& input_tensors,
        ReduceScatterCircularBuffers const& cb_handles,
        Tensor const& local_output_tensor,
        // may need to split this up per direction - though both directions should have the same general tensor
        // specs - particularly w.r.t. the attributes that are used for compile time args
        Tensor const& remote_output_tensor,
        CoreRangeSet const& worker_core_range,
        ttnn::operations::binary::BinaryOpType reduce_op)
{
    TT_FATAL(input_tensors.size() == 2, "Reduce scatter only supports two input tensors. One for the original input tensor and one temporary one that holds inputs from the remote chip");
    // Summary:
    // == READER ==
    //  - First CB: shortcut to writer
    //  - Second CB: to math (local input)
    //  - Third CB: to math (remote input)

    static std::string const& receiver_kernel_path = "ttnn/cpp/ttnn/operations/ccl/common/kernels/ccl_send_reader_two_input.cpp";
    static std::string const& forward_sender_kernel_path = receiver_kernel_path;
    static std::string const& reduce_kernel_path = "ttnn/cpp/ttnn/operations/eltwise/binary/device/kernels/compute/eltwise_binary_kernel.cpp";

    // Generate the reader kernel
    std::array<size_t, 3> reader_to_math_circular_buffers = {cb_handles.reader_to_writer_shortcut_cb, cb_handles.reader_to_math_operand0_cb, cb_handles.reader_to_math_operand1_cb};
    auto reader_kernel_id = ttnn::ccl::worker_detail::generate_multi_command_stream_kernel_ct_args(
        program,
        std::vector<size_t>(reader_to_math_circular_buffers.begin(), reader_to_math_circular_buffers.end()),
        input_tensors,
        worker_core_range,
        ReaderDataMovementConfig{}
    );

    // Generate the math/reducer kernel
    std::vector<uint32_t> compute_kernel_args = {};
    constexpr bool fp32_dest_acc_en = false;
    constexpr bool math_approx_mode = false;
    std::map<string, string> eltwise_defines = ttnn::operations::binary::utils::get_defines(reduce_op);
    auto math_kernel_id = tt::tt_metal::CreateKernel(
        program,
        reduce_kernel_path,
        worker_core_range,
        tt::tt_metal::ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .fp32_dest_acc_en = fp32_dest_acc_en,
            .math_approx_mode = math_approx_mode,
            .compile_args = compute_kernel_args,
            .defines = eltwise_defines});

    // Generate the sender kernel
    auto sender_kernel_id = ttnn::ccl::worker_detail::generate_multi_command_stream_kernel_ct_args(
        program,
        {cb_handles.reader_to_writer_shortcut_cb, cb_handles.math_to_writer_cb},
        {&remote_output_tensor, &local_output_tensor},
        worker_core_range,
        WriterDataMovementConfig{}
    );

    return {reader_kernel_id, math_kernel_id, sender_kernel_id};
}

size_t get_page_size(const Tensor& tensor) {
    if(tensor.get_layout() == Layout::TILE) {
        auto dtype = tt::tt_metal::datatype_to_dataformat_converter(tensor.get_dtype());
        return tensor.get_tile().get_tile_size(dtype);
        //this->page_size = input_tensors.at(0).buffer()->page_size();
    } else {
        return tensor.buffer()->page_size();
    }
}


// Move to a common place that tracks all this info per worker
struct WorkerTensorSlices {
    // first index == worker index, second index == slice index
    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> forward_direction_slices;
    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> backward_direction_slices;
};

WorkerTensorSlices generate_worker_tensor_slices(
    Tensor const& tensor,

    LineTopology const& topology_config,
    size_t num_workers,
    size_t dim
) {
    size_t const num_slices = topology_config.line_size();

    const auto tensor_slices = generate_tensor_slices(num_slices, tensor, dim);
    auto const [forward_direction_tensor_slices, backward_direction_tensor_slices] = split_tensor_slices_by_direction(tensor_slices, topology_config);
    return WorkerTensorSlices{
        split_tensor_slices_across_workers_page_aligned(num_workers, dim, forward_direction_tensor_slices),
        split_tensor_slices_across_workers_page_aligned(num_workers, dim, backward_direction_tensor_slices)
    };
}

void generate_reader_kernel_ccl_commands(
    Tensor const& input_tensor0,
    ttnn::ccl::cmd::CclHostLowLevelCommandSequence &tensor0_command_sequence_out,
    bool in_tensor0_is_async,

    Tensor const& input_tensor1_from_remote,
    ttnn::ccl::cmd::CclHostLowLevelCommandSequence &tensor1_command_sequence_out,
    bool in_tensor1_is_async,

    LineTopology const& topology_config,
    size_t num_workers,
    size_t dim,
    const CoreRangeSet &worker_core_range)
{
    auto const worker_tensor0_slices = generate_worker_tensor_slices(input_tensor0, topology_config, num_workers, dim);
    auto const worker_tensor1_slices = generate_worker_tensor_slices(input_tensor1_from_remote, topology_config, num_workers, dim);




}

operation::ProgramWithCallbacks reduce_scatter_async_on_instantiated_edm_fabric (
    Program &program,
    ttnn::ccl::EdmLineFabricOpInterface &fabric,
    Tensor& input_tensor,
    Tensor& input_tensor_from_remote,
    Tensor& local_output_tensor,
    std::optional<std::reference_wrapper<Tensor>> const &foreward_direction_remote_output_tensor,
    std::optional<std::reference_wrapper<Tensor>> const &backward_direction_remote_output_tensor,
    ttnn::operations::binary::BinaryOpType reduce_op,
    const uint32_t dim,
    const size_t num_links,
    ttnn::ccl::Topology topology
    ) {
    Device *device = input_tensor.device();

    auto const& topology_config = LineTopology(fabric.get_device_count(), fabric.get_index_of_device(input_tensor.device()));
    const size_t page_size = get_page_size(input_tensor);
    TT_FATAL(!foreward_direction_remote_output_tensor.has_value() && page_size == get_page_size(foreward_direction_remote_output_tensor.value()), "reduce scatter doesn't support page size mismatches between tensors. The input tensor and intermediate tensors mismatch with pages sizes of {} and {} respectively", page_size, get_page_size(foreward_direction_remote_output_tensor.value()));
    TT_FATAL(!backward_direction_remote_output_tensor.has_value() && page_size == get_page_size(backward_direction_remote_output_tensor.value()), "reduce scatter doesn't support page size mismatches between tensors. The input tensor and intermediate tensors mismatch with pages sizes of {} and {} respectively", page_size, get_page_size(backward_direction_remote_output_tensor.value()));
    TT_FATAL(page_size == get_page_size(input_tensor_from_remote), "reduce scatter doesn't support page size mismatches between tensors. The input tensor and input from remote tensor mismatch with pages sizes of {} and {} respectively", page_size, get_page_size(input_tensor_from_remote));
    TT_FATAL(page_size == get_page_size(local_output_tensor), "reduce scatter doesn't support page size mismatches between tensors. The output tensor and local output tensor mismatch with pages sizes of {} and {} respectively", page_size, get_page_size(local_output_tensor));

    //
    auto drain_sync_core = CoreCoord(4,4);
    std::optional<ttnn::ccl::SyncModeSpec> sync_details = ttnn::ccl::SyncModeSpec {
        1, // num_devices
        drain_sync_core,
        {CreateSemaphore(program, {drain_sync_core}, 0)},
        // {CreateGlobalSemaphore(input_tensor.device(), {drain_sync_core}, 0)},
        {topology_config.line_size() * num_links}
    };

    // Worker Cores:
    auto const& worker_core_range = select_worker_cores(topology, num_links);
    auto const& worker_cores = corerange_to_cores(worker_core_range, std::nullopt, true);

    size_t fabric_buffer_size_pages = fabric.get_edm_buffer_size_bytes() / get_page_size(input_tensor);

    auto cb_handles = create_worker_circular_buffers(
        program,
        worker_core_range,
        fabric_buffer_size_pages,
        // TODO: Move packet headers to side buffer and don't force it through
        page_size + sizeof(tt::fabric::PacketHeader));

    auto [reader_kernel_id, math_kernel_id, writer_kernel_id] = build_line_reduce_scatter_worker_ct(
        program,
        std::vector<const Tensor*>{&input_tensor, &input_tensor_from_remote},
        cb_handles,
        local_output_tensor,
        foreward_direction_remote_output_tensor.has_value() ? foreward_direction_remote_output_tensor.value() : backward_direction_remote_output_tensor.value(),
        worker_core_range,
        reduce_op);

    auto const local_input_tensor_worker_slices = split_tensor_slices_across_workers_page_aligned(topology_config.line_size(), num_links, input_tensor, dim);
    auto const local_output_tensor_worker_slices = split_tensor_slices_across_workers_page_aligned(topology_config.line_size(), num_links, local_output_tensor, dim);
    auto const remote_output_tensor_worker_slices = split_tensor_slices_across_workers_page_aligned(topology_config.line_size(), num_links, remote_output_tensor, dim);
    auto const input_from_remote_tensor_worker_slices = split_tensor_slices_across_workers_page_aligned(topology_config.line_size(), num_links, input_tensor_from_remote, dim);

    auto const [input_tensor_forward_direction_command_slices_per_worker, input_tensor_backward_direction_command_slices_per_worker] = split_worker_slices_by_direction(local_input_tensor_worker_slices, topology_config);
    auto const [from_remote_input_tensor_forward_direction_command_slices_per_worker, from_remote_input_tensor_backward_direction_command_slices_per_worker] = split_worker_slices_by_direction(input_from_remote_tensor_worker_slices, topology_config);
    auto const [local_output_tensor_forward_direction_command_slices_per_worker, local_output_tensor_backward_direction_command_slices_per_worker] = split_worker_slices_by_direction(local_output_tensor_worker_slices, topology_config);
    auto const [remote_output_tensor_forward_direction_command_slices_per_worker, remote_output_tensor_backward_direction_command_slices_per_worker] = split_worker_slices_by_direction(remote_output_tensor_worker_slices, topology_config);
    // TODO: Populate the command sequences for each reader/writer kernel
    TT_FATAL(worker_cores.size() % 2 == 0, "Internal error: Reduce scatter worker cores must be an even count for line topology");
    const size_t num_workers_per_direction = worker_cores.size() / 2;
    constexpr size_t distance_to_neighbour = 1;
    for (size_t i = 0; i < num_workers_per_direction; ++i) {
        // Reader kernel command setup
        auto const &forward_direction_core = worker_cores.at(i);
        auto const &backward_direction_core = worker_cores.at(i + num_workers_per_direction);
        std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& forward_fabric_connections = topology_config.is_last_device_in_line(ttnn::ccl::EdmLineFabricOpInterface::Direction::FORWARD) ? std::make_optional<ttnn::ccl::SenderWorkerAdapterSpec>(fabric.uniquely_connect_worker(device, ttnn::ccl::EdmLineFabricOpInterface::Direction::FORWARD)) : std::nullopt;
        std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& backward_fabric_connections = topology_config.is_last_device_in_line(ttnn::ccl::EdmLineFabricOpInterface::Direction::BACKWARD) ? std::make_optional<ttnn::ccl::SenderWorkerAdapterSpec>(fabric.uniquely_connect_worker(device, ttnn::ccl::EdmLineFabricOpInterface::Direction::BACKWARD)) : std::nullopt;
        auto const& local_input_reader_forward_commands_slices = input_tensor_forward_direction_command_slices_per_worker.at(i);
        auto const& local_input_reader_backward_commands_slices = input_tensor_backward_direction_command_slices_per_worker.at(i);
        auto const& from_remote_input_reader_forward_commands_slices = from_remote_input_tensor_forward_direction_command_slices_per_worker.at(i);
        auto const& from_remote_input_reader_backward_commands_slices = from_remote_input_tensor_backward_direction_command_slices_per_worker.at(i);

        // forward direction (reader)
        generate_multi_command_stream_kernel_rt_args(
            program,
            reader_kernel_id,
            {cb_handles.reader_to_writer_shortcut_cb, cb_handles.reader_to_math_operand0_cb, cb_handles.reader_to_math_operand1_cb},
            {&input_tensor, &input_tensor_from_remote},
            device,
            page_size,                // TODO: get from tensors
            {forward_direction_core},
            fabric_buffer_size_pages, // TODO: get from fabric
            std::vector<std::vector<ttnn::ccl::v2::TensorSlice>>{local_input_reader_forward_commands, from_remote_input_reader_forward_commands},
            ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_CB, // TODAY REQURED TO BE SAME - FUTURE - wrapped with above

            forward_fabric_connections,
            std::nullopt,
            std::nullopt, // edm_termination_infos -> we need to just make this a command that the op will execute
            ttnn::ccl::cmd::UnicastCommandDestArgs{distance_to_neighbour}
        );
        // backward direction (reader)
        generate_multi_command_stream_kernel_rt_args(
            program,
            reader_kernel_id,
            {cb_handles.reader_to_writer_shortcut_cb, cb_handles.reader_to_math_operand0_cb, cb_handles.reader_to_math_operand1_cb},
            {&input_tensor, &input_tensor_from_remote},
            device,
            page_size,                // TODO: get from tensors
            worker_cores[i + num_workers_per_direction],
            fabric_buffer_size_pages, // TODO: get from fabric
            {local_input_reader_backward_commands, from_remote_input_reader_backward_commands},
            ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_CB, // TODAY REQURED TO BE SAME - FUTURE - wrapped with above

            std::nullopt,
            backward_fabric_connections,
            std::nullopt, // edm_termination_infos -> we need to just make this a command that the op will execute

            ttnn::ccl::cmd::UnicastCommandDestArgs{distance_to_neighbour}
        );

        auto const& writer_forward_commands = local_output_tensor_forward_direction_commands.at(i);
        auto const& writer_backward_commands = local_output_tensor_backward_direction_commands.at(i);
        generate_multi_command_stream_kernel_rt_args(
            program,
            writer_kernel_id,
            {cb_handles.reader_to_writer_shortcut_cb, cb_handles},
            {&local_output_tensor, &foreward_direction_remote_output_tensor.value()},
            device,
            page_size,                // TODO: get from tensors
            worker_core_range,
            fabric_buffer_size_pages, // TODO: get from fabric
    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> const& command_tensor_slices,
    ttnn::ccl::cmd::CclCommandCode command_type, // TODAY REQURED TO BE SAME - FUTURE - wrapped with above
    std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& forward_fabric_connections,
    std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& backward_fabric_connections,
    std::optional<std::vector<ttnn::ccl::edm_termination_info_t>> const& edm_termination_infos,
    std::vector<ttnn::ccl::cmd::CclCommandDestArgs> const& dest_args
)

        // Writer kernel command setup
    }


    // Synchronous mode kernel invocation
    if (sync_details.has_value()) {
        ttnn::ccl::worker_detail::build_sync_kernels(device, program, sync_details.value(), true, fabric);
    }

    // Non persistent fabric mode kernel build
    fabric.build_kernels();

    auto override_runtime_arguments_callback =
        [topology_config, reader_kernel_id, writer_kernel_id, worker_cores](
        const void* operation,
        Program& program,
        const std::vector<Tensor>& input_tensors,
        const std::vector<std::optional<const Tensor>>& optional_input_tensors,
        const std::vector<Tensor>& output_tensors) {

            // TODO: DOUBLE CHECK ME

            const auto& input = input_tensors.at(0);
            const auto& output = output_tensors.at(0);
            auto &worker_reader_runtime_args_by_core = GetRuntimeArgs(program, reader_kernel_id);
            auto &worker_writer_runtime_args_by_core = GetRuntimeArgs(program, writer_kernel_id);
            for (uint32_t i = 0; i < worker_cores.size(); ++i) {
                auto core = worker_cores.at(i);
                auto& worker_receiver_runtime_args = worker_reader_runtime_args_by_core[core.x][core.y];
                worker_receiver_runtime_args.at(0) = input.buffer()->address();
                worker_receiver_runtime_args.at(1) = optional_input_tensors.at(0).value().buffer()->address();

                auto& worker_sender_runtime_args = worker_writer_runtime_args_by_core[core.x][core.y];
                worker_sender_runtime_args.at(0) = output.buffer()->address();
                worker_sender_runtime_args.at(1) = optional_input_tensors.at(1).value().buffer()->address();
            }


    };


    return {.program = std::move(program), .override_runtime_arguments_callback = override_runtime_arguments_callback};
}


// size_t resolve_num_links(std::optional<size_t> num_links_preferred, ttnn::ccl::EdmLineFabricOpInterface const& fabric) {
//     size_t num_links = fabric.get_num_links();
//     if (num_links_preferred.has_value()) {
//         if (num_links_preferred.value() > fabric.get_num_links()) {
//             log_warning(tt::LogOp, "In reduce_scatter_async, requested number of links of {}, which is greater than the number available of {}", num_links_preferred.value(), num_links);
//         } else {
//             num_links = num_links_preferred.value();
//         }
//     }
//     return num_links;
// }

operation::ProgramWithCallbacks build_reduce_scatter_async_program(
    const Tensor& input_tensor,
    const Tensor& input_tensor_from_remote,
    const Tensor& local_output_tensor,
    std::optional<std::reference_wrapper<Tensor>> const &foreward_direction_remote_output_tensor,
    std::optional<std::reference_wrapper<Tensor>> const &backward_direction_remote_output_tensor,
    ttnn::operations::binary::BinaryOpType reduce_op,
    const uint32_t dim,
    const uint32_t line_size,
    const uint32_t line_index,
    ttnn::ccl::Topology topology,
    std::optional<size_t> num_links_preferred) {

    auto program = tt::tt_metal::Program();

    Device *device = input_tensor.device();

    // We only build the local chip's part of the fabric
    std::optional<Device*> forward_device = std::nullopt;
    std::optional<Device*> backward_device = std::nullopt;
    auto line_fabric = ttnn::ccl::EdmLineFabricOpInterface (
        device,
        forward_device,
        backward_device,
        &program,
        num_links_preferred.value_or(line_size));

    // const auto num_links = resolve_num_links(num_links_preferred, line_fabric);

    return reduce_scatter_async_on_instantiated_edm_fabric(
        program,
        line_fabric,
        input_tensor,
        input_tensor_from_remote,
        local_output_tensor,
        foreward_direction_remote_output_tensor,
        backward_direction_remote_output_tensor,
        reduce_op,
        dim,
        line_fabric.get_num_links(),
        ttnn::ccl::Topology::Linear);

}

} // namespace ttnn::experimental::ccl::reduce_scatter_detail
