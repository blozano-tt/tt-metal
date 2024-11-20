// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0
///


#include <atomic>
#include <cstdint>
#include <limits>
#include <vector>
#include <ranges>
#include "ttnn/cpp/ttnn/operations/ccl/erisc_datamover_builder.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "tt_metal/host_api.hpp"
#include "ttnn/operation.hpp"

// For reduction op
#include "ttnn/cpp/ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/cpp/ttnn/operations/eltwise/binary/common/binary_op_types.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/uops/ccl_command.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
namespace ttnn::experimental::ccl::reduce_scatter_detail {

using ttnn::ccl::Shape4D;
using ttnn::ccl::cmd::CclCommandTensor;

// TODO: promote to header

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


operation::ProgramWithCallbacks reduce_scatter_async_and_instantiate_temporary_fabric () {
    ttnn::ccl::EdmLineFabricOpInterface(devices, program_ptrs, 1);
}

/*
 * Core range sets for line topology
 * BORROWED FROM REDUCE SCATTER but modified a fair bit
 * TODO: COMMONIZE
 */
static std::pair<CoreRangeSet, std::optional<CoreRangeSet>> select_worker_cores_for_line_topology(LineTopology const& topology_config, std::size_t num_links) {
    static constexpr std::size_t num_directions_per_line = 2;

    const std::size_t workers_per_direction = 1;
    if (!topology_config.is_at_end_of_line()) {
        log_trace(tt::LogOp, "Middle of line, all worker cores have the same set of kernels");
        return {
            CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_links * 2 - 1, 0))),
            std::nullopt};
    } else {
        auto const& lower_half_of_cores =
            CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_links - 1, 0)));
        auto const& upper_half_of_cores = CoreRangeSet(
            CoreRange(CoreCoord(num_links, 0), CoreCoord(2 * num_links - 1, 0)));

        if (topology_config.is_first_device_in_line(ttnn::ccl::EdmLineFabricOpInterface::Direction::FORWARD)) {
            log_trace(tt::LogOp, "Start of line, putting CCL send cores in lower half");
            return {upper_half_of_cores, lower_half_of_cores};
        } else {
            TT_ASSERT(topology_config.is_first_device_in_line(ttnn::ccl::EdmLineFabricOpInterface::Direction::BACKWARD));
            // Flip them for the other end because the send will be for the "second" core range set (conceptually, the other direction)
            // of the line flows in the second half of all workers, for each chip.
            log_trace(tt::LogOp, "End of line, putting CCL send cores in lower half");
            return {lower_half_of_cores, upper_half_of_cores};
        }
    }
}

/*
 * Returns 1 or 2 core range sets. Typically returns only one but in the case of a line reduce scatter where we are at the end of the line,
 * then we must split the core range in half (and return 2), one for each direction where half the cores will invoke the ccl::send kernel
 * to implement the start of the line and the others will invoke the typical reduce scatter worker kernels.
 * BORROWED FROM REDUCE SCATTER
 * TODO: COMMONIZE
 */
static std::pair<CoreRangeSet, std::optional<CoreRangeSet>> select_worker_cores(
    LineTopology const& topology_config, std::size_t num_links) {
    switch (topology_config.topology()) {
        case ttnn::ccl::Topology::Linear: {
            auto const& core_ranges = select_worker_cores_for_line_topology(topology_config, num_links);
            log_trace(tt::LogOp, "First core range");
            for (const auto &core : corerange_to_cores(core_ranges.first)) {
                log_trace(tt::LogOp, "\tx={},y={}", core.x, core.y);
            }
            if (core_ranges.second.has_value()) {
                log_trace(tt::LogOp, "second worker core list:");
                for (const auto &core : corerange_to_cores(core_ranges.second.value())) {
                    log_trace(tt::LogOp, "\tx={},y={}", core.x, core.y);
                }
            }
            return core_ranges;
        }

        case ttnn::ccl::Topology::Ring:
            return {
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(num_links * 2 - 1, 0))),
                std::nullopt};

        default: TT_ASSERT(false, "Unsupported topology"); return {CoreRangeSet(), std::nullopt};
    };
}


Shape4D<uint32_t> from_tensor_shape(ttnn::Shape const& shape) {
    constexpr size_t max_rank = 4;
    TT_FATAL(shape.size() <= max_rank, "Reduce scatter device code only supports tensors up to rank 4. Current tensor rank is {}. The host code calling the program factory must reduce the dimensionality", shape.size());

    Shape4D<uint32_t> shape4d = {1,1,1,1};
    size_t output_index = max_rank - 1;
    for (int i = shape.size() - 1; i >= 0; --i) {
        shape4d[output_index] = shape[i];
        output_index--;
    }
    return shape4d;
}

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
std::vector<CclCommandTensor> compute_page_aligned_slices(
    LineTopology const& topology, size_t num_workers, const Tensor& input_tensor, size_t split_dim) {
    std::vector<CclCommandTensor> tensor_slices;

    auto const& input_tensor_shape = input_tensor.get_shape();
    size_t const num_slices = topology.line_size();
    tensor_slices.reserve(num_slices);

    // split the input tensor, by shape, into pieces
    CclCommandTensor reference_tensor = {
        from_tensor_shape(input_tensor_shape), from_tensor_shape(input_tensor_shape), {0, 0, 0, 0}, {0, 0, 0, 0}, 0};
    auto to_cmd_tensor = [&reference_tensor, split_dim](std::pair<size_t, size_t> size_offset) {
        auto cmd_tensor = reference_tensor;
        cmd_tensor.tensor_slice_shape[split_dim] = size_offset.first;
        cmd_tensor.tensor_slice_offset[split_dim] = size_offset.second;
        return cmd_tensor;
    };

    // const size_t slice_dim_size = input_tensor_shape[split_dim];
    // const int64_t num_larger_slices_total = slice_dim_size % num_slices;
    // const bool evenly_divisible = num_larger_slices_total == 0;
    // const int64_t smaller_slice_size = slice_dim_size / num_slices;
    // const int64_t larger_slice_size = smaller_slice_size + !evenly_divisible;

    // auto compute_slice_dim_size =
    //     [larger_slice_size, smaller_slice_size, num_larger_slices_total](int64_t slice_index) {
    //         bool is_larger_slice = slice_index < num_larger_slices_total;
    //         return is_larger_slice ? larger_slice_size : smaller_slice_size;
    //     };

    // auto compute_slice_offset = [num_larger_slices_total, larger_slice_size, smaller_slice_size](int64_t slice_index) {
    //     int64_t num_larger_slices = std::min(slice_index, num_larger_slices_total);
    //     int64_t num_smaller_slices = std::min(slice_index - num_larger_slices, 0L);
    //     return num_larger_slices * larger_slice_size + (slice_index - num_larger_slices) * smaller_slice_size;
    // };

    // auto compute_slice_size_and_offset = [compute_slice_dim_size,
    //                                       compute_slice_offset](size_t slice_index) -> std::pair<size_t, size_t> {
    //     return {compute_slice_dim_size(slice_index), compute_slice_offset(slice_index)};
    // };

    auto tensor_slices_view = compute_evenly_split_sizes(input_tensor_shape[split_dim], num_slices) |
        // std::views::iota(0ul, num_slices) | std::views::transform([compute_slice_size_and_offset](size_t slice_index) {
        //     return compute_slice_size_and_offset(slice_index);
        // }) |
        std::views::transform([to_cmd_tensor](auto size_offset) { return to_cmd_tensor(size_offset); });

    std::ranges::copy(tensor_slices, std::back_inserter(tensor_slices));

    return tensor_slices;
}

//
// Assumed that the tensor_slice shape is in terms of pages, not elements
std::vector<CclCommandTensor> split_tensor_slice_amongs_workers_wrapped_page_aligned(CclCommandTensor const& tensor_slice, size_t num_workers) {
    std::vector<CclCommandTensor> worker_slices;
    worker_slices.reserve(num_workers);

    const size_t num_pages = tensor_slice.tensor_slice_shape.volume();

    auto to_cmd_tensor = [&tensor_slice](std::pair<size_t, size_t> size_offset) {
        auto cmd_tensor = tensor_slice;
        cmd_tensor.worker_pages_per_slice = size_offset.first;
        cmd_tensor.worker_start_offset_in_slice.x = size_offset.second;
        return cmd_tensor;
    };

    auto worker_slices_view =
        compute_evenly_split_sizes(num_pages, num_workers) |
        std::views::transform([to_cmd_tensor](auto size_offset) { return to_cmd_tensor(size_offset); });

    std::ranges::copy(worker_slices_view, std::back_inserter(worker_slices));

    return worker_slices;
}

// Outer vector = tensor slice, inner vector = worker slices
std::vector<std::vector<CclCommandTensor>> generate_worker_slices(
    LineTopology const& topology, size_t num_workers, const Tensor& input_tensor, size_t split_dim) {
    // not split up across workers yet
    auto tensor_slices = compute_page_aligned_slices(topology, num_workers, input_tensor, split_dim);

    auto worker_slices_view =
        tensor_slices | std::views::transform([num_workers](auto const& tensor_slice) {
            return split_tensor_slice_amongs_workers_wrapped_page_aligned(tensor_slice, num_workers);
        });
    auto worker_slices = std::vector<std::vector<CclCommandTensor>>();
    worker_slices.reserve(tensor_slices.size());
    std::ranges::copy(worker_slices_view, std::back_inserter(worker_slices));

    return worker_slices;
}

// Splits into forward and backward direction commands
std::tuple<std::vector<std::vector<CclCommandTensor>>, std::vector<std::vector<CclCommandTensor>>> split_commands_by_direction(
    std::vector<std::vector<CclCommandTensor>> const& worker_slices, LineTopology const& topology) {
    size_t const num_slices_forward = topology.line_size() - 1;
    size_t const num_slices_backward = topology.line_size() - num_slices_forward;


    std::vector<std::vector<CclCommandTensor>> forward_direction_commands;
    forward_direction_commands.reserve(num_slices_forward);
    std::vector<std::vector<CclCommandTensor>> backward_direction_commands;
    backward_direction_commands.reserve(num_slices_backward);

    // first num_slices_forward slices are forward, rest are backward
    std::ranges::copy(worker_slices.begin(), worker_slices.begin() + num_slices_forward, std::back_inserter(forward_direction_commands));
    std::ranges::copy(worker_slices.begin() + num_slices_forward, worker_slices.end(), std::back_inserter(backward_direction_commands));

    return {forward_direction_commands, backward_direction_commands};
}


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



operation::ProgramWithCallbacks reduce_scatter_async_on_instantiated_edm_fabric (
    Program &program,
    ttnn::ccl::EdmLineFabricOpInterface &line_fabric,
    const Tensor& input_tensor,
    const Tensor& output_tensor,
    ttnn::operations::binary::BinaryOpType reduce_op,
    const uint32_t scatter_split_dim,
    std::optional<size_t> num_links_preferred
    ) {

    ///////////////
    // SETUP STUFF
    if (num_links_preferred.has_value()) {
        if (num_links_preferred.value() > line_fabric.get_num_links()) {
            log_warning(tt::LogOp, "In reduce_scatter_async, requested number of links of {}, which is greater than the number available of {}", num_links_preferred.value(), num_links);
        }
    }
    const size_t num_links = std::min(line_fabric.get_num_links(), num_links_preferred.value_or(std::numeric_limits<size_t>::max()));

    auto const& topology = LineTopology(line_fabric.get_device_count(), line_fabric.get_index_of_device(input_tensor.device()));

    // Worker Cores:
    auto const& [worker_core_range, second_worker_core_range] = select_worker_cores(topology, num_links);
    auto const& worker_cores = corerange_to_cores(worker_core_range, std::nullopt, true);
    std::optional<std::vector<CoreCoord>> second_worker_cores_list;
    if (second_worker_core_range.has_value()) {
        second_worker_cores_list = corerange_to_cores(second_worker_core_range.value(), std::nullopt, true);
    }

    std::vector<Tensor> input_tensors = {input_tensor};
    std::vector<Tensor> output_tensors = {output_tensor};
    auto const& op_config = ttnn::ccl::CCLOpConfig(input_tensors, output_tensors, topology.topology());
    size_t pages_per_fabric_buffer = line_fabric.get_edm_buffer_size_bytes() / op_config.get_page_size();
    size_t cb_num_pages = pages_per_fabric_buffer * 4;
    auto const& [cb_src0_workers, cb_src1_workers, cb_dst0_sender_workers, cb_short_circuit_sender_workers, optional_cb_src0_workers_2, optional_cb_src1_workers_2, optional_cb_dst0_sender_workers_2, optional_cb_short_circuit_sender_workers_2] =
        ttnn::ccl::reduce_scatter_detail::create_worker_circular_buffers(
            input_tensor, op_config, worker_core_range, second_worker_core_range, cb_num_pages, program);
    ///////////////

    auto tensor_slicer = ttnn::ccl::RingReduceScatterWrappedTensorSlicer(
        input_tensor,
        output_tensor,
        scatter_split_dim,
        topology.line_index(), //ring_index,
        topology.line_size(), //ring_size,
        num_links, // num_workers_per_slicer,
        std::numeric_limits<uint32_t>::max(), //max_worker_slice_in_bytes,
        cb_num_pages / 2);

    TT_ASSERT(tensor_slicer.get_worker_slice_shapes().size() == line_fabric.get_device_count());

    allocate_intermediate_buffers(program, );

    auto [worker_receiver_kernel_id, worker_sender_kernel_id, worker_reduce_kernel_id, optional_line_start_ccl_send_kernel] = build_reduce_scatter_worker_ct(
        program,
        topology_config,
        op_config,
        worker_arg_builder,
        worker_core_range
        second_worker_core_range,
        reduce_op);

    auto const worker_slices = generate_worker_slices(topology, num_links, input_tensor, scatter_split_dim);

    auto [forward_direction_commands, backward_direction_commands] = split_commands_by_direction(worker_slices);



}

} // namespace ttnn::experimental::ccl::reduce_scatter_detail
