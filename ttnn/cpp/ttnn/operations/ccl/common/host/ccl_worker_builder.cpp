// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <iterator>

#include "hostdevcommon/kernel_structs.h"
#include "ttnn/cpp/ttnn/operations/ccl/common/types/ccl_types_args_emitters.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/common/uops/ccl_command.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/erisc_datamover_builder.hpp"

#include "ttnn/cpp/ttnn/operations/ccl/common/host/ccl_worker_builder.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/ccl_common.hpp"
#include "tt_metal/host_api.hpp"

namespace ttnn {
namespace ccl {
namespace worker_detail {

CCLWorkerArgBuilder::CCLWorkerArgBuilder (
    Device const* device,
    ttnn::ccl::CCLOpConfig const& op_config,
    ttnn::ccl::TensorPartition const& input_tensor_partition,
    ttnn::ccl::TensorPartition const& output_tensor_partition,
    std::size_t operating_dim):
    device(device),
    op_config(op_config),
    input_tensor_partition(input_tensor_partition),
    output_tensor_partition(output_tensor_partition),
    operating_dim(operating_dim) {
}

Shape4D<uint32_t> to_4d_shape(Shape4D<uint32_t> const& shape) {
    return shape;
}
Shape4D<uint32_t> to_4d_offset(Shape4D<uint32_t> const& offset) {
    return offset;
}
size_t get_volume(Shape4D<uint32_t> const& shape) {
    return shape.volume();
}

Shape4D<uint32_t> to_4d_shape(tt_xy_pair const& shape) {
    return Shape4D<uint32_t>(1, 1, shape.y, shape.x);
}
Shape4D<uint32_t> to_4d_offset(tt_xy_pair const& offset) {
    return Shape4D<uint32_t>(0, 0, offset.y, offset.x);
}
size_t get_volume(tt_xy_pair const& shape) {
    return shape.x * shape.y;
}



template <typename TensorSliceType>
void generate_ccl_slice_sequence_commands_impl(
    std::vector<TensorSliceType> const& slices,
    ttnn::ccl::cmd::CclCommandCode command_type,
    std::vector<uint32_t>& args_out,
    ttnn::ccl::cmd::CclCommandDestArgs const& dest_args) {
    for (std::size_t i = 0; i < slices.size(); i++) {
        auto const& slice = slices[i];
        // Copy the header
        if (i == 0) {
            const std::size_t args_index_old = args_out.size();
            // push back Command Header
            args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandHeader::to_uint32(
                ttnn::ccl::cmd::CclCommandHeader{command_type, dest_args, 1})));

            // push back arg 0 header
            args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandArgCode::SET_FULL_TENSOR_SLICE_SPEC_IN_PAGES));
            auto const& ccl_command_tensor = ttnn::ccl::cmd::CclCommandTensor{
                to_4d_shape(slice.tensor_shape),
                to_4d_shape(slice.tensor_slice_shape),
                to_4d_offset(slice.tensor_slice_offset),
                to_4d_offset(slice.worker_slice_offset),
                get_volume(slice.worker_slice_shape)};
            const auto num_words_for_args = ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_FULL_TENSOR_SLICE_SPEC_IN_PAGES>::size_in_words();
            log_trace(tt::LogOp, "Emitting {} args for full tensor slice command", num_words_for_args);
            args_out.resize(args_out.size() + num_words_for_args);
            // push_back arg 0 payload
            ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_FULL_TENSOR_SLICE_SPEC_IN_PAGES>::
                pack_to(
                    &args_out[args_out.size() - num_words_for_args],
                    ccl_command_tensor
                    );
            const std::size_t args_index_new = args_out.size();

            TT_ASSERT(i < slices.size(), "Internal Error");
            std::stringstream ss; ss << "ccl_send command " << std::to_string(i) << " has " << args_index_new - args_index_old << " args:\n";
            for (std::size_t j = args_index_old; j < args_index_new; j++) {
                ss << "\targ " << j << ":" << args_out[j] << "\n";
            }
            log_trace(tt::LogOp, "{}", ss.str());
            // We can reused cached values for the first slice
        } else {
            auto const& last_slice = slices[i - 1];
            const std::size_t args_index_old = args_out.size();
            auto header_index = args_out.size();
            args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandHeader::to_uint32(
                ttnn::ccl::cmd::CclCommandHeader{command_type, dest_args, 1})));
            std::size_t num_args = 0;

            // tensor shape
            if (last_slice.tensor_shape != slice.tensor_shape) {
                args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SHAPE_IN_PAGES));
                auto num_words_for_args = ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SHAPE_IN_PAGES>::size_in_words();
                log_trace(tt::LogOp, "Emitting {} args for tensor_shape field", num_words_for_args);
                args_out.resize(args_out.size() + num_words_for_args);
                ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SHAPE_IN_PAGES>::pack_to(
                    &args_out[args_out.size() - num_words_for_args],
                    to_4d_shape(slice.tensor_shape)
                );
                for (std::size_t j = args_out.size() - num_words_for_args; j < args_out.size(); j++) {
                    log_trace(tt::LogOp, "\t{}", args_out[j]);
                }

                num_args++;
            }

            // tensor slice shape
            if (last_slice.tensor_slice_shape != slice.tensor_slice_shape) {
                args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SLICE_SHAPE_IN_PAGES));
                auto num_words_for_args = ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SLICE_SHAPE_IN_PAGES>::size_in_words();
                log_trace(tt::LogOp, "Emitting {} args for tensor_slice_shape field", num_words_for_args);
                args_out.resize(args_out.size() + num_words_for_args);
                ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SLICE_SHAPE_IN_PAGES>::pack_to(
                    &args_out[args_out.size() - num_words_for_args],
                    to_4d_shape(slice.tensor_slice_shape)
                );
                for (std::size_t i = args_out.size() - num_words_for_args; i < args_out.size(); i++) {
                    log_trace(tt::LogOp, "\t{}", args_out[i]);
                }

                num_args++;
            }

            // tensor slice offset
            if (last_slice.tensor_slice_offset != slice.tensor_slice_offset) {
                args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SLICE_OFFSET_IN_PAGES));
                auto num_words_for_args = ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SLICE_OFFSET_IN_PAGES>::size_in_words();
                log_trace(tt::LogOp, "Emitting {} args for tensor_slice_offset field", num_words_for_args);
                args_out.resize(args_out.size() + num_words_for_args);
                ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_TENSOR_SLICE_OFFSET_IN_PAGES>::pack_to(
                    &args_out[args_out.size() - num_words_for_args],
                    to_4d_offset(slice.tensor_slice_offset)
                );
                for (std::size_t j = args_out.size() - num_words_for_args; j < args_out.size(); j++) {
                    log_trace(tt::LogOp, "\t{}", args_out[j]);
                }

                num_args++;
            }

            // worker slice offset
            if (last_slice.worker_slice_offset != slice.worker_slice_offset) {
                args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandArgCode::SET_WORKER_START_OFFSET_IN_SLICE_IN_PAGES));
                auto num_words_for_args = ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_WORKER_START_OFFSET_IN_SLICE_IN_PAGES>::size_in_words();
                log_trace(tt::LogOp, "Emitting {} args for worker_slice_offset field", num_words_for_args);
                args_out.resize(args_out.size() + num_words_for_args);
                ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_WORKER_START_OFFSET_IN_SLICE_IN_PAGES>::pack_to(
                    &args_out[args_out.size() - num_words_for_args],
                    to_4d_offset(slice.worker_slice_offset)
                );

                for (std::size_t j = args_out.size() - num_words_for_args; j < args_out.size(); j++) {
                    log_trace(tt::LogOp, "\t{}", args_out[j]);
                }
                num_args++;
            }

            // worker_pages_per_slice
            if (last_slice.worker_slice_shape != slice.worker_slice_shape) {
                args_out.push_back(static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandArgCode::SET_WORKER_PAGES_PER_SLICE));
                auto num_words_for_args = ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_WORKER_PAGES_PER_SLICE>::size_in_words();
                log_trace(tt::LogOp, "Emitting {} args for worker_pages_per_slice field", num_words_for_args);
                args_out.resize(args_out.size() + num_words_for_args);
                ttnn::ccl::cmd::CclCommandArg<ttnn::ccl::cmd::CclCommandArgCode::SET_WORKER_PAGES_PER_SLICE>::pack_to(
                    &args_out[args_out.size() - num_words_for_args],
                    get_volume(slice.worker_slice_shape)
                );
                for (std::size_t j = args_out.size() - num_words_for_args; j < args_out.size(); j++) {
                    log_trace(tt::LogOp, "\t{}", args_out[j]);
                }

                num_args++;
            }

            args_out[header_index] = static_cast<uint32_t>(ttnn::ccl::cmd::CclCommandHeader::to_uint32(
                ttnn::ccl::cmd::CclCommandHeader{command_type, dest_args, 1}));

            std::size_t args_index_new = args_out.size();
            std::stringstream ss; ss << "ccl_send command " << i << " has " << args_index_new - args_index_old << " args:\n";
            for (std::size_t j = args_index_old; j < args_index_new; j++) {
                ss << "\targ " << j << ":" << args_out[j] << "\n";
            }
            log_trace(tt::LogOp, "{}", ss.str());
        }
    }
}


void generate_ccl_slice_sequence_commands(std::vector<TensorSlice> const& slices, ttnn::ccl::cmd::CclCommandCode command_type, std::vector<uint32_t>& args_out) {
    generate_ccl_slice_sequence_commands_impl(slices, command_type, args_out, ttnn::ccl::cmd::LocalOnlyCommandDestArgs{});
}
void generate_ccl_slice_sequence_commands(std::vector<v2::TensorSlice> const& slices, ttnn::ccl::cmd::CclCommandCode command_type, std::vector<uint32_t>& args_out, ttnn::ccl::cmd::CclCommandDestArgs const& dest_args) {
    generate_ccl_slice_sequence_commands_impl(slices, command_type, args_out, dest_args);
}

void emit_ccl_send_slice_sequence_commands(std::vector<TensorSlice> const& slices, std::vector<uint32_t>& args_out) {
    generate_ccl_slice_sequence_commands(slices, ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_EDM, args_out);
}
void generate_ccl_read_to_cb_slice_sequence_commands(std::vector<v2::TensorSlice> const& slices, std::vector<uint32_t>& args_out, ttnn::ccl::cmd::CclCommandDestArgs const& dest_args) {
    generate_ccl_slice_sequence_commands(slices, ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_CB, args_out, dest_args);
}
void generate_ccl_cb_to_tensor_slice_sequence_commands(std::vector<v2::TensorSlice> const& slices, std::vector<uint32_t>& args_out, ttnn::ccl::cmd::CclCommandDestArgs const& dest_args) {
    generate_ccl_slice_sequence_commands(slices, ttnn::ccl::cmd::CclCommandCode::STREAM_CB_TO_TENSOR, args_out, dest_args);
}




KernelHandle generate_multi_command_stream_kernel_ct_args(
    Program& program,
    std::vector<size_t> const& cb_indices, // TODO: move to RT arg
    std::vector<const Tensor*> const& tensors,
    CoreRangeSet const& worker_core_range,
    DataMovementConfig datamovement_kernel_config
) {
    if (tensors[0]->is_sharded()) {
        datamovement_kernel_config.defines["TENSOR0_SHARDED_MEM_LAYOUT"] = "1";
    }
    if (tensors.size() > 1 && tensors[1]->is_sharded()) {
        datamovement_kernel_config.defines["TENSOR1_SHARDED_MEM_LAYOUT"] = "1";
    }
    if (tensors.size() == 1) {
        // single input so we need to disable the second one
        datamovement_kernel_config.defines["SINGLE_INPUT_MODE"] = "1";
    }

    { // CT ARGS
        std::vector<uint32_t> ct_args;
        for (size_t i = 0; i < tensors.size(); i++) {
            std::ranges::copy(
                std::array<uint32_t, 4>{static_cast<uint32_t>(
                     tensors[i]->buffer()->buffer_layout()),  // TODO: refactor out to generate_tensor_ct_args
                 static_cast<uint32_t>(tensors[i]->buffer()->buffer_type()),
                 static_cast<uint32_t>(tensors[i]->layout()),
                 static_cast<uint32_t>(cb_indices[i])},
                std::back_inserter(ct_args));
        }
        for (size_t i = 0; i < tensors.size(); i++) {
            std::ranges::copy(ttnn::ccl::emit_address_generator_compile_time_args(*tensors[i]), std::back_inserter(ct_args));
        }

        datamovement_kernel_config.compile_args = ct_args;
        log_trace(tt::LogTest, "\tSenderReader CT Args");
        for (size_t i = 0; i < ct_args.size(); i++) {
            auto const& arg = ct_args[i];
            log_trace(tt::LogTest, "\t\t{}: {}", i, arg);
        }
    }
    auto sender_worker_reader_kernel = tt::tt_metal::CreateKernel(
        program,
        "ttnn/cpp/ttnn/operations/ccl/common/kernels/ccl_send_reader_two_input.cpp",
        worker_core_range,
        datamovement_kernel_config);

    return sender_worker_reader_kernel;
}

void generate_rt_args_from_low_level_host_ccl_commands(std::vector<ttnn::ccl::cmd::CclCommandArgs> const& commands, std::vector<uint32_t>& rt_args_out) {
    // for (auto const& command : commands) {

}


void generate_multi_command_stream_kernel_rt_args(
    Program& program,
    KernelHandle kernel_id,
    std::vector<size_t> const& cb_ids,
    std::vector<const Tensor*> const& tensors,
    Device* device,
    uint32_t page_size,                // TODO: get from tensors
    CoreRangeSet const& worker_core_range,
    uint32_t num_pages_per_edm_buffer, // TODO: get from fabric
    std::vector<std::vector<ttnn::ccl::v2::TensorSlice>> const& command_tensor_slices,
    ttnn::ccl::cmd::CclCommandCode command_type, // TODAY REQURED TO BE SAME - FUTURE - wrapped with above
    std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& forward_fabric_connections,
    std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& backward_fabric_connections,
    std::optional<std::vector<ttnn::ccl::edm_termination_info_t>> const& edm_termination_infos,
    std::vector<ttnn::ccl::cmd::CclCommandDestArgs> const& dest_args
) {
    for (size_t i = 0; i < tensors.size(); i++) {
        TT_FATAL(tensors[i] != nullptr, "Tensor at index {} is nullptr", i);
    }

    TT_FATAL(tensors.size() > 0 && tensors.size() <= 2, "Size mismatch between tensors and cb_ids");
    TT_FATAL(cb_ids.size() == tensors.size(), "Size mismatch between cb_ids and tensors");
    TT_FATAL(command_tensor_slices.size() == tensors.size(), "Size mismatch between command_tensor_slices and tensors");
    TT_FATAL(dest_args.size() == tensors.size(), "Size mismatch between dest_args and tensors");
    // RT ARGS
    const size_t num_command_streams = tensors.size();
    auto command_stream_start_arg_indices = std::vector<size_t>(num_command_streams, 0);
    std::vector<uint32_t> rt_args;
    rt_args.reserve(100);
    for (size_t i = 0; i < num_command_streams; i++) {
        rt_args.push_back(tensors[i]->buffer()->address());
    }
    for (size_t i = 0; i < num_command_streams; i++) {
        rt_args.push_back(command_tensor_slices[i].size()); // input_tensor_0_read_command_slices
        command_stream_start_arg_indices[i] = rt_args.size();
        rt_args.push_back(0); // in0_command_start_offset
    }
    rt_args.push_back(num_pages_per_edm_buffer);
    for (size_t i = 0; i < num_command_streams; i++) {
        rt_args.push_back(page_size); // in0
    }

    for (size_t i = 0; i < num_command_streams; i++) {
        std::ranges::copy(ttnn::ccl::emit_address_generator_runtime_args(device, *tensors[i]), std::back_inserter(rt_args));
    }

    // TODO: Handle teardown signalling
    rt_args.push_back(forward_fabric_connections.has_value());
    if (forward_fabric_connections.has_value()) {
        auto sender_worker_flow_control_semaphore_id = CreateSemaphore(program, worker_core_range, 0);
        auto sender_worker_buffer_index_semaphore_id = CreateSemaphore(program, worker_core_range, 0);
        append_worker_to_fabric_edm_sender_rt_args(forward_fabric_connections.value(), sender_worker_flow_control_semaphore_id, sender_worker_buffer_index_semaphore_id, rt_args);
    }
    rt_args.push_back(backward_fabric_connections.has_value());
    if (backward_fabric_connections.has_value()) {
        auto sender_worker_flow_control_semaphore_id = CreateSemaphore(program, worker_core_range, 0);
        auto sender_worker_buffer_index_semaphore_id = CreateSemaphore(program, worker_core_range, 0);
        append_worker_to_fabric_edm_sender_rt_args(backward_fabric_connections.value(), sender_worker_flow_control_semaphore_id, sender_worker_buffer_index_semaphore_id, rt_args);
    }
    size_t fabric_teardown_arg_idx = 0;
    if (edm_termination_infos.has_value()) {
        fabric_teardown_arg_idx = rt_args.size();
        rt_args.push_back(0);
    }

    switch (command_type) {
        case ttnn::ccl::cmd::CclCommandCode::STREAM_TENSOR_TO_CB:
            for (size_t i = 0; i < num_command_streams; i++) {
                rt_args[command_stream_start_arg_indices[i]] = rt_args.size();
                ttnn::ccl::worker_detail::generate_ccl_read_to_cb_slice_sequence_commands(command_tensor_slices[i], rt_args, dest_args[i]);
            }
        break;
        case ttnn::ccl::cmd::CclCommandCode::STREAM_CB_TO_TENSOR:
            for (size_t i = 0; i < num_command_streams; i++) {
                rt_args[command_stream_start_arg_indices[i]] = rt_args.size();
                ttnn::ccl::worker_detail::generate_ccl_cb_to_tensor_slice_sequence_commands(command_tensor_slices[i], rt_args, dest_args[i]);
            }
        break;

        case ttnn::ccl::cmd::CclCommandCode::STREAM_EDM_TO_TENSOR:
        case ttnn::ccl::cmd::CclCommandCode::INVALID:
        default:
            TT_ASSERT(false);
    };

    if (edm_termination_infos.has_value()) {
        rt_args[fabric_teardown_arg_idx] = rt_args.size();
        get_runtime_args_for_edm_termination_infos(edm_termination_infos.value(), rt_args);
    }

    log_trace(tt::LogTest, "\tMulti-input command processor RT Args");
    for (size_t i = 0; i < rt_args.size(); i++) {
        auto const& arg = rt_args[i];
        log_trace(tt::LogTest, "\t\t{}: {}", i, arg);
    }
    tt::tt_metal::SetRuntimeArgs(program, kernel_id, worker_core_range, rt_args);

}

std::vector<uint32_t> CCLWorkerArgBuilder::generate_sender_reader_kernel_rt_args(
    ttnn::ccl::InterleavedTensorWorkerSlice worker_slice,
    std::size_t operating_dim,
    uint32_t num_pages_per_packet,
    uint32_t worker_slice_index) const
{
    const std::size_t num_commands_expected = this->input_tensor_partition.partition_size;

    auto const& tensor_shape = worker_slice.tensor_shape;
    auto const& tensor_slice_shape = worker_slice.tensor_slice_shape;

    auto num_slices = input_tensor_partition.partition_size;
    auto start_slice_index = input_tensor_partition.partition_index;
    std::int64_t end_slice_index_exclusive = input_tensor_partition.partition_index + 1;

    log_trace(tt::LogOp, "ccl_send_writer start_slice_index = {}", start_slice_index);
    log_trace(tt::LogOp, "ccl_send_writer end_slice_index_exclusive = {}", end_slice_index_exclusive);

    // Add the command args
    auto const& slices = generate_slice_sequence_on_dim_v2(
        tensor_shape,
        worker_slice.worker_slice_shape,
        worker_slice.worker_slice_offset,
        operating_dim,
        num_slices,
        start_slice_index,
        end_slice_index_exclusive,
        worker_slice_index
    );
    TT_ASSERT(num_commands_expected == slices.size());

    // If we are on device zero, we send n-1 chunks in ascending order
    auto &input_tensor = this->op_config.get_input_tensor(0);
    TT_ASSERT(input_tensor.get_legacy_shape().size() == 4, "Only 4D tensors are supported for ccl");
    ttnn::ccl::Shape4D<uint32_t> input_tensor_shape = {input_tensor.get_legacy_shape()[0], input_tensor.get_legacy_shape()[1],input_tensor.get_legacy_shape()[2],input_tensor.get_legacy_shape()[3]};

    std::vector<uint32_t> args = {
        static_cast<uint32_t>(input_tensor.buffer()->address()),
        static_cast<uint32_t>(slices.size()),
        num_pages_per_packet,
        this->op_config.get_page_size()
    };
    std::size_t logged_arg_idx = 0;
    log_trace(tt::LogOp, "ccl_send_reader arg[{}]: buffer_address = {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send_reader arg[{}]: num_commands = {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send_reader arg[{}]: pages_per_packet {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send_reader arg[{}]: page_size {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;

    auto const& addr_gen_rt_args = ttnn::ccl::emit_address_generator_runtime_args(this->device, input_tensor);
    std::ranges::copy(addr_gen_rt_args, std::back_inserter(args));
    for (auto const& arg : addr_gen_rt_args) {
        log_trace(tt::LogOp, "ccl_send_reader arg[{}]: addr_gen_rt_args[] {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    }

    log_trace(tt::LogOp, "ccl_send_reader Generating {} ccl send commands", slices.size());
    emit_ccl_send_slice_sequence_commands(slices, args);

    log_trace(tt::LogOp, "ccl_send_reader Sender Worker has {} RT Args: {}", args.size(), args);

    return args;
}

std::vector<uint32_t> CCLWorkerArgBuilder::generate_sender_writer_kernel_rt_args(
    std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& forward_fabric_connection,
    const size_t sender_worker_forward_flow_control_semaphore_id,
    const size_t sender_worker_forward_buffer_index_semaphore_id,
    std::optional<ttnn::ccl::SenderWorkerAdapterSpec> const& backward_fabric_connection,
    const size_t sender_worker_backward_flow_control_semaphore_id,
    const size_t sender_worker_backward_buffer_index_semaphore_id,
    const size_t forward_direction_distance_to_end_of_line,
    const size_t backward_direction_distance_to_end_of_line,
    ttnn::ccl::InterleavedTensorWorkerSlice worker_slice,
    std::size_t operating_dim,
    uint32_t num_pages_per_packet,
    uint32_t worker_slice_index,
    std::optional<ttnn::ccl::SyncModeSpec> sync_details) const
{
    const std::size_t num_commands_expected = this->output_tensor_partition.partition_size - 1;

    auto const& tensor_shape = worker_slice.tensor_shape;
    auto const& tensor_slice_shape = worker_slice.tensor_slice_shape;

    auto num_slices = output_tensor_partition.partition_size;
    auto start_slice_index = output_tensor_partition.partition_index;
    std::int64_t end_slice_index_exclusive = output_tensor_partition.partition_index + 1;

    log_trace(tt::LogOp, "ccl_send_writer start_slice_index = {}", start_slice_index);
    log_trace(tt::LogOp, "ccl_send_writer end_slice_index_exclusive = {}", end_slice_index_exclusive);

    // Add the command args
    auto const& slices = generate_slice_sequence_on_dim_v2(
        tensor_shape,
        worker_slice.worker_slice_shape,
        worker_slice.worker_slice_offset,
        operating_dim,
        num_slices,
        start_slice_index,
        end_slice_index_exclusive,
        worker_slice_index
    );
    TT_ASSERT(num_commands_expected == slices.size());

    // If we are on device zero, we send n-1 chunks in ascending order
    auto &output_tensor = this->op_config.get_output_tensor(0);
    TT_ASSERT(output_tensor.get_legacy_shape().size() == 4, "Only 4D tensors are supported for ccl");
    ttnn::ccl::Shape4D<uint32_t> output_tensor_shape = {output_tensor.get_legacy_shape()[0], output_tensor.get_legacy_shape()[1],output_tensor.get_legacy_shape()[2],output_tensor.get_legacy_shape()[3]};

    std::vector<uint32_t> args = {
        static_cast<uint32_t>(output_tensor.buffer()->address()),
        static_cast<uint32_t>(slices.size()),
        num_pages_per_packet,
        this->op_config.get_page_size(),
        forward_direction_distance_to_end_of_line,
        backward_direction_distance_to_end_of_line
    };
    std::size_t logged_arg_idx = 0;
    log_trace(tt::LogOp, "ccl_send_writer arg[{}]: buffer_address = {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send_writer arg[{}]: num_commands = {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send_writer arg[{}]: pages_per_packet {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    log_trace(tt::LogOp, "ccl_send_writer arg[{}]: page_size {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    args.push_back(forward_fabric_connection.has_value() ? 1 : 0);
    if (forward_fabric_connection.has_value()) {
        TT_FATAL(forward_direction_distance_to_end_of_line > 0, "Forward direction distance to end of line must be greater than 0");
        log_info(tt::LogOp, "ccl_send_writer has forward fabric connection");
        log_info(tt::LogOp, "\tedm_noc_x: {}", forward_fabric_connection.value().edm_noc_x);
        log_info(tt::LogOp, "\tedm_noc_y: {}", forward_fabric_connection.value().edm_noc_y);
        log_info(tt::LogOp, "\tedm_buffer_base_addr: {}", forward_fabric_connection.value().edm_buffer_base_addr);
        log_info(tt::LogOp, "\tnum_buffers_per_channel: {}", forward_fabric_connection.value().num_buffers_per_channel);
        log_info(tt::LogOp, "\tedm_l1_sem_addr: {}", forward_fabric_connection.value().edm_l1_sem_addr);
        log_info(tt::LogOp, "\tedm_connection_handshake_addr: {}", forward_fabric_connection.value().edm_connection_handshake_addr);
        log_info(tt::LogOp, "\tedm_worker_location_info_addr: {}", forward_fabric_connection.value().edm_worker_location_info_addr);
        log_info(tt::LogOp, "\tbuffer_size_bytes: {}", forward_fabric_connection.value().buffer_size_bytes);
        log_info(tt::LogOp, "\tbuffer_index_semaphore_id: {}", forward_fabric_connection.value().buffer_index_semaphore_id);
        ttnn::ccl::append_worker_to_fabric_edm_sender_rt_args(forward_fabric_connection.value(), sender_worker_forward_flow_control_semaphore_id, sender_worker_forward_buffer_index_semaphore_id, args);
        logged_arg_idx = ttnn::ccl::log_worker_to_fabric_edm_sender_rt_args(args, logged_arg_idx);
    }
    args.push_back(backward_fabric_connection.has_value() ? 1 : 0);
    if (backward_fabric_connection.has_value()) {
        TT_FATAL(backward_direction_distance_to_end_of_line > 0, "Backward direction distance to end of line must be greater than 0");
        log_info(tt::LogOp, "ccl_send_writer has backward fabric connection");
        log_info(tt::LogOp, "\tedm_noc_x: {}", backward_fabric_connection.value().edm_noc_x);
        log_info(tt::LogOp, "\tedm_noc_y: {}", backward_fabric_connection.value().edm_noc_y);
        log_info(tt::LogOp, "\tedm_buffer_base_addr: {}", backward_fabric_connection.value().edm_buffer_base_addr);
        log_info(tt::LogOp, "\tnum_buffers_per_channel: {}", backward_fabric_connection.value().num_buffers_per_channel);
        log_info(tt::LogOp, "\tedm_l1_sem_addr: {}", backward_fabric_connection.value().edm_l1_sem_addr);
        log_info(tt::LogOp, "\tedm_connection_handshake_addr: {}", backward_fabric_connection.value().edm_connection_handshake_addr);
        log_info(tt::LogOp, "\tedm_worker_location_info_addr: {}", backward_fabric_connection.value().edm_worker_location_info_addr);
        log_info(tt::LogOp, "\tbuffer_size_bytes: {}", backward_fabric_connection.value().buffer_size_bytes);
        log_info(tt::LogOp, "\tbuffer_index_semaphore_id: {}", backward_fabric_connection.value().buffer_index_semaphore_id);
        ttnn::ccl::append_worker_to_fabric_edm_sender_rt_args(backward_fabric_connection.value(), sender_worker_backward_flow_control_semaphore_id, sender_worker_backward_buffer_index_semaphore_id, args);
        logged_arg_idx = ttnn::ccl::log_worker_to_fabric_edm_sender_rt_args(args, logged_arg_idx);
    }

    args.push_back(sync_details.has_value() ? 1 : 0);
    if (sync_details.has_value()) {
        args.push_back(sync_details.value().num_signals);
        for (size_t i = 0; i < sync_details.value().num_signals; ++i) {
            auto const noc_coord = this->device->physical_core_from_logical_core(sync_details.value().core, CoreType::WORKER);
            log_info(tt::LogOp, "ccl_send_writer on device {} adding sync signal dest to (y={},x={},id={})", this->device->id(), noc_coord.y, noc_coord.x, sync_details.value().sem_ids[i]);
            args.push_back(sync_details.value().sem_ids[i]);
            args.push_back(noc_coord.x);
            args.push_back(noc_coord.y);
        }
    }

    auto const& addr_gen_rt_args = ttnn::ccl::emit_address_generator_runtime_args(this->device, output_tensor);
    std::ranges::copy(addr_gen_rt_args, std::back_inserter(args));
    for (auto const& arg : addr_gen_rt_args) {
        log_trace(tt::LogOp, "ccl_send_writer arg[{}]: addr_gen_rt_args[] {}", logged_arg_idx, args[logged_arg_idx]);logged_arg_idx++;
    }

    log_info(tt::LogOp, "ccl_send_writer Generating {} ccl send commands", slices.size());
    emit_ccl_send_slice_sequence_commands(slices, args);

    log_info(tt::LogOp, "ccl_send_writer Sender Worker has {} RT Args: {}", args.size(), args);

    return args;
}

std::vector<uint32_t> CCLWorkerArgBuilder::generate_sender_reader_kernel_ct_args() const
{
    auto const& input_tensor = this->op_config.get_input_tensor(0);
    std::vector<uint32_t> args = {
        static_cast<uint32_t>(input_tensor.memory_config().memory_layout), // tensor memory layout
        static_cast<uint32_t>(input_tensor.buffer()->buffer_type()), // buffer type
        static_cast<uint32_t>(input_tensor.layout()), // page layout
        static_cast<uint32_t>(tt::CB::c_in0) // cb_id
    };

    auto const& addr_gen_rt_args = ttnn::ccl::emit_address_generator_compile_time_args(input_tensor);
    std::ranges::copy(addr_gen_rt_args, std::back_inserter(args));

    return args;
}

std::vector<uint32_t> CCLWorkerArgBuilder::generate_sender_writer_kernel_ct_args() const
{
    auto const& output_tensor = this->op_config.get_output_tensor(0);
    std::vector<uint32_t> args = {
        static_cast<uint32_t>(output_tensor.memory_config().memory_layout), // tensor memory layout
        static_cast<uint32_t>(output_tensor.buffer()->buffer_type()), // buffer type
        static_cast<uint32_t>(output_tensor.layout()), // page layout
        static_cast<uint32_t>(tt::CB::c_in0) // cb_id
    };

    auto const& addr_gen_rt_args = ttnn::ccl::emit_address_generator_compile_time_args(output_tensor);
    std::ranges::copy(addr_gen_rt_args, std::back_inserter(args));

    return args;
}

} // namespace worker_detail
} // namespace ccl
} // namespace ttnn
