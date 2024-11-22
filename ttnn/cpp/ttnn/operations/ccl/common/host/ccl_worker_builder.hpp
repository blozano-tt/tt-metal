// SPDX-FileCopyrightText: © 2024 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/ccl/ccl_host_datastructures.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/uops/ccl_command.hpp"

#include <cstdint>
#include <optional>

namespace tt {
namespace tt_metal {
inline namespace v0 {

// Forward declarations
class Device;

}  // namespace v0
}  // namespace tt_metal
}  // namespace tt

namespace ttnn {
namespace ccl {
class WorkerEdmInterfaceArgs;
class SenderWorkerAdapterSpec;

namespace worker_detail {

Shape4D<uint32_t> to_4d_shape(Shape4D<uint32_t> const& shape);
Shape4D<uint32_t> to_4d_offset(Shape4D<uint32_t> const& offset);
size_t get_volume(Shape4D<uint32_t> const& shape);

Shape4D<uint32_t> to_4d_shape(tt_xy_pair const& shape);
Shape4D<uint32_t> to_4d_offset(tt_xy_pair const& offset);
size_t get_volume(tt_xy_pair const& shape);

void generate_ccl_slice_sequence_commands(std::vector<TensorSlice> const& slices, ttnn::ccl::cmd::CclCommandCode command_type, std::vector<uint32_t>& args_out);
void generate_ccl_slice_sequence_commands(std::vector<v2::TensorSlice> const& slices, ttnn::ccl::cmd::CclCommandCode command_type, std::vector<uint32_t>& args_out, ttnn::ccl::cmd::CclCommandDestArgs const& dest_args);
void emit_ccl_send_slice_sequence_commands(std::vector<v1::TensorSlice> const& slices, std::vector<uint32_t>& args_out);
void generate_ccl_read_to_cb_slice_sequence_commands(std::vector<v2::TensorSlice> const& slices, std::vector<uint32_t>& args_out, ttnn::ccl::cmd::CclCommandDestArgs const& dest_args);
void generate_ccl_cb_to_tensor_slice_sequence_commands(std::vector<v2::TensorSlice> const& slices, std::vector<uint32_t>& args_out, ttnn::ccl::cmd::CclCommandDestArgs const& dest_args);

struct CCLWorkerArgBuilder {
    CCLWorkerArgBuilder (
        tt::tt_metal::Device const* device,
        ttnn::ccl::CCLOpConfig const& op_config,
        ttnn::ccl::TensorPartition const& input_tensor_partition,
        ttnn::ccl::TensorPartition const& output_tensor_partition,
        std::size_t operating_dim);

    std::vector<uint32_t> generate_sender_reader_kernel_rt_args(
        ttnn::ccl::InterleavedTensorWorkerSlice worker_slice,
        std::size_t operating_dim,
        uint32_t num_pages_per_packet,
        uint32_t worker_slice_index) const;

    std::vector<uint32_t> generate_sender_writer_kernel_rt_args(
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
        std::optional<ttnn::ccl::SyncModeSpec> sync_details) const;

    std::vector<uint32_t> generate_sender_reader_kernel_ct_args() const;

    std::vector<uint32_t> generate_sender_writer_kernel_ct_args() const;

    tt::tt_metal::Device const*device;
    ttnn::ccl::TensorPartition const input_tensor_partition;
    ttnn::ccl::TensorPartition const output_tensor_partition;
    ttnn::ccl::CCLOpConfig const op_config;
    std::size_t operating_dim;
    bool src_is_dram;
    bool dst_is_dram;
};

} // namespace worker_detail
} // namespace ccl
} // namespace ttnn
