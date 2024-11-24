// SPDX-FileCopyrightText: © 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/cpp/ttnn/operations/ccl/common/uops/ccl_command.hpp"
#include "ttnn/cpp/ttnn/operations/ccl/ccl_common.hpp"

namespace ttnn::ccl::cmd {

// This file defines commands that are resolved on a per worker level. This is the lowest level of
// command description (Intermediate Representation if you will) before being lowered directly to
// Ccl Command Process KernelCommands

struct CclHostLowLevelWorkerCommand {
    ttnn::ccl::cmd::CclCommandCode command_code;
    ttnn::ccl::cmd::CclCommandArgs command_args;

    // semaphore ID derived address, absolute address, relative address
    ttnn::ccl::cmd::CclCommandAddrType source_addr_type;
    ttnn::ccl::cmd::CclCommandAddrArgs source_addr_args;

    ttnn::ccl::cmd::CclCommandAddrType dest_addr_type;
    ttnn::ccl::cmd::CclCommandAddrArgs dest_addr_args;

    // resolved core-xy, rectangle (for mcast)
    ttnn::ccl::cmd::CclCommandCoreDescriptorType core_desc_type;
    ttnn::ccl::cmd::CclCommandCoreDescriptorArgs core_desc_args;

    // unicast, mcast, local_only
    ttnn::ccl::cmd::CclCommandDestType fabric_transfer_type;
    ttnn::ccl::cmd::CclCommandDestArgs fabric_transfer_args;
};

namespace uops {

CclHostLowLevelWorkerCommand build_read_tensor_slice_to_cb(ttnn::ccl::cmd::CclCommandTensor const& slice, size_t cb_id);
CclHostLowLevelWorkerCommand build_local_write_cb_to_tensor_slice(
    ttnn::ccl::cmd::CclCommandTensor const& slice, size_t cb_id);
CclHostLowLevelWorkerCommand build_fabric_write_cb_to_tensor_slice(
    ttnn::ccl::cmd::CclCommandTensor const& slice, size_t cb_id, std::variant<UnicastCommandDestArgs, MulticastCommandDestArgs> const& dest_args_variant);
CclHostLowLevelWorkerCommand build_local_semaphore_wait(size_t semaphore_id, size_t value);
CclHostLowLevelWorkerCommand build_local_semaphore_inc(size_t semaphore_id, size_t value);
CclHostLowLevelWorkerCommand build_fabric_multicast_semaphore_inc(
    CclCommandAddrSemaphoreId const& semaphore_dest_args,
    CclCommandAtomicInc const& increment_args,
    MulticastCommandDestArgs const& multicast_args);

};


};






};
