# SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn
from tests.ttnn.unit_tests.operations.eltwise.backward.utility_funcs import data_gen_with_range, compare_pcc
from math import pi


@pytest.mark.parametrize(
    "input_shapes",
    (
        (torch.Size([2, 3, 32, 32])),
        # (torch.Size([1, 1, 320, 384])),
        # (torch.Size([1, 3, 320, 384])),
    ),
)
def test_batch_norm_2d(input_shapes, device):
    in_data, input_tensor = data_gen_with_range(input_shapes, -10, 10, device, False)

    tt_output_tensor_on_device = ttnn.batch_norm_2d(input_tensor)
    print("tt_output_tensor_on_device")
    print(tt_output_tensor_on_device)
    print(tt_output_tensor_on_device.shape)

    golden_function = ttnn.get_golden_function(ttnn.batch_norm_2d)
    golden_tensor = golden_function(in_data)
    print("golden_tensor")
    print(golden_tensor)
    print(golden_tensor.shape)

    comp_pass = compare_pcc([tt_output_tensor_on_device], [golden_tensor])
    assert comp_pass
