# SPDX-FileCopyrightText: © 2023 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
import ttnn
import numpy as np
import torch


def conv(
    activation,
    input_tensor,
    weight,
    bias,
    in_channels,
    out_channels,
    mesh_device,
    kernel_size,
    padding,
    stride,
    in_h,
    in_w,
):
    conv_config = ttnn.Conv2dConfig(
        dtype=ttnn.bfloat16,
        # activation=activation,
        weights_dtype=ttnn.bfloat16,
        math_fidelity=ttnn.MathFidelity.LoFi,
        input_channels_alignment=(16 if False or (in_channels == 16 and input_tensor.shape[-2] == 115) else 32),
        shard_layout=None,
        fp32_dest_acc_enabled=False,
        packer_l1_accum_enabled=False,
        deallocate_activation=False,
        enable_act_double_buffer=False,
        enable_split_reader=False,
        enable_subblock_padding=False,
        output_layout=ttnn.TILE_LAYOUT,
        # activations_dtype:DataType.BFLOAT16,weights_dtype:DataType.BFLOAT16,math_fidelity:MathFidelity.LoFi,shard_layout:None,input_channels_alignment:32,deallocate_activation:False,fp32_dest_acc_enabled:False,packer_l1_accum_enabled:False,enable_act_double_buffer-false,enable_act_double_buffer-false,enable_split_reader-false,enable_subblock_padding-false,output_layout:Layout.TILE
    )
    print("input,weight,bias", input_tensor.shape, weight.shape, bias.shape)
    # weight = ttnn.to_device(weight,device=mesh_device)
    # bias = ttnn.to_device(bias,device=mesh_device)
    print(in_channels, out_channels, kernel_size, stride, padding, input_tensor.shape[0], in_h, in_w)
    [output_tt_tensor, out_height, out_width, weights, bias] = ttnn.conv2d(
        input_tensor=input_tensor,
        weight_tensor=weight,
        bias_tensor=bias,
        in_channels=in_channels,
        out_channels=out_channels,
        device=mesh_device,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        batch_size=input_tensor.shape[0],
        input_height=in_h,
        input_width=in_w,
        conv_config=conv_config,
        groups=1,
    )
    return output_tt_tensor, out_height, out_width


def tt_Fire(
    inplanes: int,
    squeeze_planes: int,
    expand1x1_planes: int,
    expand3x3_planes: int,
    input_tensor: ttnn.Tensor,
    parameters,
    mesh_device,
    mesh_mapper,
    weights_mesh_mapper,
    mesh_composer,
    state_dict=None,
    dtype=ttnn.bfloat16,
    activation="relu",
    num=1,
):
    # print(parameters)
    conv_1_in_tt = False  # UNSUPPORTED BIAS in unit test # shape mismatch in pipeline
    conv_2_in_tt = False  # width mismatch
    conv_3_in_tt = False
    if conv_1_in_tt:
        sweight = parameters.squeeze.weight
        sbias = parameters.squeeze.bias
        output_tt_tensor_1, out_height_1, out_width_1 = conv(
            activation="relu",
            input_tensor=input_tensor,
            weight=sweight,
            bias=sbias,
            in_channels=inplanes,
            out_channels=squeeze_planes,
            mesh_device=mesh_device,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            in_h=input_tensor.shape[1],
            in_w=input_tensor.shape[2],
        )
        print("shape cmg before layout", output_tt_tensor_1.shape, out_height_1, out_width_1)
        output_tt_tensor_1 = ttnn.to_layout(output_tt_tensor_1, layout=ttnn.ROW_MAJOR_LAYOUT)
        print("AFTER LAYOUT CAHNGED", output_tt_tensor_1.shape, output_tt_tensor_1.layout)
    else:
        sweight = parameters.squeeze.weight
        sbias = parameters.squeeze.bias
        sweight = ttnn.to_torch(sweight, mesh_composer=mesh_composer)
        sbias = ttnn.to_torch(sbias, mesh_composer=mesh_composer)
        sweight = sweight[: (sweight.shape[0] // 2), :, :, :]
        sbias = sbias.squeeze().view(-1)
        sbias = sbias[: (sbias.shape[0] // 2),]
        input_tensor = ttnn.to_torch(input_tensor, mesh_composer=mesh_composer)
        input_tensor = input_tensor.permute(0, 3, 1, 2)
        torch_conv_1 = torch.nn.Conv2d(inplanes, squeeze_planes, kernel_size=1)
        torch_conv_1.weight = torch.nn.Parameter(sweight)
        torch_conv_1.weight.data = torch_conv_1.weight.data.to(torch.bfloat16)
        torch_conv_1.bias = torch.nn.Parameter(sbias)
        torch_conv_1.bias.data = torch_conv_1.bias.data.to(torch.bfloat16)

        output_tensor_1 = torch_conv_1(input_tensor)
        relu = torch.nn.ReLU(inplace=True)
        output_tensor_1 = relu(output_tensor_1)

    if conv_2_in_tt:
        if not conv_1_in_tt:
            output_tensor_1 = output_tensor_1.permute(0, 2, 3, 1)
            output_tt_tensor_1 = ttnn.from_torch(
                output_tensor_1, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper, layout=ttnn.TILE_LAYOUT
            )

        expand1x1_weights = parameters.expand1x1.weight
        expand1x1_bias = parameters.expand1x1.bias

        output_tt_tensor_2, out_height_2, out_width_2 = conv(
            activation="relu",
            input_tensor=output_tt_tensor_1,
            weight=expand1x1_weights,
            bias=expand1x1_bias,
            in_channels=squeeze_planes,
            out_channels=expand1x1_planes,
            mesh_device=mesh_device,
            kernel_size=(1, 1),
            stride=(1, 1),
            padding=(0, 0),
            in_h=output_tt_tensor_1.shape[1],
            in_w=output_tt_tensor_1.shape[2],
        )
        output_tt_tensor_2 = ttnn.reshape(
            output_tt_tensor_2, (output_tt_tensor_2.shape[0], out_height_2, out_width_2, output_tt_tensor_2.shape[3])
        )
    else:
        expand1x1_weights = parameters.expand1x1.weight
        expand1x1_bias = parameters.expand1x1.bias
        expand1x1_weights = ttnn.to_torch(expand1x1_weights, mesh_composer=mesh_composer)
        expand1x1_bias = ttnn.to_torch(expand1x1_bias, mesh_composer=mesh_composer)
        expand1x1_weights = expand1x1_weights[: (expand1x1_weights.shape[0] // 2), :, :, :]
        expand1x1_bias = expand1x1_bias.squeeze().view(-1)
        expand1x1_bias = expand1x1_bias[: (expand1x1_bias.shape[0] // 2),]
        if conv_1_in_tt:
            output_tensor_1 = ttnn.to_torch(output_tt_tensor_1, mesh_composer=mesh_composer)
            output_tensor_1 = output_tensor_1.permute(0, 3, 1, 2)

        # expand1x1_bias = expand1x1_bias.squeeze().view(-1)
        torch_conv_2 = torch.nn.Conv2d(squeeze_planes, expand1x1_planes, kernel_size=1)
        torch_conv_2.weight = torch.nn.Parameter(expand1x1_weights)
        torch_conv_2.weight.data = torch_conv_2.weight.data.to(torch.bfloat16)
        torch_conv_2.bias = torch.nn.Parameter(expand1x1_bias)
        torch_conv_2.bias.data = torch_conv_2.bias.data.to(torch.bfloat16)
        output_tensor_2 = torch_conv_2(output_tensor_1)
        output_tensor_2 = relu(output_tensor_2)

        print("after 2nd conv", output_tensor_2.shape)
    # if not conv_1_in_tt and not conv_2_in_tt:
    #     print("out shape from covn1 torch", output_tensor_1.shape)
    #     output_tensor_1 = output_tensor_1.permute(0, 3, 2, 1)
    #     print("in torch, conv1 output shape is", output_tensor_1.shape)
    #     output_tt_tensor_1 = ttnn.from_torch(output_tensor_1, dtype=ttnn.bfloat16,mesh_mapper=mesh_mapper)
    #     print("covn3 input is ", output_tt_tensor_1.shape)

    # print("tt weights fo conv3",expand3x3_weights.shape,expand3x3_bias.shape)
    # expand3x3_weights = parameters.expand3x3.weight
    # expand3x3_bias = parameters.expand3x3.bias
    # expand3x3_weights = ttnn.to_torch(expand3x3_weights, mesh_composer=mesh_composer)
    # expand3x3_bias = ttnn.to_torch(expand3x3_bias, mesh_composer=mesh_composer)
    # expand3x3_weights = expand3x3_weights[:64,:,:,:]
    # expand3x3_bias = expand3x3_bias[:1,:,:,:]
    # # expand3x3_bias = expand3x3_bias[:(expand3x3_bias.shape[0] //2),]
    # print("torch weights fo conv3",expand3x3_weights.shape,expand3x3_bias.shape)
    # torch.save(expand3x3_weights,"/home/ubuntu/venkatesh/tt-metal/models/demos/wormhole/squeezenet/tt/dumps/tt_w.pth")
    # torch.save(expand3x3_bias,"/home/ubuntu/venkatesh/tt-metal/models/demos/wormhole/squeezenet/tt/dumps/tt_b.pth")
    # # print("weights for 3rd conv",expand3x3_weights.shape,expand3x3_bias.shape)
    # # input,weight,bias ttnn.Shape([1, 54, 54, 16]) ttnn.Shape([64, 16, 3[32], 3[32]]) ttnn.Shape([1, 1, 1[32], 64])
    # expand3x3_weights = ttnn.from_torch(expand3x3_weights, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper,layout=ttnn.ROW_MAJOR_LAYOUT)#,device=mesh_device)
    # expand3x3_bias = ttnn.from_torch(expand3x3_bias, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper,layout=ttnn.ROW_MAJOR_LAYOUT)#,device=mesh_device)
    expand3x3_weights = parameters.expand3x3.weight
    expand3x3_bias = parameters.expand3x3.bias
    if conv_3_in_tt:
        if not (conv_1_in_tt and conv2_in_tt):
            output_tensor_1 = output_tensor_1.permute(0, 3, 2, 1)
            output_tt_tensor_1 = ttnn.from_torch(output_tensor_1, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper)

        print("in,w,b", output_tt_tensor_1.shape, expand3x3_weights.shape, expand3x3_bias.shape)
        output_tt_tensor_3, out_height_3, out_width_3 = conv(
            activation="relu",
            input_tensor=output_tt_tensor_1,
            weight=expand3x3_weights,
            bias=expand3x3_bias,
            in_channels=squeeze_planes,
            out_channels=expand3x3_planes,
            mesh_device=mesh_device,
            kernel_size=(3, 3),
            padding=(1, 1),
            stride=(1, 1),
            in_h=output_tt_tensor_1.shape[1],
            in_w=output_tt_tensor_1.shape[2],
        )

        print("output of conv3", output_tt_tensor_3.shape, out_height_3, out_width_3)
        output_tt_tensor_3 = ttnn.reshape(
            output_tt_tensor_3, (output_tt_tensor_3.shape[0], out_height_3, out_width_3, output_tt_tensor_3.shape[3])
        )

    else:
        if conv_1_in_tt and conv_2_in_tt:
            output_tensor_1 = ttnn.to_torch(output_tt_tensor_1, mesh_composer=mesh_composer)
            output_tensor_1 = output_tensor_1.permute(0, 3, 1, 2)

        expand3x3_weights = ttnn.to_torch(expand3x3_weights, mesh_composer=mesh_composer)
        expand3x3_bias = ttnn.to_torch(expand3x3_bias, mesh_composer=mesh_composer)
        expand3x3_weights = expand3x3_weights[: (expand3x3_weights.shape[0] // 2), :, :, :]
        expand3x3_bias = expand3x3_bias.squeeze().view(-1)
        expand3x3_bias = expand3x3_bias[: (expand3x3_bias.shape[0] // 2),]
        torch_conv_3 = torch.nn.Conv2d(squeeze_planes, expand3x3_planes, kernel_size=3, padding=1)
        torch_conv_3.weight = torch.nn.Parameter(expand3x3_weights)
        torch_conv_3.weight.data = torch_conv_3.weight.data.to(torch.bfloat16)
        torch_conv_3.bias = torch.nn.Parameter(expand3x3_bias)
        torch_conv_3.bias.data = torch_conv_3.bias.data.to(torch.bfloat16)
        output_tensor_3 = torch_conv_3(output_tensor_1)
        output_tensor_3 = relu(output_tensor_3)

    if not conv_2_in_tt:
        output_tt_tensor_2 = output_tensor_2.permute(0, 2, 3, 1)
        output_tt_tensor_2 = ttnn.from_torch(
            output_tt_tensor_2, dtype=ttnn.bfloat16, device=mesh_device, mesh_mapper=mesh_mapper
        )
    if not conv_3_in_tt:
        output_tt_tensor_3 = output_tensor_3.permute(0, 2, 3, 1)
        output_tt_tensor_3 = ttnn.from_torch(
            output_tt_tensor_3, dtype=ttnn.bfloat16, device=mesh_device, mesh_mapper=mesh_mapper
        )
    output_tt_tensor_2_c = ttnn.to_memory_config(output_tt_tensor_2, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tt_tensor_3_c = ttnn.to_memory_config(output_tt_tensor_3, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tt_tensor_2_c = ttnn.to_layout(output_tt_tensor_2, layout=ttnn.ROW_MAJOR_LAYOUT)
    output_tt_tensor_3_c = ttnn.to_layout(output_tt_tensor_3, layout=ttnn.ROW_MAJOR_LAYOUT)
    # print(
    #     "their shapes before concat",
    #     output_tt_tensor_2.shape,
    #     output_tt_tensor_2.layout,
    #     output_tt_tensor_3.shape,
    #     output_tt_tensor_3.layout,
    # )
    # print("THEIR SHAPES", output_tt_tensor_2.shape, output_tt_tensor_3.shape)
    final_output = ttnn.concat([output_tt_tensor_2_c, output_tt_tensor_3_c], dim=3)
    final_output_reshaped = ttnn.reshape(
        final_output,
        (
            output_tt_tensor_3.shape[0],
            output_tt_tensor_3.shape[1],
            output_tt_tensor_3.shape[2],
            expand3x3_planes + expand1x1_planes,
        ),
    )
    final_output_reshaped = ttnn.to_layout(final_output_reshaped, layout=ttnn.TILE_LAYOUT)
    return final_output_reshaped


# mesh_device, parameters, tt_input,mesh_mapper=inputs_mesh_mapper,weights_mesh_mapper=weights_mesh_mapper,mesh_composer=output_mesh_composer
def tt_squeezenet(
    mesh_device,
    parameters,
    tt_input,
    mesh_mapper,
    weights_mesh_mapper,
    mesh_composer,
    dtype=ttnn.bfloat16,
    activation="relu",
    num_classes=1000,
):
    conv_1_weights = parameters.features[0].weight
    conv_1_bias = parameters.features[0].bias
    batch_size_in_tt = tt_input.shape[0]
    batch_size_in_torch = 2 * batch_size_in_tt
    output_tt, out_height_1, out_width_1 = conv(
        activation="relu",
        input_tensor=tt_input,
        weight=conv_1_weights,
        bias=conv_1_bias,
        in_channels=conv_1_weights.shape[1],
        out_channels=conv_1_weights.shape[0],
        mesh_device=mesh_device,
        kernel_size=(conv_1_weights.shape[2], conv_1_weights.shape[3]),
        padding=(0, 0),
        stride=(2, 2),
        in_h=tt_input.shape[1],
        in_w=tt_input.shape[2],
    )
    # output_tt = ttnn.to_device(output_tt, device=mesh_device)
    output_tt = ttnn.to_layout(output_tt, layout=ttnn.ROW_MAJOR_LAYOUT)  # 1,1,h*w*n,c
    output_tt_reshaped = ttnn.reshape(
        output_tt, (1, 1, (output_tt.shape[0] * output_tt.shape[1] * output_tt.shape[2]), output_tt.shape[3])
    )
    max_pool_in_tt_1 = False  # PCC Drops once tt_maxpool is enabled and this drop persists after it is disabled
    if max_pool_in_tt_1:
        out_pool = ttnn.max_pool2d(
            input_tensor=output_tt,
            batch_size=batch_size,
            input_h=out_height_1,
            input_w=out_width_1,
            channels=output_tt.shape[3],
            kernel_size=[3, 3],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
            memory_config=None,
            applied_shard_scheme=None,
        )
        out_pool_reshaped = ttnn.reshape(out_pool, (batch_size_in_tt, 54, 54, out_pool.shape[3]))
        tt_input_2 = ttnn.from_device(out_pool_reshaped)
    else:
        torch_tensor_1 = ttnn.to_torch(output_tt, mesh_composer=mesh_composer)
        print("before reshape", torch_tensor_1.shape)
        torch_tensor_1 = torch.reshape(
            torch_tensor_1, (batch_size_in_torch, out_height_1, out_width_1, output_tt.shape[3])
        )
        torch_tensor_1 = torch.permute(torch_tensor_1, (0, 3, 1, 2))
        torch_pool = torch.nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)  # torch op
        torch_out = torch_pool(torch_tensor_1)
        tt_input_2 = ttnn.from_torch(torch_out, dtype=ttnn.bfloat16, device=mesh_device, mesh_mapper=mesh_mapper)
        tt_input_2 = ttnn.permute(tt_input_2, (0, 2, 3, 1))
        tt_input_2 = ttnn.from_device(tt_input_2)
    # for time being using state_dict
    # need to come up with custom preprocessor
    from torchvision import models

    torch_squeezenet = models.squeezenet1_0(weights=models.SqueezeNet1_0_Weights.IMAGENET1K_V1)
    state_dict = torch_squeezenet.state_dict()
    tt_int_tensor_3 = tt_Fire(
        96,
        16,
        64,
        64,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_input_2,
        mesh_device=mesh_device,
        parameters=parameters["features"][3],
        state_dict=state_dict,
        num=3,
    )
    tt_int_tensor_4 = tt_Fire(
        128,
        16,
        64,
        64,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_int_tensor_3,
        mesh_device=mesh_device,
        parameters=parameters["features"][4],
        state_dict=state_dict,
        num=4,
    )
    tt_int_tensor_5 = tt_Fire(
        128,
        32,
        128,
        128,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_int_tensor_4,
        mesh_device=mesh_device,
        parameters=parameters["features"][5],
        state_dict=state_dict,
        num=5,
    )
    max_pool_in_tt = False  # ceilmode issue
    if max_pool_in_tt:  # enable when ceil_mode issue is fixed(#15039)
        tt_int_tensor_5_reshaped = ttnn.reshape(
            tt_int_tensor_5,
            (
                1,
                1,
                (tt_int_tensor_5.shape[0] * tt_int_tensor_5.shape[1] * tt_int_tensor_5.shape[2]),
                tt_int_tensor_5.shape[3],
            ),
        )
        out_pool_2 = ttnn.max_pool2d(
            input_tensor=tt_int_tensor_5_reshaped,
            batch_size=batch_size_in_tt,
            input_h=tt_int_tensor_5.shape[1],
            input_w=tt_int_tensor_5.shape[2],
            channels=tt_int_tensor_5_reshaped.shape[3],
            kernel_size=[3, 3],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
            memory_config=None,
            applied_shard_scheme=None,
        )
        out_pool_2_reshaped = ttnn.reshape(out_pool_2, (batch_size, 27, 27, out_pool_2.shape[3]))
        tt_input_3 = ttnn.from_device(out_pool_2_reshaped)
    else:
        tt_int_tensor_5 = ttnn.permute(tt_int_tensor_5, (0, 3, 1, 2))
        torch_in = ttnn.to_torch(tt_int_tensor_5, mesh_composer=mesh_composer)
        torch_pool = torch.nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True)  # torch op
        torch_out_2 = torch_pool(torch_in)
        torch_out_permute_2 = torch.permute(torch_out_2, (0, 2, 3, 1))
        tt_input_3 = ttnn.from_torch(torch_out_permute_2, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper)
    tt_int_tensor_6 = tt_Fire(
        256,
        32,
        128,
        128,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_input_3,
        mesh_device=mesh_device,
        parameters=parameters["features"][7],
        state_dict=state_dict,
        num=7,
    )
    tt_int_tensor_7 = tt_Fire(
        256,
        48,
        192,
        192,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_int_tensor_6,
        mesh_device=mesh_device,
        parameters=parameters["features"][8],
        state_dict=state_dict,
        num=8,
    )
    tt_int_tensor_8 = tt_Fire(
        384,
        48,
        192,
        192,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_int_tensor_7,
        mesh_device=mesh_device,
        parameters=parameters["features"][9],
        state_dict=state_dict,
        num=9,
    )
    tt_int_tensor_9 = tt_Fire(
        384,
        64,
        256,
        256,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=tt_int_tensor_8,
        mesh_device=mesh_device,
        parameters=parameters["features"][10],
        state_dict=state_dict,
        num=10,
    )
    tt_int_tensor_9 = ttnn.to_layout(tt_int_tensor_9, layout=ttnn.ROW_MAJOR_LAYOUT)
    tt_int_tensor_9_reshaped = ttnn.reshape(
        tt_int_tensor_9,
        (
            1,
            1,
            (tt_int_tensor_9.shape[0] * tt_int_tensor_9.shape[1] * tt_int_tensor_9.shape[2]),
            tt_int_tensor_9.shape[3],
        ),
    )
    out_pool_3 = ttnn.max_pool2d(
        input_tensor=tt_int_tensor_9_reshaped,
        batch_size=batch_size_in_tt,
        input_h=tt_int_tensor_9.shape[1],
        input_w=tt_int_tensor_9.shape[2],
        channels=tt_int_tensor_9.shape[3],
        kernel_size=[3, 3],
        stride=[2, 2],
        padding=[0, 0],
        dilation=[1, 1],
        memory_config=None,
        applied_shard_scheme=None,
    )
    out_pool_reshaped = ttnn.reshape(out_pool_3, (batch_size_in_tt, 13, 13, 512))
    out_pool_reshaped = ttnn.from_device(out_pool_reshaped)
    tt_int_tensor_10 = tt_Fire(
        512,
        64,
        256,
        256,
        mesh_mapper=mesh_mapper,
        weights_mesh_mapper=weights_mesh_mapper,
        mesh_composer=mesh_composer,
        input_tensor=out_pool_reshaped,
        mesh_device=mesh_device,
        parameters=parameters["features"][12],
        state_dict=state_dict,
        num=12,
    )
    classifier_w = parameters.classifier[1].weight
    classifier_b = parameters.classifier[1].bias
    output_tt_tensor_11, out_height_11, out_width_11 = conv(
        activation="relu",
        input_tensor=tt_int_tensor_10,
        weight=classifier_w,
        bias=classifier_b,
        in_channels=classifier_w.shape[1],
        out_channels=classifier_w.shape[0],
        mesh_device=mesh_device,
        kernel_size=(classifier_w.shape[2], classifier_w.shape[3]),
        padding=(0, 0),
        stride=(1, 1),
        in_h=tt_int_tensor_10.shape[1],
        in_w=tt_int_tensor_10.shape[2],
    )
    output_tt_tensor_11 = ttnn.to_memory_config(output_tt_tensor_11, memory_config=ttnn.L1_MEMORY_CONFIG)
    output_tt_tensor_11 = ttnn.reshape(
        output_tt_tensor_11, (batch_size_in_tt, out_height_11, out_width_11, num_classes)
    )
    output_tensor = ttnn.global_avg_pool2d(output_tt_tensor_11)
    out_torch = ttnn.to_torch(output_tensor, mesh_composer=mesh_composer)
    print("shape before squeeze", out_torch.shape)
    out_torch = out_torch.squeeze()
    print("shape after squeeze", out_torch.shape)
    out_tt = ttnn.from_torch(out_torch, dtype=ttnn.bfloat16, mesh_mapper=mesh_mapper)
    print(out_tt.shape)
    return out_tt
