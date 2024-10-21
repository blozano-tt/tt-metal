import ttnn
import torch
from models.experimental.functional_yolov7.ttnn.common import Conv
from tt_lib.fallback_ops import fallback_ops
from models.utility_functions import (
    tt_to_torch_tensor,
    torch_to_tt_tensor_rm,
)


class ttnn_yolov7:
    def __init__(self, device, parameters) -> None:
        self.device = device
        self.parameters = parameters
        self.conv1 = Conv([1, 640, 640, 3], (3, 3, 1, 1, 1, 1, 1, 1), parameters["0"], act_block_h=32)
        self.conv2 = Conv([1, 640, 640, 32], (3, 3, 2, 2, 1, 1, 1, 1), parameters["1"])
        self.conv3 = Conv([1, 320, 320, 64], (3, 3, 1, 1, 1, 1, 1, 1), parameters["2"], act_block_h=32)
        self.conv4 = Conv([1, 320, 320, 64], (3, 3, 2, 2, 1, 1, 1, 1), parameters["3"])
        self.conv5 = Conv([1, 160, 160, 128], (1, 1, 1, 1, 0, 0, 1, 1), parameters["4"])
        self.conv6 = Conv([1, 160, 160, 128], (1, 1, 1, 1, 0, 0, 1, 1), parameters["5"])
        self.conv7 = Conv([1, 160, 160, 64], (3, 3, 1, 1, 1, 1, 1, 1), parameters["6"])
        self.conv8 = Conv([1, 160, 160, 64], (3, 3, 1, 1, 1, 1, 1, 1), parameters["7"])
        self.conv9 = Conv([1, 160, 160, 64], (3, 3, 1, 1, 1, 1, 1, 1), parameters["8"])
        self.conv10 = Conv([1, 160, 160, 64], (3, 3, 1, 1, 1, 1, 1, 1), parameters["9"])

        self.conv11 = Conv([1, 160, 160, 256], (1, 1, 1, 1, 0, 0, 1, 1), parameters["11"])
        self.conv12 = Conv([1, 80, 80, 256], (1, 1, 1, 1, 0, 0, 1, 1), parameters["13"])
        self.conv13 = Conv([1, 160, 160, 256], (1, 1, 1, 1, 0, 0, 1, 1), parameters["14"])
        self.conv14 = Conv([1, 160, 160, 128], (3, 3, 2, 2, 1, 1, 1, 1), parameters["15"])

        self.conv15 = Conv([1, 80, 80, 256], (1, 1, 1, 1, 0, 0, 1, 1), parameters["17"])
        self.conv16 = Conv([1, 80, 80, 256], (1, 1, 1, 1, 0, 0, 1, 1), parameters["18"])
        self.conv17 = Conv([1, 80, 80, 128], (3, 3, 1, 1, 1, 1, 1, 1), parameters["19"])
        self.conv18 = Conv([1, 80, 80, 128], (3, 3, 1, 1, 1, 1, 1, 1), parameters["20"])
        self.conv19 = Conv([1, 80, 80, 128], (3, 3, 1, 1, 1, 1, 1, 1), parameters["21"])
        self.conv20 = Conv([1, 80, 80, 128], (3, 3, 1, 1, 1, 1, 1, 1), parameters["22"])

        self.conv21 = Conv([1, 80, 80, 512], (1, 1, 1, 1, 0, 0, 1, 1), parameters["24"])
        self.conv22 = Conv(
            [1, 40, 40, 512], (1, 1, 1, 1, 0, 0, 1, 1), parameters["26"], act_block_h=64, height_sharding=False
        )
        self.conv23 = Conv([1, 80, 80, 256], (1, 1, 1, 1, 0, 0, 1, 1), parameters["27"], height_sharding=False)
        self.conv24 = Conv([1, 80, 80, 256], (3, 3, 2, 2, 1, 1, 1, 1), parameters["28"])

        self.conv25 = Conv([1, 40, 40, 512], (1, 1, 1, 1, 0, 0, 1, 1), parameters["30"])
        self.conv26 = Conv([1, 40, 40, 512], (1, 1, 1, 1, 0, 0, 1, 1), parameters["31"])
        self.conv27 = Conv([1, 40, 40, 256], (3, 3, 1, 1, 1, 1, 1, 1), parameters["32"])
        self.conv28 = Conv([1, 40, 40, 256], (3, 3, 1, 1, 1, 1, 1, 1), parameters["33"])
        self.conv29 = Conv([1, 40, 40, 256], (3, 3, 1, 1, 1, 1, 1, 1), parameters["34"])
        self.conv30 = Conv([1, 40, 40, 256], (3, 3, 1, 1, 1, 1, 1, 1), parameters["35"])

        self.conv31 = Conv([1, 40, 40, 1024], (1, 1, 1, 1, 0, 0, 1, 1), parameters["37"], height_sharding=False)
        self.conv32 = Conv([1, 20, 20, 1024], (1, 1, 1, 1, 0, 0, 1, 1), parameters["39"])
        self.conv33 = Conv([1, 40, 40, 1024], (1, 1, 1, 1, 0, 0, 1, 1), parameters["40"])
        self.conv34 = Conv(
            [1, 40, 40, 512], (3, 3, 2, 2, 1, 1, 1, 1), parameters["41"], act_block_h=64, height_sharding=False
        )

    def __call__(self, input_tensor):
        conv1 = self.conv1(self.device, input_tensor)
        conv1 = ttnn.silu(conv1)

        conv2 = self.conv2(self.device, conv1)
        conv2 = ttnn.silu(conv2)
        ttnn.deallocate(conv1)

        conv3 = self.conv3(self.device, conv2)
        conv3 = ttnn.silu(conv3)
        ttnn.deallocate(conv2)

        conv4 = self.conv4(self.device, conv3)
        conv4 = ttnn.silu(conv4)
        ttnn.deallocate(conv3)

        conv4 = ttnn.sharded_to_interleaved(conv4, ttnn.L1_MEMORY_CONFIG)

        conv5 = self.conv5(self.device, conv4)
        conv5 = ttnn.silu(conv5)

        conv6 = self.conv6(self.device, conv4)
        conv6 = ttnn.silu(conv6)

        conv7 = self.conv7(self.device, conv6)
        conv7 = ttnn.silu(conv7)

        conv8 = self.conv8(self.device, conv7)
        conv8 = ttnn.silu(conv8)

        conv9 = self.conv9(self.device, conv8)  # decrease in pcc - 0.988
        conv9 = ttnn.silu(conv9)

        conv10 = self.conv10(self.device, conv9)
        conv10 = ttnn.silu(conv10)  # decrease in pcc - 0.9856

        conv10 = ttnn.reshape(conv10, (1, 160, 160, 64))
        conv10 = ttnn.sharded_to_interleaved(conv10, ttnn.L1_MEMORY_CONFIG)

        conv8 = ttnn.reshape(conv8, (1, 160, 160, 64))
        conv8 = ttnn.sharded_to_interleaved(conv8, ttnn.L1_MEMORY_CONFIG)

        conv6 = ttnn.reshape(conv6, (1, 160, 160, 64))
        conv6 = ttnn.sharded_to_interleaved(conv6, ttnn.L1_MEMORY_CONFIG)

        conv5 = ttnn.reshape(conv5, (1, 160, 160, 64))
        conv5 = ttnn.sharded_to_interleaved(conv5, ttnn.L1_MEMORY_CONFIG)

        conv10 = ttnn.concat(
            [conv10, conv8, conv6, conv5], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG
        )  # pcc = 0.99 (pcc 0.00909 - when inputs are in row major)
        ttnn.deallocate(conv4)
        ttnn.deallocate(conv7)
        ttnn.deallocate(conv9)

        conv11 = self.conv11(self.device, conv10)
        conv11 = ttnn.silu(conv11)
        ttnn.deallocate(conv5)
        ttnn.deallocate(conv6)
        ttnn.deallocate(conv8)

        mp1 = ttnn.max_pool2d(
            input_tensor=conv11,
            batch_size=1,
            input_h=160,
            input_w=160,
            channels=256,
            kernel_size=[2, 2],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
        )
        ttnn.deallocate(conv10)

        conv12 = self.conv12(self.device, mp1)
        conv12 = ttnn.silu(conv12)

        conv13 = self.conv13(self.device, conv11)  # PCC - 0.988204133831250
        conv13 = ttnn.silu(conv13)

        conv14 = self.conv14(self.device, conv13)  # PCC - 0.99
        conv14 = ttnn.silu(conv14)

        conv14 = ttnn.to_layout(conv14, ttnn.ROW_MAJOR_LAYOUT)
        conv14 = ttnn.reshape(conv14, (1, 80, 80, 128))
        conv14 = ttnn.sharded_to_interleaved(conv14, ttnn.L1_MEMORY_CONFIG)

        conv12 = ttnn.to_layout(conv12, ttnn.ROW_MAJOR_LAYOUT)
        conv12 = ttnn.reshape(conv12, (1, 80, 80, 128))
        conv12 = ttnn.sharded_to_interleaved(conv12, ttnn.L1_MEMORY_CONFIG)

        conv14 = ttnn.concat([conv14, conv12], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(conv11)
        ttnn.deallocate(mp1)
        ttnn.deallocate(conv13)

        conv15 = self.conv15(self.device, conv14)
        conv15 = ttnn.silu(conv15)
        ttnn.deallocate(conv12)

        conv16 = self.conv16(self.device, conv14)
        conv16 = ttnn.silu(conv16)
        ttnn.deallocate(conv14)

        conv17 = self.conv17(self.device, conv16)
        conv17 = ttnn.silu(conv17)

        conv18 = self.conv18(self.device, conv17)
        conv18 = ttnn.silu(conv18)

        conv19 = self.conv19(self.device, conv18)
        conv19 = ttnn.silu(conv19)

        conv20 = self.conv20(self.device, conv19)
        conv20 = ttnn.silu(conv20)

        conv20 = ttnn.to_layout(conv20, ttnn.ROW_MAJOR_LAYOUT)
        conv20 = ttnn.reshape(conv20, (1, 80, 80, 128))
        conv20 = ttnn.sharded_to_interleaved(conv20, ttnn.L1_MEMORY_CONFIG)

        conv18 = ttnn.to_layout(conv18, ttnn.ROW_MAJOR_LAYOUT)
        conv18 = ttnn.reshape(conv18, (1, 80, 80, 128))
        conv18 = ttnn.sharded_to_interleaved(conv18, ttnn.L1_MEMORY_CONFIG)

        conv16 = ttnn.to_layout(conv16, ttnn.ROW_MAJOR_LAYOUT)
        conv16 = ttnn.reshape(conv16, (1, 80, 80, 128))
        conv16 = ttnn.sharded_to_interleaved(conv16, ttnn.L1_MEMORY_CONFIG)

        conv15 = ttnn.to_layout(conv15, ttnn.ROW_MAJOR_LAYOUT)
        conv15 = ttnn.reshape(conv15, (1, 80, 80, 128))
        conv15 = ttnn.sharded_to_interleaved(conv15, ttnn.L1_MEMORY_CONFIG)

        conv20 = ttnn.concat([conv20, conv18, conv16, conv15], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(conv17)
        ttnn.deallocate(conv19)

        conv21 = self.conv21(self.device, conv20)
        conv21 = ttnn.silu(conv21)
        ttnn.deallocate(conv15)
        ttnn.deallocate(conv16)
        ttnn.deallocate(conv18)

        mp2 = ttnn.max_pool2d(
            input_tensor=conv21,
            batch_size=1,
            input_h=80,
            input_w=80,
            channels=512,
            kernel_size=[2, 2],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
        )
        ttnn.deallocate(conv20)

        conv22 = self.conv22(self.device, mp2)
        conv22 = ttnn.silu(conv22)

        conv21 = ttnn.sharded_to_interleaved(conv21, ttnn.L1_MEMORY_CONFIG)
        conv23 = self.conv23(self.device, conv21)
        conv23 = ttnn.silu(conv23)

        conv24 = self.conv24(self.device, conv23)
        conv24 = ttnn.silu(conv24)

        conv24 = ttnn.to_layout(conv24, ttnn.ROW_MAJOR_LAYOUT)
        conv24 = ttnn.reshape(conv24, (1, 40, 40, 256))
        conv24 = ttnn.sharded_to_interleaved(conv24, ttnn.L1_MEMORY_CONFIG)

        conv22 = ttnn.to_layout(conv22, ttnn.ROW_MAJOR_LAYOUT)
        conv22 = ttnn.reshape(conv22, (1, 40, 40, 256))
        conv22 = ttnn.sharded_to_interleaved(conv22, ttnn.L1_MEMORY_CONFIG)

        conv24 = ttnn.concat([conv24, conv22], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(conv21)
        ttnn.deallocate(mp2)
        ttnn.deallocate(conv23)

        conv25 = self.conv25(self.device, conv24)
        conv25 = ttnn.silu(conv25)
        ttnn.deallocate(conv22)

        conv26 = self.conv26(self.device, conv24)
        conv26 = ttnn.silu(conv26)
        ttnn.deallocate(conv24)

        conv27 = self.conv27(self.device, conv26)
        conv27 = ttnn.silu(conv27)

        conv28 = self.conv28(self.device, conv27)
        conv28 = ttnn.silu(conv28)

        conv29 = self.conv29(self.device, conv28)
        conv29 = ttnn.silu(conv29)

        conv30 = self.conv30(self.device, conv29)
        conv30 = ttnn.silu(conv30)

        conv30 = ttnn.to_layout(conv30, ttnn.ROW_MAJOR_LAYOUT)
        conv30 = ttnn.reshape(conv30, (1, 40, 40, 256))
        conv30 = ttnn.sharded_to_interleaved(conv30, ttnn.L1_MEMORY_CONFIG)

        conv28 = ttnn.to_layout(conv28, ttnn.ROW_MAJOR_LAYOUT)
        conv28 = ttnn.reshape(conv28, (1, 40, 40, 256))
        conv28 = ttnn.sharded_to_interleaved(conv28, ttnn.L1_MEMORY_CONFIG)

        conv26 = ttnn.to_layout(conv26, ttnn.ROW_MAJOR_LAYOUT)
        conv26 = ttnn.reshape(conv26, (1, 40, 40, 256))
        conv26 = ttnn.sharded_to_interleaved(conv26, ttnn.L1_MEMORY_CONFIG)

        conv25 = ttnn.to_layout(conv25, ttnn.ROW_MAJOR_LAYOUT)
        conv25 = ttnn.reshape(conv25, (1, 40, 40, 256))
        conv25 = ttnn.sharded_to_interleaved(conv25, ttnn.L1_MEMORY_CONFIG)

        conv30 = ttnn.concat([conv30, conv28, conv26, conv25], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(conv27)
        ttnn.deallocate(conv29)

        conv31 = self.conv31(self.device, conv30)
        conv31 = ttnn.silu(conv31)
        ttnn.deallocate(conv25)
        ttnn.deallocate(conv26)
        ttnn.deallocate(conv28)

        conv31 = ttnn.sharded_to_interleaved(conv31, ttnn.L1_MEMORY_CONFIG)
        mp3 = ttnn.max_pool2d(
            input_tensor=conv31,
            batch_size=1,
            input_h=40,
            input_w=40,
            channels=1024,
            kernel_size=[2, 2],
            stride=[2, 2],
            padding=[0, 0],
            dilation=[1, 1],
        )
        ttnn.deallocate(conv30)

        mp3 = ttnn.sharded_to_interleaved(mp3, ttnn.L1_MEMORY_CONFIG)
        mp3 = ttnn.to_layout(mp3, ttnn.TILE_LAYOUT)
        conv32 = self.conv32(self.device, mp3)
        conv32 = ttnn.silu(conv32)

        conv33 = self.conv33(self.device, conv31)  # PCC:  0.9897488420956764
        conv33 = ttnn.silu(conv33)

        conv33 = ttnn.sharded_to_interleaved(conv33, ttnn.L1_MEMORY_CONFIG)
        conv34 = self.conv34(self.device, conv33)  # PCC: 0.9843053039134472
        conv34 = ttnn.silu(conv34)

        # conv34 = ttnn.interleaved_to_sharded(conv34, ttnn.L1_MEMORY_CONFIG)
        conv34 = ttnn.sharded_to_interleaved(conv34, ttnn.L1_MEMORY_CONFIG)
        conv34 = ttnn.to_layout(conv34, ttnn.ROW_MAJOR_LAYOUT)
        conv34 = ttnn.reshape(conv34, (1, 20, 20, 512))
        # conv34 = ttnn.sharded_to_interleaved(conv34, ttnn.L1_MEMORY_CONFIG)

        conv32 = ttnn.sharded_to_interleaved(conv32, ttnn.L1_MEMORY_CONFIG)
        conv32 = ttnn.to_layout(conv32, ttnn.ROW_MAJOR_LAYOUT)
        conv32 = ttnn.reshape(conv32, (1, 20, 20, 512))
        # conv32 = ttnn.sharded_to_interleaved(conv32, ttnn.L1_MEMORY_CONFIG)

        print("conv34: ", conv34.memory_config)
        print("conv32: ", conv32.memory_config)
        conv34 = ttnn.concat([conv34, conv32], dim=3, memory_config=ttnn.L1_MEMORY_CONFIG)

        return conv34
