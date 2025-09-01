import numpy as np
import torch.nn as nn

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        conv2d_first = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1) # just keeping padding to be safe
        batchnorm_first = nn.BatchNorm2d(out_channels)
        relu_first = nn.ReLU()

        conv2d_second = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        batchnorm_second = nn.BatchNorm2d(out_channels)

        self.main_path = nn.Sequential(conv2d_first, batchnorm_first, relu_first, conv2d_second, batchnorm_second)
        """
        we need to check kernels and stride here based on training
        """
        self.conv1X1_skip= nn.Conv2d(in_channels, out_channels, kernel_size=1, stride = stride)
        self.batchnorm_skip = nn.BatchNorm2d(out_channels)
        self.relu_after_addition = nn.ReLU()

        if in_channels != out_channels or stride != 1:
            self.apply_conv_to_skip = True
        else:
            self.apply_conv_to_skip = False

    def forward(self, input_tensor):
        output = self.main_path(input_tensor)
        skip_path = input_tensor
        if self.apply_conv_to_skip:
            skip_path = self.conv1X1_skip(skip_path)
        skip_path = self.batchnorm_skip(skip_path)
        output += skip_path
        output = self.relu_after_addition(output)
        return output

class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        conv2d_first = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=1) # taking padding one more tha stride
        batchnorm_first = nn.BatchNorm2d(64)
        relu_first = nn.ReLU()
        max_pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        resblock_first = ResBlock(64, 64)
        resblock_sec = ResBlock(64, 128, stride=2)
        resblock_three = ResBlock(128, 256, stride=2)
        resblock_four = ResBlock(256, 512, stride=2)

        global_avg_pool = nn.AdaptiveAvgPool2d(1)
        flatten_layer = nn.Flatten()
        dropout = nn.Dropout(p=0.3)  # Optional dropout layer for regularization
        fully_connected = nn.Linear(512, 2)
        sigmoid = nn.Sigmoid()

        self.resNet_seq = nn.Sequential(conv2d_first, batchnorm_first,
                               relu_first,max_pool,
                               resblock_first, resblock_sec,
                               resblock_three,resblock_four,
                               global_avg_pool, flatten_layer,
                               dropout,
                               fully_connected,sigmoid)

    def forward(self, input_tensor):
        output = self.resNet_seq(input_tensor)
        return output