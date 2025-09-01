import numpy as np
from scipy.signal import correlate2d, convolve2d
from Layers import Base
import copy


class Conv(Base.BaseLayer):
    def __init__(self, stride_shape, convolution_shape, num_kernels):
        """
        1) trainable = true, means we can optimize learning by varying the wights and bias.
        2) stride shape basically tells how many pixels you move the filter at each step (up/down and left/right).
        eg, here if it is int(2) we are making it (2,2) 2 pixels in up/down direction and 2in left/right direction
        if tuple with one element we are doing the same (2,) becomes (2,2)
        """
        self.trainable = True
        # stride_shape: tuple (stride_y, stride_x) - ref: 2_CNN.pdf, p. 24
        if type(stride_shape) == int:
            stride_shape = (stride_shape, stride_shape)
        elif len(stride_shape) == 1:
            stride_shape = (stride_shape[0], stride_shape[0])
        self.stride_shape = stride_shape

        """
        Now we will check if we need to work with 1D or 2D convolution.
        If its 1D convolution we preparing the convolution_shape as a 2D one. With that step we are able to
        handle the rest of the code the same way (no differ between 1D and 2D handling anymore.
        """
        self.is_2d_conv = (len(convolution_shape) == 3) # determining whether 2d or 1d as given in task description
        if self.is_2d_conv:
            c, m, n = convolution_shape  # channels, height, width
            self.weights = np.random.uniform(size=(num_kernels, c, m, n))
            self.convolution_shape = convolution_shape
        else:
            c, m = convolution_shape  # channels, length
            self.convolution_shape = (c, m, 1) # in 1D, we have only one dimensional length, we keep other dimension as fixed 1
            self.weights = np.random.uniform(size=(num_kernels, c, m, 1))

        self.num_kernels = num_kernels
        self.bias = np.random.uniform(size=(num_kernels,)) #ref: 2_CNN.pdf, p. 13 bullet_point.4 --> one bias for one kernel/filter
        self.gradient_weights = None
        self.gradient_bias = None
        self._optimizer = None
        self.last_input_shape = None #intiialize variable for input shape to save it in the forward pass to work with it in the backward pass

    def forward(self, input_tensor):
        # input_tensor: (batch_size, channels, height, width) => b,c,y,x for 2D and b,c,y for 1D - ref: task description
        self.input_tensor = input_tensor
        if input_tensor.ndim == 3:
            b, c, y = input_tensor.shape
            input_tensor = input_tensor.reshape(b, c, y, 1) # transform the 1D input shape to an artificial 2d input shape with one as the width dim
        self.last_input_shape = input_tensor.shape

        b,c,y,x = input_tensor.shape
        _, conv_y, conv_x = self.convolution_shape
        padded_tensor = np.zeros((b, c, y + conv_y - 1, x + conv_x - 1)) #ref: 2_CNN.pdf, p. 11 see the image to understand the padding

        """
        For odd kernels, we get symmetric padding.
        For even kernels, the extra pad (p1 or p2) handles the asymmetry 
        so that the input is still centered and convolution works as expected.
        """
        pad_y = conv_y // 2
        pad_x = conv_x // 2
        p1 = int(conv_y % 2 == 0)
        p2 = int(conv_x % 2 == 0)

        start_y = pad_y
        end_y = -pad_y + p1 if pad_y > 0 else None
        start_x = pad_x
        end_x = -pad_x + p2 if pad_x > 0 else None

        # Place input_tensor in padded_tensor
        padded_tensor[:, :, start_y:end_y, start_x:end_x] = input_tensor
        input_tensor = padded_tensor #replacing orig input with padded one

        # do zero padding around the inputs, this might not work for even kernel size
        # _, kernel_height, kernel_width = self.convolutional_shape
        # pad_x = (kernel_width - 1) // 2
        # pad_y = (kernel_height - 1) // 2
        # # pad the input_tensor
        # padded_tensor = np.pad(input_tensor, pad_width=((0, 0), (0, 0), (pad_y, pad_y), ((pad_x, pad_x))),
        #                              mode='constant', constant_values=0)
        # explanation of pad()-function (also see.: https://numpy.org/doc/stable/reference/generated/numpy.pad.html)

        self.padded_tensor = padded_tensor.copy()

        """
        #ref: 
        2_CNN.pdf, p. 11 -> shows image of forward pass of the convolutional neural network
        2_CNN.pdf, p. 23 -> shows image of stride moves
        
        here we are basically calculating -->
        How many times can I fit the kernel into the input, moving by stride steps each time both vertically and horizontally
        
        output_height = number of vertical positions the kernel can fit (including stride)
        output_width  = number of horizontal positions the kernel can fit (including stride)
        
        if the divison isn't perfect, we ceil the value take next number, so we dont drop any pixel
        """
        out_height = np.ceil((padded_tensor.shape[2] - self.convolution_shape[1] + 1) / self.stride_shape[0])
        out_width = np.ceil((padded_tensor.shape[3] - self.convolution_shape[2] + 1) / self.stride_shape[1])

        output_tensor = np.zeros((input_tensor.shape[0], self.num_kernels, int(out_height), int(out_width)))
        self.output_shape = output_tensor.shape

        # Main convolution loop (inefficient, but explicit)
        # for n in range(b):  # batch size
        #     for f in range(self.num_kernels):
        #         for i in range(int(out_height)):
        #             for j in range(int(out_width)):
        #                 if ((i * self.stride_shape[0]) + self.convolution_shape[1] <= input_tensor.shape[2]) and \
        #                         ((j * self.stride_shape[1]) + self.convolution_shape[2] <= input_tensor.shape[3]):
        #                     window = input_tensor[n, :,
        #                              i * self.stride_shape[0]:i * self.stride_shape[0] + self.convolution_shape[1],
        #                              j * self.stride_shape[1]:j * self.stride_shape[1] + self.convolution_shape[2]]
        #
        #                     # self.weights[f, :, :, :] is  filter for feature map f, for all input channels.
        #                     output_tensor[n, f, i, j] = np.sum(window * self.weights[f, :, :, :])
        #                     output_tensor[n, f, i, j] += self.bias[f]
        #                 else:
        #                     output_tensor[n, f, i, j] = 0

        for n in range(b):
            for f in range(self.num_kernels):
                sum_feature_map = None
                for ch in range(c):
                    conv_result = correlate2d(
                        input_tensor[n, ch],
                        self.weights[f, ch],  # shape (conv_y, conv_x)
                        mode='valid'
                    )
                    if sum_feature_map is None:
                        sum_feature_map = conv_result
                    else:
                        sum_feature_map += conv_result
                # Apply stride
                sum_feature_map = sum_feature_map[::self.stride_shape[0], ::self.stride_shape[1]]
                output_tensor[n, f] = sum_feature_map + self.bias[f]
        if not self.is_2d_conv:
            output_tensor = output_tensor.squeeze(axis=3) # this removes the fourth param added for input tensor in 1D case which was 1
        return output_tensor

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, opt):
        self._optimizer = opt
        self._optimizer.weights = copy.deepcopy(opt)
        self._optimizer.bias = copy.deepcopy(opt)

    def backward(self, error_tensor):
        """
        here we are doing the same thing but in reverse, we are making sure shape is correct as returned by forward

        ref:
        https://towardsdatascience.com/forward-and-backward-propagation-in-convolutional-neural-networks-64365925fdfa/
        https://medium.com/@heyamit10/numpy-2d-convolution-a-practical-guide-958d97edf0d6
        """
        error_tensor = error_tensor.reshape(self.output_shape)
        # if 1D case we need to change input_tensor shape with a 4th parameter to maintain consistency
        if self.input_tensor.ndim == 3:
            b, c, y = self.input_tensor.shape
            self.input_tensor = self.input_tensor.reshape(b, c, y, 1)

        batch_size,channels,y_dim,x_dim = self.input_tensor.shape

        """
        -> upsampled_error is where we will scatter the error values if stride > 1 
            (to spread the error map over the input size; places where the filter didn't land remain zero).
        -> return_tensor will eventually hold the gradient of the loss with respect to the input 
            (to be passed back to earlier layers).
        """
        upsampled_error = np.zeros((batch_size, self.num_kernels, y_dim,x_dim))
        return_tensor = np.zeros(self.input_tensor.shape)

        _,conv_y,conv_x = self.convolution_shape

        # For input padding
        padded_input = np.zeros((batch_size,channels, y_dim + conv_y - 1,x_dim + conv_x - 1)) # same like forward pass, this is needed for weight gradient calculation
        self.gradient_bias = np.zeros(self.num_kernels)
        self.gradient_weights = np.zeros(self.weights.shape)

        # here both ceil and floor works, with ceil we get one extra pad, using ceil to maintain consistency along forward and backward
        pad_x = int(np.ceil(conv_x // 2))
        pad_y = int(np.ceil(conv_y // 2))

        for batch in range(upsampled_error.shape[0]):
            for kernel in range(upsampled_error.shape[1]):
                # Bias gradient : Sum up all error values for each filter/kernel to get the gradient for that filter’s bias.
                #ref: 2_CNN.pdf p.18 formula 4
                self.gradient_bias[kernel] += np.sum(error_tensor[batch, kernel, :])
                """
                Upsample error : if stride is 2 , the output size will be half of input, 
                so we fill zeros in between and spread the errors to make it as same as input array
                """

                for h in range(error_tensor.shape[2]):
                    for w in range(error_tensor.shape[3]):
                        upsampled_error[batch, kernel, h * self.stride_shape[0], w * self.stride_shape[1]] = \
                        error_tensor[batch, kernel, h, w]

                """
                For each position in the input, you calculate how much each output error contributes to it, 
                by convolving the upsampled error map with the filter weights
                
                as per the hint we can use either convolution or correlation.
                they are both same just the kernel flip is the diff ( happens in convolve, correlate no flip)
                
                same represents the size will same as the input1, which is our upsampled error
                """
                for channel in range(self.input_tensor.shape[1]):
                    return_tensor[batch, channel, :] += convolve2d(
                        upsampled_error[batch, kernel, :],
                        self.weights[kernel, channel, :],
                        'same'
                    )

            # placing input_tensor inside the padded_input
            for c in range(self.input_tensor.shape[1]):
                for h in range(padded_input.shape[2]):
                    for w in range(padded_input.shape[3]):
                        if (h > pad_y - 1) and (h < y_dim + pad_y):
                            if (w > pad_x - 1) and (w < x_dim + pad_x):
                                padded_input[batch, c, h, w] = self.input_tensor[batch, c, h - pad_y, w - pad_x]

            """
            For each kernel, you correlate the padded input with the upsampled error tensor, 
            to see how much each input patch contributed to the output error
            dL/dW
            
            the return will be a non padded gradient weights
            """
            for kernel in range(self.num_kernels):
                for c in range(channels):
                    self.gradient_weights[kernel, c, :] += correlate2d(
                        padded_input[batch, c, :],
                        upsampled_error[batch, kernel, :],
                        'valid'
                    )

        if self._optimizer is not None:
            self.weights = self._optimizer.weights.calculate_update(self.weights, self.gradient_weights)
            self.bias = self._optimizer.bias.calculate_update(self.bias, self.gradient_bias)

        if not self.is_2d_conv:
            return_tensor = return_tensor.squeeze(axis=3)
        return return_tensor

    def initialize(self, weights_initializer, bias_initializer):
        """
        > weights_initializer is an object (e.g., He, Xavier, UniformRandom, etc.)
        > self.weights.shape: Shape of the weights array (e.g., (num_kernels, channels, kernel_height, kernel_width))
        > np.prod(self.convolution_shape): This calculates fan_in --> the total number of input connections to a neuron (product of input channels, kernel height, kernel width).
          For a 2D conv with 3x3 kernel and 3 channels: 3*3*3=27.
        > np.prod(self.convolution_shape[1:]) * self.num_kernels: This is fan_out -- >the total number of output connections (for all kernels).
        > self.convolution_shape[1:] is usually (kernel_height, kernel_width), so np.prod(...) gives you the area of a single kernel, multiplied by number of kernels = all outputs.

        """
        self.weights = weights_initializer.initialize(
            self.weights.shape,
            np.prod(self.convolution_shape),
            np.prod(self.convolution_shape[1:]) * self.num_kernels
        )

        """
        bias_object.initialize(shape, fan_in, fan_out):
        here fan-in and fan_out/num_kernels are not relevant, but we are passing it coz initialize expects it
        these are required by uniform, xavier and he mostly, using these for biases doesn't make sense, it doesn't impact the learning
        """
        self.bias = bias_initializer.initialize(self.bias.shape, 1, self.num_kernels)
