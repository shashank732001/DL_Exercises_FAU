import numpy as np
from Layers.Base import BaseLayer
from Layers.Helpers import compute_bn_gradients


class BatchNormalization:
    def __init__(self, channels, alpha=0.8):
        self.channels = channels
        """
        during testing phase alpha is not passed i think, test were failing so defaulting it with 0.8 
        ref: 3_1_Regularization.pdf, p. 9
        """
        self.alpha = alpha
        self.trainable = True
        self.testing_phase = False

        """
        given in problem description
        """
        self.weights = np.ones(self.channels)  # gamma
        self.bias = np.zeros(self.channels)    # beta

        self.gradient_weights = np.zeros(self.weights.shape)
        self.gradient_bias = np.zeros(self.bias.shape)

        """
        Zero mean and unit variance match common assumptions for activations (often roughly zero-centered), helping the model learn faster.
        """
        self.moving_mean = np.zeros(self.channels)
        self.moving_variance = np.ones(self.channels)

        self.input_tensor = None
        self.normalized_input = None
        self.batch_mean = None
        self.batch_var = None
        self.eps = 1e-11

        self.optimizer = None
        self.input_shape = None

    def forward(self, input_tensor):
        self.input_tensor = input_tensor

        if input_tensor.ndim == 4:
            x = self.reformat(input_tensor)
        else:
            x = input_tensor

        """
         
        During training: adapt to this mini-batch, so  compute mean and variance on-the-fly.

        During testing:  use the smoothed values  learned before, 
        so predictions are consistent regardless of batch size or batch content.
        
        ref: 3_1_Regularization.pdf, p. 9
        """

        if self.testing_phase:
            mean = self.moving_mean
            var = self.moving_variance
        else:
            """
            x = np.array([
                [1.2   , 2.5],   # sample 1
                [0.8   , 2.1],   # sample 2
                [1.0   , 2.3]    # sample 3
                
                channel1, channel2
            ])
            out put will be = [ mean(1.2, 0.8, 1.0), mean(2.5, 2.1, 2.3) ]
            
            same for the variance
            """
            mean = np.mean(x, axis=0)  # mean of all B*H*W for each channels
            var = np.var(x, axis=0) # variance of all B*H*W for each channels

        # Initialize moving averages if first time
        """
        ref: 3_1_Regularization.pdf, p. 9
        during testing, moving mean and variance are same just mean and variance, check above comments
        """
        if np.all(self.moving_mean == 0) and np.all(self.moving_variance == 1):
            self.moving_mean = mean
            self.moving_variance = var
        else:
            self.moving_mean = self.alpha * self.moving_mean + (1 - self.alpha) * mean
            self.moving_variance = self.alpha * self.moving_variance + (1 - self.alpha) * var

        self.batch_mean = mean
        self.batch_var = var

        self.normalized_input = (x - mean) / np.sqrt(var + self.eps)
        output = self.weights * self.normalized_input + self.bias

        if input_tensor.ndim == 4:
            """
            reformatting back to same shape 
            """
            output = self.reformat(output)

        return output

    def backward(self, error_tensor):
        if self.input_tensor.ndim == 4:
            x = self.reformat(self.input_tensor)
            error = self.reformat(error_tensor)
        else:
            x = self.input_tensor
            error = error_tensor


        # Gradients for weights (gamma) and bias (beta)
        self.gradient_weights = np.sum(error * self.normalized_input, axis=0)
        self.gradient_bias = np.sum(error, axis=0)
        """
        ref: 3_1_Regularization.pdf, p. 11
        """
        # N = x.shape[0]
        # sqrt_var_eps = np.sqrt(self.batch_var + self.eps)
        # dnorm = error * self.weights
        # dvar = np.sum(dnorm * (x - self.batch_mean) * -0.5 * np.power(sqrt_var_eps, -3), axis=0)
        # dmean = np.sum(dnorm * -1 / sqrt_var_eps, axis=0) + dvar * np.mean(-2 * (x - self.batch_mean), axis=0)

        # dx = (dnorm / sqrt_var_eps ) + (dvar * 2 * (x - self.batch_mean) / N ) + ( dmean / N )
        dx = compute_bn_gradients(error, x, self.weights, self.batch_mean, self.batch_var, self.eps)

        if self.optimizer:
            self.weights = self.optimizer.calculate_update(self.weights, self.gradient_weights)
            self.bias = self.optimizer.calculate_update(self.bias, self.gradient_bias)

        if self.input_tensor.ndim == 4:
            dx = self.reformat(dx)

        return dx

    def reformat(self, tensor):
        if tensor.ndim == 4:
            self.input_shape = tensor.shape
            N, C, H, W = tensor.shape
            """
            for convolutions we usually have 4 dimensions batch, channels,height,width
            since in batch normalization we calculate mean and variance for each channel
            so we need something like N*H*W, C as our shape  (data per channel)
            
            transpose is used to move channels to the last dimension before reshaping.
            Avoids mixing channels and spatial info during reshape.
            Guarantees that each row after reshape is a single spatial "location" across channels.
            Reverse transpose restores original ordering.
            
            ref: 3_1_Regularization.pdf, p. 13
            """
            tensor = tensor.transpose(0, 2, 3, 1).reshape(-1, C)
        elif tensor.ndim == 2 and self.input_shape is not None:
            N, C, H, W = self.input_shape
            """
             here must reformat back to original shape (N,C,H,W)
            """
            tensor = tensor.reshape(N, H, W, C).transpose(0, 3, 1, 2)
        return tensor

    def initialize(self, weights_initializer, bias_initializer):
        self.weights = weights_initializer.initialize(self.weights.shape, self.weights.shape[0], self.weights.shape[0])
        self.bias = bias_initializer.initialize(self.bias.shape, self.bias.shape[0], self.bias.shape[0])

    def set_optimizer(self, optimizer):
        self.optimizer = optimizer
