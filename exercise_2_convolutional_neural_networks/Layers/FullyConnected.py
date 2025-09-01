from Layers.Base import BaseLayer
from Optimization.Optimizers import Sgd
import numpy as np

"""
general information:
- batch_size: number of inputs processed simultaneously
- input_size: number of inputs per sample
- output_size: number of outputs produced by the layer
"""

# FullyConnected Layer
class FullyConnected(BaseLayer):
    def __init__(self, input_size, output_size):
        super().__init__() # super-constructor for the class BaseLayer
        # set the base-layer attributes
        self.trainable = True  # true: because fully-connected layers are trainable
        # set weights with bias in last row
        self.weights = np.random.rand(input_size + 1, output_size)  # rand() generates random weights based on a uniform distribution over [0, 1)
        # set protected members
        self._optimizer = None  # optimizer for the layer
        self._gradient_weights = None # return the gradient of the weights, after they have been calculated during the backward pass

    def forward(self, input_tensor):
        # create bias column with ones
        additional_ones = np.ones((input_tensor.shape[0], 1)) # create a column of ones based on the amount of rows of the input_tensor (= batch_size)
        # add additional_ones column to the input_tensor at the end
        self.input_tensor = np.hstack((input_tensor, additional_ones)) # hstack() --> see cheat_sheet

        # input_tensor (batch_size, input_size + 1 (=bias))
        # self.weights (input_size + 1 (=bias), output_size)
        return self.input_tensor @ self.weights  # Ŷ (batch_size, output_size) = X (batch_size, input_size) @ W (input_size, output_size) (s. 1_BasicFramework.pdf, p. 4, formula (1))
    
    def backward(self, error_tensor):
        # calculate the current gradient regarding the current weights
        self._gradient_weights = self.input_tensor.T @ error_tensor  # G (input_size, output_size) = X^T (input_size, batch_size) @ E (batch_size, output_size) (s. 1_BasicFramework.pdf, p. 5, formula (2))
        
        # check if optimizer is set
        if self._optimizer is not None:
            # update weights with optimizer
            self.weights = self._optimizer.calculate_update(self.weights, self._gradient_weights)
        
        # error_tensor (batch_size, output_size)
        # self.weights (input_size + 1 (=bias), output_size)
        # compute error for previous layer (ignore bias row from self.weights)
        previous_error_tensor = error_tensor @ self.weights[:-1, :].T # E_n-1 (batch_size, input_size) = E_n (batch_size, output_size) @ W^T (output_size, input_size) (s. BasicFramework.pdf, p. 5, formula (2))
        return previous_error_tensor
    
    @property # getter
    def optimizer(self):
        return self._optimizer
    
    @optimizer.setter # setter
    def optimizer(self, optimizer):
            self._optimizer = optimizer
    
    @property # getter
    def gradient_weights(self):
        return self._gradient_weights

    def initialize(self, weights_initializer, bias_initializer):
        input_size = self.weights.shape[0] - 1  # -1 because last row is bias
        output_size = self.weights.shape[1]

        # weights: [input_size, output_size], Bias: [1, output_size]

        self.weights[:-1, :] = weights_initializer.initialize(
            (input_size, output_size), input_size, output_size
            )

        self.weights[-1:, :] = bias_initializer.initialize(
            (1, output_size), input_size, output_size
            )