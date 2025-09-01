import numpy as np
from Layers.Base import BaseLayer

class TanH(BaseLayer):
    def __init__(self):
        super().__init__()
        self.activations = None

    def forward(self, input_tensor):
        """
        ref: 3_2_Recurrent.pdf, p. 2
        """
        self.activations = np.tanh(input_tensor)
        return self.activations

    def backward(self, error_tensor):
        """
        ref: 3_2_Recurrent.pdf, p. 2
        also refer to the point "The derivative is still a function of the activation"
        """
        return error_tensor * (1 - self.activations ** 2)
