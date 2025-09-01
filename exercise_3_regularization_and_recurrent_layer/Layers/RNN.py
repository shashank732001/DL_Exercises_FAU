import numpy as np
import copy
from Layers import Base
from Layers.FullyConnected import FullyConnected
from Layers.TanH import TanH

class RNN(Base.BaseLayer):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.trainable = True
        self._memorize = False
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.hidden_layer = FullyConnected(hidden_size + input_size, hidden_size)
        self.output_layer = FullyConnected(hidden_size, output_size)

        """
        hidden_layer: A fully connected layer for updating the hidden state (memory).
        output_layer: A fully connected layer to create the output.
        activation: The tanh activation function (nonlinearity for memory update).
        
        At each step, we combine the previous hidden state (memory) and the current input into one vector, 
        so the input to hidden_layer is their total length.
        """

        self.hidden_weights_gradient = np.zeros((self.hidden_size + self.input_size + 1, self.hidden_size))
        self.weights_output = None
        self.weights_hidden = None
        self.weights = self.hidden_layer.weights

        # self.activation = TanH()
        self.hidden_states = None
        self.prev_hidden_state = None
        self.batch_size = None
        self._optimizer = None

    def forward(self, input_tensor):
        self.batch_size = input_tensor.shape[0]
        if self._memorize:
            # self.hidden_states = np.zeros((self.batch_size + 1, self.hidden_size))
            if self.hidden_states is None:
                """
                for  t=0 case, where you need initial memory which will be zero
                so first row will be zero
                so 1st row hold memory for 1 st batch and so on
                
                this is needed since we figured out batches are correlated, and we are using hidden states
                """
                self.hidden_states = np.zeros((self.batch_size + 1, self.hidden_size))
            else:
                self.hidden_states[0] = self.prev_hidden_state
        else:
            self.hidden_states = np.zeros((self.batch_size + 1, self.hidden_size))

        outputs = np.zeros((self.batch_size, self.output_size))

        for b in range(self.batch_size):
            """
            now we loop through each batch considering them aas time domain,or time steps
            
            self.hidden_states[b] this will be 1d but our fc expects a 2d input we need to reshape it to 2d
            i.e [1,2,3,4,5]  -->  [[1,2,3,4,5]]
            """
            hidden_part = self.hidden_states[b].reshape(1,-1) # shape (1, hidden_size)

            input_part = input_tensor[b].reshape(1,-1) # shape (1, input_size)
            """
            combining the previous hidden state (memory) and the current input
            
            then passing this combined vector to hidden fc layer to get next hidden states 
            
            but we need to pass this through tanh activation to add non-linearity ( value get squashed to [-1,1])
            
            update next hidden states after this and pass to another fc layer to gt the prediction for this layer 
            """
            concat_input = np.concatenate((hidden_part, input_part), axis=1)

            next_hidden = self.hidden_layer.forward(concat_input) # shape (1, hidden_size)
            self.hidden_states[b + 1] = TanH().forward(next_hidden) # shape (1, hidden_size)
            outputs[b] = self.output_layer.forward(self.hidden_states[b + 1].reshape(1,-1))

        self.prev_hidden_state = self.hidden_states[-1]
        self.input_tensor = input_tensor

        """
        this will be of shape [batchsize, outputsize]
        """
        return outputs

    def backward(self, error_tensor):
        self.output = np.zeros((self.batch_size, self.input_size))

        self.gradient_weights_output = np.zeros((self.hidden_size + 1, self.output_size))
        self.gradient_weights_hidden = np.zeros((self.hidden_size + self.input_size + 1, self.hidden_size))

        first_pass = True
        hidden_state_gradient_h_t  = np.zeros((1, self.hidden_size))
        """
        In forward case, we move from time step t0 to tn
        here in backward, it will be from tn to t0
        accumulating gradients for weights, bias, and input
        self.hidden_states holds all the hidden states, one extra row for the initial zero state
        self.input_tensor holds our original inputs
        """
        for b in reversed(range(self.batch_size)):
            h_t = self.hidden_states[b + 1] # we have initiated size one extra to accommodate the initial state
            h_t_minus_1 = self.hidden_states[b]
            grad_tanh = 1 - h_t ** 2 # derivative is backward pass (1-f(x)) , so we can use this instead
            """
            our error tensor is of shape [batchsize, output_size]
            but since we are doing batch size/time wise here it is 1d of shape [outptsize]
            but our fc backward expects 2d so we make it [1,outputsize] and calculate gradient wrt to input for fc layer of hidden state 
            """
            grad_loss_wrt_output  = self.output_layer.backward(error_tensor[b].reshape(1,-1))
            self.output_layer.input_tensor = h_t.reshape(1,-1)

            grad_combined  = hidden_state_gradient_h_t + grad_loss_wrt_output # this is grad wrt loss with activation
            grad_loss_wrt_hidden_pre_activation  = grad_tanh * grad_combined # here we do backward activation to kinda remove the action applied
            grad_hidden_plus_input = self.hidden_layer.backward(grad_loss_wrt_hidden_pre_activation)

            hidden_state_gradient_h_t = grad_hidden_plus_input[:, :self.hidden_size]
            input_error = grad_hidden_plus_input[:, self.hidden_size:(self.hidden_size + self.input_size + 1)]
            self.output[b] = input_error

            self.hidden_layer.input_tensor = np.hstack((h_t_minus_1, self.input_tensor[b])).reshape(1,-1)

            if first_pass == True:
                self.weights_output = self.output_layer.weights
                self.weights_hidden = self.hidden_layer.weights
                self.gradient_weights_output = self.output_layer.gradient_weights
                self.gradient_weights_hidden = self.hidden_layer.gradient_weights
            first_pass = False

        if self._optimizer is not None:
            self.weights_output = self._optimizer.calculate_update(self.weights_output, self.gradient_weights_output)
            self.weights_hidden = self._optimizer.calculate_update(self.weights_hidden, self.gradient_weights_hidden)
            self.output_layer.weights = self.weights_output
            self.hidden_layer.weights = self.weights_hidden

        return self.output

    def initialize(self, weights_initializer, bias_initializer):
        self.output_layer.initialize(weights_initializer, bias_initializer)
        self.hidden_layer.initialize(weights_initializer, bias_initializer)

    @property
    def optimizer(self):
        return self._optimizer

    @optimizer.setter
    def optimizer(self, optimizer):
        self._optimizer = copy.deepcopy(optimizer)

    @property
    def memorize(self):
        return self._memorize

    @memorize.setter
    def memorize(self, value):
        self._memorize = value

    @property
    def weights(self):
        return self._weights

    @weights.setter
    def weights(self, weights):
        self._weights = weights

    @property
    def gradient_weights(self):
        return self.hidden_weights_gradient

    @gradient_weights.setter
    def gradient_weights(self, gradient_weights):
        self.output_layer.gradient_weights = gradient_weights
