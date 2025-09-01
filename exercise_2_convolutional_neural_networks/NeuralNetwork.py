import copy

# whole architecture by containing all its layers from the input to the loss layer
#
# optimizer: optimizer instance that is used to update the weights of the network
class NeuralNetwork:
    def __init__(self, optimizer, weights_initializer, bias_initializer):
        self.optimizer = optimizer # optimizer instance that is used to update the weights of the network
        self.loss = [] # list which contains the loss value for each iteration after calling train()
        self.layers = [] # list which holds the architecture (all layers) of the network in order from input to output layer
        self.data_layer = None  # provide input data and labels
        self.loss_layer = None  # referring to the special layer providing loss and prediction
        
        self.current_loss = None  # for saving the current loss value
        self.weights_initializer = copy.deepcopy(weights_initializer)
        self.bias_initializer = copy.deepcopy(bias_initializer)

    def forward(self):
        input_tensor, label_tensor = self.data_layer.next() # get next batch of data and labels from the data layer
        self.label_tensor = label_tensor # store label_tensor for backward pass
        # forward pass through all layers of the network
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        # after the forward pass, the output of the last layer is the prediction tensor
        prediction_tensor = input_tensor
        # calculate the loss using the loss layer
        self.current_loss = self.loss_layer.forward(prediction_tensor, label_tensor)
        return prediction_tensor.tolist() # <-- as I have seen in the test, the tests need lists to compare the content of the prediction_tensor correctly

    def backward(self):
        # get the error tensor from the loss layer
        error_tensor = self.loss_layer.backward(self.label_tensor)
        # backward pass through all layers of the network in reverse order
        for layer in reversed(self.layers):
            error_tensor = layer.backward(error_tensor)
        
    def append_layer(self, layer): # setting up the layer architecture with initializing the optimizer for all trainable layers
        if layer.trainable: # --> if layer is trainable, make a deep_copy
            layer.initialize(self.weights_initializer, self.bias_initializer)
            layer.optimizer = copy.deepcopy(self.optimizer)
        self.layers.append(layer)

    def train(self, iterations):
        for _ in range(iterations): # train the network for all iterations
            _ = self.forward() # forward pass through the network and calculate the loss
            self.loss.append(self.current_loss) # stores the loss for each iteration
            self.backward() # backward pass through the network to optimize

    def test(self, input_tensor):
        # we can't use self.forward() because we can not hand over the input_tensor
        # --> we have to manually go trough all the layers (forward pass)

        # forward pass through all layers of the network
        for layer in self.layers:
            input_tensor = layer.forward(input_tensor)
        # after the forward pass, the output of the last layer is the prediction tensor
        prediction_tensor = input_tensor

        return prediction_tensor