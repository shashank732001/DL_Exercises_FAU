# The class BaseLayer acts a an inheritance class (= "parent class") for all layers in a neural network.
class BaseLayer:
    def __init__(self):
        self.trainable = False # This flag indicates if a layer is trainable or not trainable (e.g.: trainable = True --> FullyConnectedLayer, trainable = False --> ReLU activation function)
        self.weights = None # Optionally default weights parameter
        self.testing_phase = False # model is in testing ot training phase (default is training mode)