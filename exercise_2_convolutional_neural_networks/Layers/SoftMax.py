import numpy as np

# SoftMax activation function is used to transform the logits (= the output of the network)
# into a probability distribution. Therefore, softmax is typically used for classification tasks
class SoftMax:
    def __init__(self):
        self.trainable = False  # SoftMax is not trainable --> no weights
    def forward(self, input_tensor): # see exercises/1_BasicFramework.pdf (p.14-15)               
        # create numerical stability by shifting x_k (= the input score for class k) by the maximum value of the input_tensor for that class
        x_snake = input_tensor - np.max(input_tensor, axis=1, keepdims=True,) # x̃_k = x_k - max(x) | for numerical stability (else exp(x) would lead to big numbers) | axis=1 (= per row --> for each batch), keepdims=True (= compress columns to one column) (s. BasicFramework.pdf, p.15)
        # calculate the exponentials of the shifted input_tensor
        exp_values = np.exp(x_snake)
        # calculate the sum of the exponentials for each row (= axis = 1) (= each batch's inputs)
        exp_values_sum = np.sum(exp_values, axis=1, keepdims=True)
        # calculate the output probabilities for each class
        self.output = exp_values / exp_values_sum # ŷ_k = exp(x̃_k) / ∑^N exp(x̃_j) [with N = number of classes]| normalize the exponentials to get probabilities (s. 1_BasicFramework.pdf, p.14, formula (13))
        return self.output
    
    def backward(self, error_tensor): # see exercises/1_BasicFramework.pdf (p.16)     
        # build sum of error_tensor multiplied by output for each class
        sum = np.sum(error_tensor * self.output, axis=1, keepdims=True) # ∑^N E_n,j * ŷ_j | axis=1 (= per row --> for each batch), keepdims=True (= compress columns to one column)
        # apply the softmax backward formula
        previous_error_tensor = self.output * (error_tensor - sum)  # E_n-1,j = ŷ_j * (E_n,j - ∑^N E_n,k * ŷ_k) [with N = number of classes] (s. 1_BasicFramework.pdf, p.16, formula (14))
        return previous_error_tensor