import numpy as np
from Layers.Base import BaseLayer


class Pooling(BaseLayer):
    def __init__(self, stride_shape, pooling_shape):
        super().__init__()
        self.stride_shape = stride_shape
        self.pooling_shape = pooling_shape

    def forward(self, input_tensor):
        self.prev_shape = input_tensor.shape # saving it for the backward pass
        """
        b: batch size (number of samples)
        c: number of channels (e.g., RGB = 3)
        y: input height (rows)
        x: input width (columns)
        
        stride_y, stride_x: stride (step) for moving the pooling window vertically/horizontally.
        pool_y, pool_x: size of the pooling window.
        """
        b,c,y,x = input_tensor.shape
        stride_y, stride_x = int(self.stride_shape[0]),int(self.stride_shape[1])
        pool_y, pool_x = int(self.pooling_shape[0]),int(self.pooling_shape[1])
        out_height = int(np.ceil((y - pool_y + 1) / stride_y))
        out_width = int(np.ceil((x - pool_x + 1) / stride_x))


        """
        output_tensor: stores max value for each pool window.
        self.x_pooled, self.y_pooled: store the position of the max value for each pooling in specific direction.
        """
        output_tensor = np.zeros((b,c, out_height, out_width))
        self.x_pooled = np.zeros((b,c, out_height, out_width), dtype=int)
        self.y_pooled = np.zeros((b,c, out_height, out_width), dtype=int)

        # m = -1
        # for i in range(0, y - pool_y + 1, stride_y):
        #     m += 1
        #     n = -1
        #     for j in range(0, x - pool_x + 1, stride_x):
        for m, i in enumerate(range(0, y - pool_y + 1, stride_y)):
            for n, j in enumerate(range(0, x - pool_x + 1, stride_x)):
                temp = input_tensor[:, :, i:i + pool_y, j:j + pool_x].reshape(b,c, -1) # getting pooling window and then merging last two params eg ypool and xpool into ypool * xpool
                output_pos = np.argmax(temp, axis=2) # gets the index of the max value for each batch and channel

                """
                for a 2x3 window:

                    0	1	2
                0	10	15	7
                1	3	20	4
                
                If we flatten this window in row-major order, you get: [10, 15, 7, 3, 20, 4]
                Suppose the max is 20, at index 4 in this flattened array.
                Converting flat index to 2D coordinates
                Suppose the window shape is (rows, cols) = (2, 3):
                
                Index (in flattened array):
                Row (out_x): output_pos // pool_x (integer division)
                Column (out_y): output_pos % pool_x (modulo)
                
                output_pos = 4
                pool_x = 3
                out_x = 4 // 3 = 1 → Row 1
                out_y = 4 % 3 = 1 → Col 1
                So, index 4 in the flat array corresponds to position (row 1, col 1) in the 2D window, which is correct (20 is at position (1, 1)).
                """
                row_index = output_pos // pool_x  # row_index
                col_index = output_pos % pool_x
                self.x_pooled[:, :, m, n] = col_index #row index within this window, so this will go with y in backward
                self.y_pooled[:, :, m, n] = row_index #col index within this window, so this will go with x in backward

                """
                temp: Shape (b, c, pool_y*pool_x) — each pooling window flattened.
                np.moveaxis(temp, 2, 0): Shape (pool_y*pool_x, b, c) — makes the axis of the pooling region first(this is expected by np.choose).
                np.choose(output_pos, ...): For each (b, c), selects the max value from their window for position (m, n).
                """
                output_tensor[:, :, m, n] = np.choose(output_pos, np.moveaxis(temp, 2, 0))
        return output_tensor

    def backward(self, error_tensor):
        return_tensor = np.zeros(self.prev_shape) # initializing with zeros with same shape stored in forward
        for b in range(self.y_pooled.shape[0]): # this can either x_pooled or y_pooled, coz batch and channel for the both same
            for c in range(self.y_pooled.shape[1]): # even this
                for i in range(self.y_pooled.shape[2]):
                    for j in range(self.y_pooled.shape[3]):
                        """
                        To get the exact spot of the max value in the input, 
                        we take where the pooling window started and add the offset where we found the max inside that window
                        
                        The max row in the window (x_pooled) gets added to the y index.
                        The max col in the window (y_pooled) gets added to the x index.
                        """
                        return_tensor[
                            b, c, i * self.stride_shape[0] + self.y_pooled[b, c, i, j], j * self.stride_shape[1] + self.x_pooled[b, c, i, j]] += error_tensor[b, c, i, j]
        return return_tensor