import numpy as np
import matplotlib.pyplot as plt

# attributes:
# resolution: defines the number of pixels in each dimensions (picture that displays the checkerboard)
# tile_size: defines the amount of pixels an individual tile has in each dimension
class Checker:
    def __init__(self, resolution, tile_size):
        # check if the resolution is a multiple of at least two times the tile size
        if resolution % (2*tile_size) != 0:
            raise ValueError("resolution must be a multiple of tile size.")
        self.resolution = resolution
        self.tile_size = tile_size
        self.output = None
    def draw(self):
        num_tiles = self.resolution // self.tile_size
        col_tiles = np.arange(num_tiles)
        row_tiles = col_tiles.reshape(num_tiles, 1)

        """ 
        keeping this for reference 
        col_tiles + row_tiles is done after broadcasting row and col matrices
        col = [ [0,1,2] , [0,1,2], [0,1,2] ]
        row = [ [ 0,0,0], [1,1,1], [2,2,2] ]
        
        now added so it becomes [ [0,1,2], [1,2,3], [2,3,4] ]
        """
        grid = (col_tiles + row_tiles) % 2
        final_grid = np.kron(grid, np.ones((self.tile_size,self.tile_size)))
        
        self.output = final_grid    # hand over the pattern to the output
        return self.output.copy()   # return the pattern

    def show(self):
        # check if the pattern is drawn
        if self.output is None:
            raise ValueError("no pattern drawn yet: call draw() first.")
        plt.axis('off') # turn off x- and y-axis
        plt.imshow(self.output, cmap='gray')
        plt.show()

# attributes:
# resolution: defines the number of pixels in each dimensions (picture that displays the circle)
# radius: defines the radius of the circle
# position: tuple that defines the x- and y- coordinate of the circle center in the image
class Circle:
    def __init__(self, resolution, radius, position):
        self.resolution = resolution
        self.radius = radius
        self.position = position
        self.output = None
    def draw(self):
        pattern = np.zeros([self.resolution, self.resolution])  # create a 2D array of zeros

        # coordinate-system-definition:
        #
        #   |------------> x-axis
        #   |
        #   |
        #   |
        #   v
        #   y-axis

        x, y = np.meshgrid(np.arange(self.resolution), np.arange(self.resolution))
        distances = np.sqrt((x - self.position[0])**2 + (y - self.position[1])**2) # calculate the distance of each pixel to the center of the circle
        circle_points = distances <= self.radius # check if the distance is smaller than the radius
        pattern[circle_points] = 1
                    
        self.output = pattern # hand over the pattern to the output
        return self.output.copy()   # return the pattern
    def show(self):
        # check if the pattern is drawn
        if self.output is None:
            raise ValueError("no pattern drawn yet: call draw() first.")
        plt.axis('off') # turn off x- and y-axis
        plt.imshow(self.output, cmap='gray')
        plt.show()

# attributes:
# resolution: defines the number of pixels in each dimensions (picture that displays the color-spectrum)
class Spectrum:
    def __init__(self, resolution):
        self.resolution = resolution
        self.output = None
    def draw(self):
        # colors in corners of the function
        top_left     = np.array([0, 0, 1])  # blue
        top_right    = np.array([1, 0, 0])  # red
        bottom_left  = np.array([0, 1, 1])  # cyan
        bottom_right = np.array([1, 1, 0])  # yellow

        x, y = np.meshgrid(np.linspace(0, 1, self.resolution), np.linspace(0, 1, self.resolution))
        # interpolate between all corners with all colors
        red = ((1 - x) * (1 - y) * top_left[0] +
               x * (1 - y) * top_right[0] +
               (1 - x) * y * bottom_left[0] +
               x * y * bottom_right[0])
        
        green = ((1 - x) * (1 - y) * top_left[1] +
               x * (1 - y) * top_right[1] +
               (1 - x) * y * bottom_left[1] +
               x * y * bottom_right[1])
        
        blue = ((1 - x) * (1 - y) * top_left[2] +
               x * (1 - y) * top_right[2] +
               (1 - x) * y * bottom_left[2] +
               x * y * bottom_right[2])
        
        # create final pattern
        pattern = np.zeros([self.resolution, self.resolution, 3])
        pattern[:,:, 0] = red
        pattern[:,:, 1] = green
        pattern[:,:, 2] = blue

        self.output = pattern # hand over the pattern to the output
        return self.output.copy()   # return the pattern
    def show(self):
        # check if the pattern is drawn
        if self.output is None:
            raise ValueError("no pattern drawn yet: call draw() first.")
        plt.axis('off')
        plt.imshow(self.output)
        plt.show()