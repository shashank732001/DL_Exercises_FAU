from pattern import Checker
from pattern import Circle
from pattern import Spectrum
from generator import ImageGenerator

def main():
    # checkboard
    checker = Checker(resolution=100, tile_size=10)
    checker.draw()
    checker.show()

    # circle
    circle = Circle(resolution=1000, radius=100, position=(250, 500))
    circle.draw()
    circle.show()

    # color-spectrum
    spectrum = Spectrum(resolution=1000) # create a spectrum object
    spectrum.draw() # draw the spectrum
    spectrum.show() # show the spectrum
    
    # generator
    image_generator = ImageGenerator("exercise_data","Labels.json", 10, (128, 128, 3), True, True, True)
    image_generator.show()


if __name__ == "__main__":
    main()
