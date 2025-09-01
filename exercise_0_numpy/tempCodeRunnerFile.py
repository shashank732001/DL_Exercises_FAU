    # checkboard
    checker = Checker(resolution=100, tile_size=10)
    checker.draw()
    checker.show()

    # circle
    circle = Circle(resolution=100, radius=10, position=(5, 5))
    circle.draw()
    circle.show()
    circle = Circle(resolution=1000, radius=100, position=(250, 500))
    circle.draw()
    circle.show()

    # color-spectrum
    spectrum = Spectrum(resolution=10) # create a spectrum object
    spectrum.draw() # draw the spectrum
    spectrum.show() # show the spectrum