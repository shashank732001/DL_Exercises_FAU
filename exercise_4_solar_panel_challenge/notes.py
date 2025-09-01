"""
challenge: solar-panel-defect-detection
---------------------------------------

Types of defects:
-----------------
1. Cracks
    - small cracks (a few pixels)
    - large cracks
    --> spatial, feature (by analyzing data): lines
2. Inactive regions
    --> spatial, feature (by analyzing data): black spots

Data:
-----
- in data.csv --> src to images in each row
    e.g. images/cellXXXX.png;A;B
        --> A element of 0 or 1 (0: no crack, 1: crack)
        --> B element of 0 or 1 (0: active cell, 1: inactive cell)

        images/cell0203.png;0;1 --> no crack, inactive
        images/cell1623.png;0;1 --> no crack, inactive
        images/cell1976.png;0;1 --> no crack, inactive

        images/cell0249.png;1;1 --> crack, inactive

        images/cell0614.png;1;0 --> crack, active

        images/cell0718.png;0;0 --> no crack, active
        images/cell0813.png;0;0 --> no crack, active
- in images/... --> the final images

Remote connection to CIP pool:
------------------------------
ssh loginname@hostname
e.g. hostname = cip1e3.cip.cs.fau.de

more information:
Remote-Connection: https://wwwcip.informatik.uni-erlangen.de/documentation/xpra.de.html
Set up environment with Conda: https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#creating-an-environment-from-an-environment-yml-file
XPRA for Desktop: https://xpra.org/index.html
    cmd:
    open remote-Desktop: xpra start-desktop ssh://deinlogin@host/ --start-child=xfce4-session --exit-with-children
"""