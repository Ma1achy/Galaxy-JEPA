# EXP-0164 · Shared angular aperture for the H II cross-scale test

Compare the native signed single-root data of [EXP-0157](../EXP-0157/README.md) and [EXP-0161](../EXP-0161/README.md). Both fixed orthographic poses use the same pan, scale constant, view basis and viewport dimensions. Their pixel-per-angle ratio is 48/5. Define a shared central angular rectangle by the 48× field of view. Two nested central rectangles take 80% and 65% of that width and height. Sum each signed contribution with exact fractional overlap of its pixel cells and the chosen footprint. Use the stock root sum in the same view and aperture as the denominator. This compares the relative effect of the repair without requiring the two sampling scales to share units or pixel counts.

The 5× stock-minus-removal root contribution has no changed pixels on the frame boundary. The 48× support intersects the perimeter at 1,275 pixels. With the shared viewport, the 5× aperture contains about 96% of its full captured stock root flux. The 48× in-viewport result cannot be treated as its entire root integral.

| Shared viewport fraction per side | F657N 5× compatibility change | F657N 48× | F814W 5× | F814W 48× |
| --- | ---: | ---: | ---: | ---: |
| 100% | −2.431% | +0.373% | −2.609% | −0.258% |
| 80% | −2.560% | +0.244% | −2.747% | −0.396% |
| 65% | −3.175% | −0.420% | −3.413% | −1.107% |

The two views differ in this diagnostic even within the same angular footprint. The sign of the 48× F657N change depends on the aperture, which argues against describing it as a universal brightening. Different effective profile sizes, sampling, support and native midpoint transport still vary between the two views. These controls do not isolate a single cause or validate a scientific renderer change. All saved stock/restored arrays and per-pose optical depths match exactly. No new GPU or protected data were used.

## Replay

Unpack the compressed inputs from EXP-0157 and EXP-0161 beside their respective `root-witness.json` and `raw-sha256.txt`. Run `python footprint.py EXP0157_DIR EXP0161_DIR > report.json` with NumPy. The script checks every used raw buffer digest and the camera and source match before measuring.
