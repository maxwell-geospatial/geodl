# Define a terrain segmentation model

CNN-based semantic segmentation wrapper that generates LSPs from a DTM
and passes them to a user-supplied trainable segmentation model.

## Usage

``` r
defineTerrainSeg(
  segMod,
  cellSize = 1,
  spatDim = 640,
  tCrop = 64,
  doGP = FALSE,
  innerRadius = 2,
  outerRadius = 10,
  hsRadius = 50,
  smoothRadius = 11
)
```

## Arguments

- segMod:

  An already-instantiated trainable segmentation model (torch
  `nn_module`). Must accept the number of input channels produced by the
  LSP module: 6 when `doGP = FALSE`, 31 when `doGP = TRUE`.

- cellSize:

  Input resolution of DTM data in map units. Default is 1.

- spatDim:

  Spatial dimension (height = width) of the input chip in cells. Default
  is 640.

- tCrop:

  Number of rows and columns to crop from each side of the LSP output
  before passing to the segmentation model. This removes edge artifacts
  introduced by the convolution-based LSP calculations. Default is 64.

- doGP:

  Whether to compute Gaussian Pyramids of the DTM and derive LSPs at
  multiple scales. Default is FALSE. If FALSE, 6 LSPs are passed to the
  model. If TRUE, 31 LSPs are passed.

- innerRadius:

  Inner radius (cells) of the annulus window used for local TPI
  calculation. Default is 2.

- outerRadius:

  Outer radius (cells) of the annulus window used for local TPI
  calculation. Default is 10.

- hsRadius:

  Radius (cells) of the circular moving window for hillslope TPI
  calculation. Default is 50.

- smoothRadius:

  Radius (cells) of the circular moving window used to smooth the DTM
  before curvature calculations. Default is 11.

## Value

A `terrainSeg` `nn_module` wrapping the LSP pipeline and the supplied
segmentation model.

## Details

Define a CNN-based semantic segmentation model for landform extraction
or classification. The module generates land surface parameters (LSPs)
from the input DTM, crops the LSP tensor to remove edge artifacts, and
then passes the result to an externally instantiated trainable
segmentation model. The model assumes a single-band DTM of elevation
measurements as input.

When `doGP = FALSE`, the following 6 LSPs are generated, each of which
is rescaled to a range of 0 to 1. See the help for the associated
function for the formulas:

1.  Hillslope TPI
    ([`makeTPI`](https://wvview.org/geodl/reference/makeTPI.md)) using a
    circular window (hsRadius), clamped to -10 to 10.

2.  Square root of slope in degrees
    ([`makeSlope`](https://wvview.org/geodl/reference/makeSlope.md)),
    clamped to 0 to 10.

3.  Local TPI
    ([`makeTPI`](https://wvview.org/geodl/reference/makeTPI.md)) using
    an annulus window (innerRadius and outerRadius), clamped to -10 to
    10.

4.  Mean of 4 hillshades
    ([`makeHillshade`](https://wvview.org/geodl/reference/makeHillshade.md))
    illuminated from the north, east, south, and west with a sun
    altitude of 45 degrees.

5.  Profile curvature
    ([`makeCrv`](https://wvview.org/geodl/reference/makeCrv.md)),
    clamped to -0.1 to 0.1.

6.  Planform curvature
    ([`makeCrv`](https://wvview.org/geodl/reference/makeCrv.md)),
    clamped to -0.1 to 0.1.

When `doGP = TRUE`, LSPs 2 through 6 are also calculated from each of 5
levels of a Gaussian pyramid of the DTM for a total of 31 LSPs.

The segmentation model supplied via `segMod` must be instantiated with
an `inChn` value equal to the number of LSPs (6 or 31). It receives
chips with a height and width of spatDim - 2 \* tCrop, so this size must
be supported by the model. The predictions also have this size, so the
masks must be cropped by `tCrop` when calculating the loss and
assessment metrics (e.g., using the cropFactorMsk argument).
