# Calculate topographic aspect or a related metric using torch

Calculate topographic aspect, or slope orientation, or a related metric
from a digital terrain model (DTM) using torch. Processing on the GPU
can be much faster than using base R and non-tensor-based calculations.

## Usage

``` r
makeAspect(
  dtm,
  cellSize = 1,
  flatThreshold = 1,
  mode = "aspect",
  writeRaster = FALSE,
  outName,
  device = "cpu",
  blockRows = NULL
)
```

## Arguments

- dtm:

  Input SpatRaster object representing bare earth surface elevations.

- cellSize:

  Cell size of the DTM in map units. This is not read from the raster,
  so it must be set to match the input data. Elevations should be in the
  same units. Default is 1.

- flatThreshold:

  Slope, in degrees, at or below which a cell is treated as flat.
  Default is 1.

- mode:

  "aspect", "northness", "eastness", "trasp", or "sei". Default is
  "aspect".

- writeRaster:

  TRUE or FALSE. Save output to disk. Default is FALSE.

- outName:

  Name of output raster with full file path and extension. Only required
  if writeRaster = TRUE.

- device:

  "cpu" or "cuda". Use "cuda" for GPU computation. Without using the
  GPU, the implementation will not be significantly faster than using
  non-tensor-based computation. Default is "cpu".

- blockRows:

  Number of rows to process at a time. Larger rasters are processed in
  strips to limit memory use. This does not impact the results. Smaller
  values use less memory but are slower. Default is NULL, or selected
  automatically (around 1 million cells per strip).

## Value

Single-band SpatRaster object. If writeRaster = TRUE, the raster is also
written to disk.

## Details

The rates of change in elevation toward the east (\\p\\) and north
(\\q\\) are estimated from the 3x3 window around each cell using the
method of Horn (1981). Where the elevations in the window are
\$\$\begin{array}{ccc} z_1 & z_2 & z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 &
z_9 \end{array}\$\$ with north at the top, and \\c\\ is the cell size:
\$\$p = \frac{\partial z}{\partial x} = \frac{(z_3 + 2z_6 + z_9) -
(z_1 + 2z_4 + z_7)}{8c}\$\$ \$\$q = \frac{\partial z}{\partial y} =
\frac{(z_1 + 2z_2 + z_3) - (z_7 + 2z_8 + z_9)}{8c}\$\$

Aspect is the compass direction that the slope faces (i.e., the
downslope direction) in degrees clockwise from north, where atan2(y, x)
is the two-argument arctangent: \$\$\mathrm{aspect} = \frac{180}{\pi}
\mathrm{atan2}(-p, -q)\$\$ 360 is added to values of 0 or lower, so
results are larger than 0 and no larger than 360, and slopes that face
directly north have a value of 360.

The output depends on the mode argument. Where \\A\\ is aspect in
degrees and \\S\\ is slope in degrees (see
[`makeSlope`](https://wvview.org/geodl/reference/makeSlope.md)):

- "aspect":

  Topographic aspect in degrees, \\A\\. Flat cells are coded to -1.

- "northness":

  Cosine of aspect. Ranges from -1 (south) to 1 (north). Flat cells are
  coded to 0. \$\$\mathrm{northness} = \cos\left(\frac{\pi}{180}
  A\right)\$\$

- "eastness":

  Sine of aspect. Ranges from -1 (west) to 1 (east). Flat cells are
  coded to 0. \$\$\mathrm{eastness} = \sin\left(\frac{\pi}{180}
  A\right)\$\$

- "trasp":

  Topographic radiation aspect index. Ranges from 0 (north-northeast) to
  1 (south-southwest). Flat cells are coded to 0.5. \$\$\mathrm{trasp} =
  \frac{1 - \cos\left(\frac{\pi}{180}(A - 30)\right)}{2}\$\$

- "sei":

  Site exposure index. Ranges from -S (north) to S (south). Flat cells
  are coded to 0. \$\$\mathrm{sei} = S \cos\left(\frac{\pi}{180}(A -
  180)\right)\$\$

Cells along the edge of the raster are calculated by repeating the
outermost rows and columns.

## References

Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of
the IEEE, 69(1), pp.14-47.

## Examples

``` r
if (FALSE) { # \dontrun{
pth <- "OUTPUT PATH"
dtm <- terra::rast(paste0(pth, "dtm.tif"))
aspR <- makeAspect(dtm,
                   cellSize=1,
                   flatThreshold=1,
                   mode="aspect",
                   writeRaster=TRUE,
                   outName=paste0(pth, "asp.tif"),
                   device="cuda")
} # }
```
