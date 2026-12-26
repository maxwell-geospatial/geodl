# Calculate a hillshade using torch

Calculate a hillshade from a digital terrain model (DTM) using torch.
The user can specify an illuminating position using an azimuth and
altitude or generate a multidirectional hillshade.

## Usage

``` r
makeHillshade(
  dtm,
  cellSize = 1,
  sunAzimuth = 315,
  sunAltitude = 45,
  doMD = FALSE,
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

- sunAzimuth:

  Direction of illuminating source as a compass direction in degrees.
  Ignored if doMD = TRUE. Default is 315 degrees or northwest.

- sunAltitude:

  Angle of illuminating source above the horizon from 0 degrees
  (horizon) to 90 degrees (zenith). Default is 45 degrees.

- doMD:

  TRUE or FALSE. Whether or not to generate a multidirectional
  hillshade. Default is FALSE.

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

Where \\S\\ is slope (\\\arctan\sqrt{p^2 + q^2}\\), \\A\\ is aspect
(\\\mathrm{atan2}(-p, -q)\\), \\Z\\ is the solar zenith angle (90
degrees minus sunAltitude), and \\\phi\\ is sunAzimuth, with all angles
converted to radians, the hillshade is calculated as: \$\$H(\phi) = 255
\left(\cos Z \cos S + \sin Z \sin S \cos(\phi - A)\right)\$\$

If doMD = TRUE, a multidirectional hillshade is calculated as a weighted
average of hillshades illuminated from the north, northwest, west, and
southeast, with the northwest given double weight. sunAzimuth is
ignored, while sunAltitude is used for all directions: \$\$H\_{MD} =
\frac{H(360) + 2H(315) + H(270) + H(135)}{5}\$\$

In both cases, the result is clamped to a range of 0 (dark) to 255
(bright). Cells along the edge of the raster are calculated by repeating
the outermost rows and columns.

## References

Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of
the IEEE, 69(1), pp.14-47.

## Examples

``` r
if (FALSE) { # \dontrun{
pth <- "OUTPUT PATH"
dtm <- terra::rast(paste0(pth, "dtm.tif"))
hsR <- makeHillshade(dtm,
                     cellSize=1,
                     sunAzimuth=315,
                     sunAltitude=45,
                     doMD=FALSE,
                     writeRaster=TRUE,
                     outName=paste0(pth, "hs.tif"),
                     device="cuda")
} # }
```
