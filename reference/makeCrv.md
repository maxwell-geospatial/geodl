# Calculate surface curvature using torch

Calculate mean, profile, planform, or tangential surface curvature from
a digital terrain model (DTM) using torch. The DTM is smoothed prior to
calculating curvature to minimize the impact of local noise/variability.

## Usage

``` r
makeCrv(
  dtm,
  cellSize = 1,
  mode = "mean",
  smoothRadius = 7,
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

- mode:

  "mean", "profile", "planform", or "tangential". Default is "mean".

- smoothRadius:

  Radius, in cells, of the circular moving window used to smooth the
  DTM. Default is 7.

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

The DTM is first smoothed using the mean within a circular moving window
with a radius of smoothRadius cells. Where the smoothed elevations in
the 3x3 window around each cell are \$\$\begin{array}{ccc} z_1 & z_2 &
z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 & z_9 \end{array}\$\$ with north at
the top, and \\c\\ is the cell size, the first derivatives (\\p\\ toward
the east and \\q\\ toward the north) and second derivatives (\\r\\,
\\s\\, and \\t\\) of elevation are estimated as: \$\$p = \frac{\partial
z}{\partial x} = \frac{(z_3 + 2z_6 + z_9) - (z_1 + 2z_4 + z_7)}{8c}\$\$
\$\$q = \frac{\partial z}{\partial y} = \frac{(z_1 + 2z_2 + z_3) -
(z_7 + 2z_8 + z_9)}{8c}\$\$ \$\$r = \frac{\partial^2 z}{\partial x^2} =
\frac{z_1 + z_3 + z_4 + z_6 + z_7 + z_9 - 2(z_2 + z_5 + z_8)}{3c^2}\$\$
\$\$s = \frac{\partial^2 z}{\partial x \partial y} = \frac{z_3 + z_7 -
z_1 - z_9}{4c^2}\$\$ \$\$t = \frac{\partial^2 z}{\partial y^2} =
\frac{z_1 + z_2 + z_3 + z_7 + z_8 + z_9 - 2(z_4 + z_5 + z_6)}{3c^2}\$\$

The output depends on the mode argument:

- "mean":

  Mean curvature, or the average of profile and tangential curvature.
  \$\$\frac{(1 + q^2)r - 2pqs + (1 + p^2)t}{2(1 + p^2 + q^2)^{3/2}}\$\$

- "profile":

  Profile curvature, or curvature in the direction of maximum slope.
  \$\$\frac{p^2 r + 2pqs + q^2 t}{(p^2 + q^2)(1 + p^2 + q^2)^{3/2}}\$\$

- "planform":

  Planform curvature, or curvature of the contour line. \$\$\frac{q^2
  r - 2pqs + p^2 t}{(p^2 + q^2)^{3/2}}\$\$

- "tangential":

  Tangential curvature, or curvature of the surface perpendicular to the
  direction of maximum slope. \$\$\frac{q^2 r - 2pqs + p^2 t}{(p^2 +
  q^2)(1 + p^2 + q^2)^{1/2}}\$\$

Convex surfaces have negative values and concave surfaces have positive
values. Curvatures are in units of 1/map units. Planform and tangential
curvature have the same sign, but planform curvature becomes very large
on gentle slopes. Profile, planform, and tangential curvature are not
defined for a level surface and are assigned a value of 0. A very small
constant (1e-12) is added to their denominators to avoid dividing by
zero. Cells along the edge of the raster are calculated by repeating the
outermost rows and columns.

## References

Schmidt, J., Evans, I.S. and Brinkmann, J., 2003. Comparison of
polynomial models for land surface curvature calculation. International
Journal of Geographical Information Science, 17(8), pp.797-814.

## Examples

``` r
if (FALSE) { # \dontrun{
pth <- "OUTPUT PATH"
dtm <- terra::rast(paste0(pth, "dtm.tif"))
crvPro7 <- makeCrv(dtm,
                   cellSize=1,
                   mode="profile",
                   smoothRadius=7,
                   writeRaster=TRUE,
                   outName=paste0(pth, "crvPro7.tif"),
                   device="cuda")
} # }
```
