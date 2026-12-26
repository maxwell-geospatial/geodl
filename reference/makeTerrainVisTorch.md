# Make a three-band terrain stack using torch

Create a three-band raster stack from a digital terrain model (DTM) of
bare earth surface elevations using torch. This implementation is faster
than the terra-based implementation
([`makeTerrainVisTerra`](https://wvview.org/geodl/reference/makeTerrainVisTerra.md)),
especially when using GPU-based computation.

## Usage

``` r
makeTerrainVisTorch(
  dtm,
  cellSize = 1,
  innerRadius = 2,
  outerRadius = 10,
  hsRadius = 50,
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

- innerRadius:

  Inner radius, in cells, of annulus moving window used for local TPI
  calculation. Default is 2.

- outerRadius:

  Outer radius, in cells, of annulus moving window used for local TPI
  calculation. Default is 10.

- hsRadius:

  Radius, in cells, of circular moving window used for hillslope TPI
  calculation. Default is 50.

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

Three-band SpatRaster object. If writeRaster = TRUE, the raster is also
written to disk.

## Details

The bands are rescaled to a range of 0 to 1 and provided in floating
point:

1.  Hillslope-scale topographic position index (TPI), calculated using a
    circular moving window with a radius of hsRadius: \$\$b_1 =
    \frac{\mathrm{clamp}(\mathrm{TPI}\_{hs}, -10, 10) + 10}{20}\$\$

2.  Square root of slope in degrees: \$\$b_2 =
    \frac{\mathrm{clamp}(\sqrt{\mathrm{slope}}, 0, 10)}{10}\$\$

3.  Local-scale TPI, calculated using an annulus moving window with
    radii of innerRadius and outerRadius: \$\$b_3 =
    \frac{\mathrm{clamp}(\mathrm{TPI}\_{local}, -10, 10) + 10}{20}\$\$

Here, clamp(x, a, b) sets values lower than a to a and values larger
than b to b. TPI is the elevation of the center cell (\\z_0\\) minus the
mean elevation of the \\n\\ cells in the window (\\z_i\\):
\$\$\mathrm{TPI} = z_0 - \frac{1}{n} \sum\_{i=1}^{n} z_i\$\$ Slope is
calculated from the rates of change in elevation toward the east (\\p\\)
and north (\\q\\) estimated using the method of Horn (1981):
\$\$\mathrm{slope} = \frac{180}{\pi} \arctan\left(\sqrt{p^2 +
q^2}\right)\$\$ See
[`makeSlope`](https://wvview.org/geodl/reference/makeSlope.md) and
[`makeTPI`](https://wvview.org/geodl/reference/makeTPI.md) for more
details. Radii are specified using cell counts, unlike
[`makeTerrainVisTerra`](https://wvview.org/geodl/reference/makeTerrainVisTerra.md),
which uses map units. The results of the two functions are comparable
when the cell size is 1. Cells along the edge of the raster are
calculated by repeating the outermost rows and columns.

The clamping range for TPI assumes that elevations are in meters. The
stack was originally proposed by William Odom of the United States
Geological Survey (USGS) and is described in Maxwell et al. (2023).

## References

Maxwell, A.E., W.E. Odom, C.M. Shobe, D.H. Doctor, M.S. Bester, and T.
Ore, 2023. Exploring the influence of input feature space on CNN-based
geomorphic feature extraction from digital terrain data, Earth and Space
Science, 10: e2023EA002845.
[doi:10.1029/2023EA002845](https://doi.org/10.1029/2023EA002845)

Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of
the IEEE, 69(1), pp.14-47.

## Examples

``` r
if (FALSE) { # \dontrun{
pth <- "OUTPUT PATH"
dtm <- terra::rast(paste0(pth, "dtm.tif"))
tVis <- makeTerrainVisTorch(dtm,
                            cellSize=1,
                            innerRadius=2,
                            outerRadius=10,
                            hsRadius=50,
                            writeRaster=TRUE,
                            outName=paste0(pth, "tVisTorch.tif"),
                            device="cuda")
} # }
```
