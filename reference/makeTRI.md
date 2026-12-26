# Calculate a topographic roughness index (TRI) using torch

Calculate a topographic roughness index (TRI) from a digital terrain
model (DTM) using torch. Larger values indicate rougher or steeper
surfaces while a value of zero indicates a flat surface.

## Usage

``` r
makeTRI(
  dtm,
  cellSize = 1,
  roughRadius = 7,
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

  Cell size of the DTM in map units. Included for consistency with the
  other terrain functions. It does not impact the result, since the
  window is defined using a count of cells. Default is 1.

- roughRadius:

  Radius, in cells, of the circular moving window. Default is 7.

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

TRI is calculated as the mean absolute difference in elevation between
the center cell and the other cells in a circular moving window:
\$\$\mathrm{TRI} = \frac{1}{n} \sum\_{i=1}^{n} \|z_i - z_0\|\$\$ where
\\z_0\\ is the elevation of the center cell and \\z_i\\ are the
elevations of the \\n\\ cells within roughRadius cells of the center
cell, not including the center cell. This is the measure described by
Wilson et al. (2007) extended from a 3x3 window to a circular window of
any radius.

TRI is in the elevation units of the DTM. The radius is specified using
a cell count as opposed to map distance. Cells along the edge of the
raster are calculated by repeating the outermost rows and columns.

## References

Wilson, M.F.J., O'Connell, B., Brown, C., Guinan, J.C. and Grehan, A.J.,
2007. Multiscale terrain analysis of multibeam bathymetry data for
habitat mapping on the continental slope. Marine Geodesy, 30(1-2),
pp.3-35.

## Examples

``` r
if (FALSE) { # \dontrun{
pth <- "OUTPUT PATH"
dtm <- terra::rast(paste0(pth, "dtm.tif"))
tri11 <- makeTRI(dtm,
                 cellSize=1,
                 roughRadius=11,
                 writeRaster=TRUE,
                 outName=paste0(pth, "tri11.tif"),
                 device="cuda")
} # }
```
