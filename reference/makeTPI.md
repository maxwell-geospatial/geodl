# Calculate a topographic position index (TPI) using torch

Calculate a topographic position index (TPI) from a digital terrain
model (DTM) using torch. Large, positive values indicate local
topographic high points while large, negative values indicate
topographic low points. Values near zero indicate flat areas or uniform
slopes. Larger windows can characterize the hillslope position of a cell
while smaller windows can capture local topographic variability.

## Usage

``` r
makeTPI(
  dtm,
  cellSize = 1,
  innerRadius = 2,
  outerRadius = 10,
  mode = "circle",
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

- innerRadius:

  Inner radius, in cells, when using an annulus moving window. Ignored
  if mode = "circle". Default is 2.

- outerRadius:

  Outer radius, in cells, when using a circle or annulus moving window.
  Default is 10.

- mode:

  Either "circle" or "annulus". Default is "circle".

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

TPI is calculated as the center cell elevation minus the mean elevation
in a local moving window: \$\$\mathrm{TPI} = z_0 - \frac{1}{n}
\sum\_{i=1}^{n} z_i\$\$ where \\z_0\\ is the elevation of the center
cell and \\z_i\\ are the elevations of the \\n\\ cells in the window.
Where \\d_i\\ is the distance from the center cell in cells, the window
includes the following cells:

- mode = "circle": \\d_i \le\\ outerRadius. The center cell is included
  in the mean.

- mode = "annulus": innerRadius \\\le d_i \le\\ outerRadius.

TPI is in the elevation units of the DTM. Radii are specified using cell
counts as opposed to map distance. Cells along the edge of the raster
are calculated by repeating the outermost rows and columns.

## Examples

``` r
if (FALSE) { # \dontrun{
pth <- "OUTPUT PATH"
dtm <- terra::rast(paste0(pth, "dtm.tif"))
tpiA3_11 <- makeTPI(dtm,
                    cellSize=1,
                    innerRadius=3,
                    outerRadius=11,
                    mode="annulus",
                    writeRaster=TRUE,
                    outName=paste0(pth, "tpiA3_11.tif"),
                    device="cuda")
} # }
```
