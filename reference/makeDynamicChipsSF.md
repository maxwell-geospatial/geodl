# Define chip locations for dynamic generation

Generate a vector point sf object of chip center locations for use with
defineDynamicSegDataSet().

## Usage

``` r
makeDynamicChipsSF(
  pntPth,
  pntName,
  featPth,
  featName,
  extentPth,
  extentName,
  extentCrop = 50,
  imgPth,
  imgName,
  doBackground = FALSE,
  backgroundCnt,
  backgroundDist,
  useSeed = FALSE,
  seed,
  doShuffle = FALSE
)
```

## Arguments

- pntPth:

  Full folder path or relative path to vector point layer defining chip
  centers. Must include final forward slash.

- pntName:

  File name of point layer including file extension. Must contain "code"
  (numeric class code) and "class" (text class name) columns.

- featPth:

  Full folder path or relative path to vector polygon features used as
  the mask source. Must include final forward slash.

- featName:

  File name of polygon feature layer including file extension. Must
  contain a "code" (numeric class code) column.

- extentPth:

  Full folder path or relative path to vector extent. Must include final
  forward slash.

- extentName:

  File name of extent including file extension.

- extentCrop:

  Distance, in map units, by which to shrink the extent inward to avoid
  edge effects. The sign is ignored, so 50 and -50 both crop the extent
  by 50. We recommend at least half of the width of the chips in map
  units to avoid chips with NA cells. Default is 50. Use 0 for no
  cropping.

- imgPth:

  Path to image or predictor variable raster data. Must include the
  final forward slash.

- imgName:

  File name of image or predictor variable raster data including file
  extension.

- doBackground:

  TRUE or FALSE. Whether or not to add randomly selected background
  locations. Default is FALSE.

- backgroundCnt:

  Number of background locations to select. Only required if
  doBackground = TRUE.

- backgroundDist:

  Minimum allowed distance, in map units, between randomly selected
  background locations and reference features. Locations inside of
  features are never selected. Only required if doBackground = TRUE.

- useSeed:

  TRUE or FALSE. Whether or not to set a random seed for replicability.
  Default is FALSE.

- seed:

  Random seed value. Only required if useSeed = TRUE.

- doShuffle:

  TRUE or FALSE. Whether or not to shuffle the rows in the resulting
  table. Default is FALSE.

## Value

sf dataframe object of center locations for chip creation with
associated information as attributes.

## Details

Requires an input vector point object defining chip center locations, an
input vector polygon object of reference features used to generate
segmentation masks, a boundary extent, and the path and name of the
associated raster predictor variables. Note that the raster predictor
variable must cover the full spatial extent defined by the extent
object. If not, a smaller extent should be defined for which predictor
variables are available.

The input point layer must contain a "code" column of numeric class
codes and a "class" column of text class names. The input polygon
feature layer is used to generate the masks and must contain a "code"
column of numeric class codes. Cells that are not inside of a polygon
are assigned a code of 0.

The extent can be cropped to avoid generating chips without a full set
of cells available. We recommend cropping by at least half of the width
of the chips in map units. For example, chips with a size of 512 cells
and a cell size of 2 m are 1,024 m wide, so the extent should be cropped
by at least 512 m.

The function returns an sf dataframe with a unique chip number
("chipID"), class name ("class"), class numeric code ("code"), path to
the image or predictor variables ("imgPth"), name of the image or
predictor variables ("imgName"), the path to the input point layer
("pntPth"), the file name of the input point layer ("pntName"), the path
to the input polygon features ("featPth"), the file name of the input
polygon features ("featName"), the file path to the extent
("extentPth"), the file name for the extent ("extentName"), and the
point geometry ("geometry").
