#' Define chip locations for dynamic generation
#'
#' Generate a vector point sf object of chip center locations for use with defineDynamicSegDataSet().
#'
#' Requires an input vector point object defining chip center locations, an input vector polygon object
#' of reference features used to generate segmentation masks, a boundary extent, and the path and name
#' of the associated raster predictor variables. Note that the raster predictor variable must cover the
#' full spatial extent defined by the extent object. If not, a smaller extent should be defined for
#' which predictor variables are available.
#'
#' The input point layer must contain a "code" column of numeric class codes and a "class" column of
#' text class names. The input polygon feature layer is used to generate the masks and must contain a
#' "code" column of numeric class codes. Cells that are not inside of a polygon are assigned a code of 0.
#'
#' The extent can be cropped to avoid generating chips without a full set of cells available. We recommend
#' cropping by at least half of the width of the chips in map units. For example, chips with a size of 512 cells
#' and a cell size of 2 m are 1,024 m wide, so the extent should be cropped by at least 512 m.
#'
#' The function returns an sf dataframe with a unique chip number ("chipID"), class name ("class"), class numeric code ("code"), path to the
#' image or predictor variables ("imgPth"), name of the image or predictor variables ("imgName"), the
#' path to the input point layer ("pntPth"), the file name of the input point layer ("pntName"), the
#' path to the input polygon features ("featPth"), the file name of the input polygon features
#' ("featName"), the file path to the extent ("extentPth"), the file name for the extent ("extentName"),
#' and the point geometry ("geometry").
#'
#' @param pntPth Full folder path or relative path to vector point layer defining chip centers. Must
#' include final forward slash.
#' @param pntName File name of point layer including file extension. Must contain "code" (numeric class
#' code) and "class" (text class name) columns.
#' @param featPth Full folder path or relative path to vector polygon features used as the mask source.
#' Must include final forward slash.
#' @param featName File name of polygon feature layer including file extension. Must contain a "code"
#' (numeric class code) column.
#' @param extentPth Full folder path or relative path to vector extent. Must include final forward slash.
#' @param extentName File name of extent including file extension.
#' @param extentCrop Distance, in map units, by which to shrink the extent inward to avoid edge effects.
#' The sign is ignored, so 50 and -50 both crop the extent by 50. We recommend at least half of the width
#' of the chips in map units to avoid chips with NA cells. Default is 50. Use 0 for no cropping.
#' @param imgPth Path to image or predictor variable raster data. Must include the final forward slash.
#' @param imgName File name of image or predictor variable raster data including file extension.
#' @param doBackground TRUE or FALSE. Whether or not to add randomly selected background locations. Default is FALSE.
#' @param backgroundCnt Number of background locations to select. Only required if doBackground = TRUE.
#' @param backgroundDist Minimum allowed distance, in map units, between randomly selected background
#' locations and reference features. Locations inside of features are never selected.
#' Only required if doBackground = TRUE.
#' @param useSeed TRUE or FALSE. Whether or not to set a random seed for replicability. Default is FALSE.
#' @param seed Random seed value. Only required if useSeed = TRUE.
#' @param doShuffle TRUE or FALSE. Whether or not to shuffle the rows in the resulting table. Default is FALSE.
#' @importFrom graphics layout par
#' @importFrom stats rnorm
#' @return sf dataframe object of center locations for chip creation with associated information as attributes.
#' @export
makeDynamicChipsSF <- function(pntPth,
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
                               doShuffle = FALSE){

  inPnt  <- sf::st_read(paste0(pntPth, pntName), quiet=TRUE) |>
    dplyr::select(code, class) |>
    sf::st_cast("POINT")
  # Geometry column name varies by file format (e.g., "geom" for GeoPackages)
  sf::st_geometry(inPnt) <- "geometry"
  sf::st_agr(inPnt) <- "constant"

  extent <- sf::st_read(paste0(extentPth, extentName), quiet=TRUE) |>
    sf::st_geometry() |>
    sf::st_union()

  # Negative buffer shrinks the extent; abs() so that either sign crops
  if(extentCrop != 0){
    bndB <- sf::st_buffer(extent, -abs(extentCrop))
    if(all(sf::st_is_empty(bndB))) stop("No area remains after cropping the extent by extentCrop.")
  }else{
    bndB <- extent
  }

  # Clip input points to the (optionally cropped) study extent
  vC <- sf::st_intersection(inPnt, bndB)

  if(doBackground == TRUE){
    if(useSeed == TRUE){
      set.seed(seed)
    }

    feats <- sf::st_read(paste0(featPth, featName), quiet=TRUE) |> sf::st_geometry()
    if(sf::st_crs(feats) != sf::st_crs(bndB)) feats <- sf::st_transform(feats, sf::st_crs(bndB))

    # Sample until enough points are far enough away from the reference features
    rndPts <- NULL
    for(i in 1:25){
      cand <- sf::st_sample(bndB, size = backgroundCnt*4) |> sf::st_cast("POINT")
      nearFeat <- lengths(sf::st_is_within_distance(cand, feats, dist = backgroundDist)) > 0
      cand <- cand[!nearFeat]
      rndPts <- if(is.null(rndPts)) cand else c(rndPts, cand)
      if(length(rndPts) >= backgroundCnt) break
    }
    if(length(rndPts) < backgroundCnt){
      warning("Only ", length(rndPts), " of ", backgroundCnt, " background locations could be placed at ",
              "least ", backgroundDist, " map units from the reference features.")
    }

    if(length(rndPts) > 0){
      rndPts <- sf::st_sf(geometry = rndPts[seq_len(min(backgroundCnt, length(rndPts)))]) |>
        dplyr::mutate(class = "Background", code = 0)
      vC <- dplyr::bind_rows(vC, rndPts)
    }
  }

  vC <- vC |>
    dplyr::mutate(imgPth     = imgPth,
                  imgName    = imgName,
                  pntPth     = pntPth,
                  pntName    = pntName,
                  featPth    = featPth,
                  featName   = featName,
                  extentPth  = extentPth,
                  extentName = extentName) |>
    dplyr::select(class,
                  code,
                  imgPth,
                  imgName,
                  pntPth,
                  pntName,
                  featPth,
                  featName,
                  extentPth,
                  extentName,
                  geometry)

  if(doShuffle == TRUE){
    vC <- vC |> dplyr::sample_frac(1, replace=FALSE)
  }

  vC <- vC |>
    dplyr::mutate(chipID = dplyr::row_number()) |>
    dplyr::select(chipID, dplyr::everything())

  return(vC)
}
