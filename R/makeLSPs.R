# Internal helper: convolution with edge cells replicated outward. Zero padding
# would create an artificial cliff around the border of the terrain model.
.padConv <- function(x, kernel, pad) {
  torch::nnf_conv2d(torch::nnf_pad(x, rep(pad, 4), mode = "replicate"), kernel)
}

# Internal helper: apply a terrain module to a DTM in strips of rows so that memory
# use depends on the strip size as opposed to the size of the raster. Each strip is
# read with "halo" extra rows above and below, which are removed from the result.
# halo must be at least the total radius of the module's moving windows.
.applyTerrain <- function(dtm, module, halo, nOut = 1, blockRows = NULL,
                          writeRaster = FALSE, outName, device = "cpu") {
  if (terra::nlyr(dtm) != 1) stop("dtm must have a single band.")
  nr <- terra::nrow(dtm)
  nc <- terra::ncol(dtm)

  if (is.null(blockRows)) {
    # Around 1 million cells per strip, but tall enough that the halo does not dominate
    blockRows <- max(ceiling(1e6 / nc), 4 * halo)
  } else if (!is.numeric(blockRows) || length(blockRows) != 1 || is.na(blockRows) || blockRows < 1) {
    stop("blockRows must be a single positive number.")
  }
  blockRows <- min(floor(blockRows), nr)
  starts <- seq(1, nr, by = blockRows)

  out <- terra::rast(nrows = nr, ncols = nc, nlyrs = nOut,
                     extent = terra::ext(dtm), crs = terra::crs(dtm))

  module <- module$to(device = device)

  terra::readStart(dtm)
  on.exit(terra::readStop(dtm), add = TRUE)

  # Without a file name, terra uses memory or a temporary file, depending on size
  terra::writeStart(out, if (writeRaster) outName else "", overwrite = TRUE)
  writing <- TRUE
  on.exit(if (writing) try(terra::writeStop(out), silent = TRUE), add = TRUE)

  pending <- 0
  for (r1 in starts) {
    n    <- min(blockRows, nr - r1 + 1)
    top  <- min(halo, r1 - 1)
    bot  <- min(halo, nr - (r1 + n - 1))
    vals <- terra::readValues(dtm, row = r1 - top, nrows = n + top + bot)

    # terra provides values in row-major order
    # Missing cells in integer data are only passed on correctly as doubles
    x <- torch::torch_tensor(matrix(as.double(vals), nrow = nc), dtype = torch::torch_float32())
    x <- x$t()$unsqueeze(1)$contiguous()$to(device = device)
    torch::with_no_grad({
      res <- module(x)$narrow(2, top + 1, n)$contiguous()$flatten()$cpu()
    })
    terra::writeValues(out, as.numeric(res), r1, n)

    # Tensors are only released once R collects them. Collecting is slow relative to
    # processing a small strip, so wait until enough cells have been processed.
    pending <- pending + length(vals)
    if (length(starts) > 1 && pending >= 1e6) {
      rm(vals, x, res)
      gc(verbose = FALSE)
      pending <- 0
    }
  }

  writing <- FALSE
  terra::writeStop(out)
}

compute_aspect <- function(dx, dy) {
  # Case 1: When dx is non-zero
  aspect_rad_nonzero <- torch::torch_atan2(dy, -dx)
  aspect_rad_nonzero <- torch::torch_where(aspect_rad_nonzero < 0,
                                    aspect_rad_nonzero + (2 * pi),
                                    aspect_rad_nonzero)

  # Case 2: When dx is zero:
  #   If dy > 0 then aspect = pi/2,
  #   else if dy < 0 then aspect = 2*pi - pi/2,
  #   else (if dy == 0) then we set aspect = 0.
  aspect_rad_zero <- torch::torch_where(dy > 0,
                                 torch::torch_tensor(pi / 2, dtype = torch::torch_float()),
                                 torch::torch_where(dy < 0,
                                             torch::torch_tensor(2 * pi - pi / 2, dtype = torch::torch_float()),
                                             torch::torch_tensor(0, dtype = torch::torch_float())))

  # Combine the two cases:
  # When dx is non-zero, use aspect_rad_nonzero;
  # when dx equals zero, use aspect_rad_zero.
  aspect_rad <- torch::torch_where(dx != 0, aspect_rad_nonzero, aspect_rad_zero)

  return(aspect_rad)
}


# Slope -------------------------------------------------------------------

makeSlopeModule <- torch::nn_module(
  "TopographicSlope",

  initialize = function(cellSize=1) {
    #
    # 0. Store user-defined parameters
    #
    self$cellSize      <- cellSize

    #
    # 1. Create Slope / Curvature Kernels (kx, ky, kxx, kyy, kxy)
    #    We do this once and store as buffers.
    #
    kx_init <- torch::torch_tensor(
      array(c(-1,  0,  1,
              -2,  0,  2,
              -1,  0,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    )

    ky_init <- torch::torch_tensor(
      array(c(-1, -2, -1,
              0,  0,  0,
              1,  2,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    )

    #
    # Register them as buffers (NOT as parameters)
    #
    self$kx_slope <- torch::nn_buffer(kx_init$view(c(1,1,3,3)))  # original slope kernel
    self$ky_slope <- torch::nn_buffer(ky_init$view(c(1,1,3,3)))

  },

  forward = function(inDTM) {

    # 1. Slope calculation

    dx <- .padConv(inDTM, self$kx_slope, 1)
    dy <- .padConv(inDTM, self$ky_slope, 1)
    dx <- dx/(8*self$cellSize)
    dy <- dy/(8*self$cellSize)
    gradMag <- torch::torch_sqrt((dx*dx)+(dy*dy))
    slp <- torch::torch_atan(gradMag)*57.2958

    return(slp)
  }
)


#' Calculate topographic slope using torch
#'
#' Calculate topographic slope in degrees from a digital terrain model (DTM) using torch. Processing on the
#' GPU can be much faster than using base R and non-tensor-based calculations.
#'
#' @details
#' The rates of change in elevation toward the east (\eqn{p}{p}) and north (\eqn{q}{q}) are estimated from
#' the 3x3 window around each cell using the method of Horn (1981). Where the elevations in the window are
#' \deqn{\begin{array}{ccc} z_1 & z_2 & z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 & z_9 \end{array}}{z1 z2 z3 / z4 z5 z6 / z7 z8 z9 (rows from north to south)}
#' with north at the top, and \eqn{c}{c} is the cell size:
#' \deqn{p = \frac{\partial z}{\partial x} = \frac{(z_3 + 2z_6 + z_9) - (z_1 + 2z_4 + z_7)}{8c}}{p = dz/dx = ((z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)) / (8*c)}
#' \deqn{q = \frac{\partial z}{\partial y} = \frac{(z_1 + 2z_2 + z_3) - (z_7 + 2z_8 + z_9)}{8c}}{q = dz/dy = ((z1 + 2*z2 + z3) - (z7 + 2*z8 + z9)) / (8*c)}
#'
#' Slope in degrees is then calculated as:
#' \deqn{\mathrm{slope} = \frac{180}{\pi} \arctan\left(\sqrt{p^2 + q^2}\right)}{slope = (180/pi) * atan(sqrt(p^2 + q^2))}
#'
#' Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. This is not read from the raster, so it must be
#' set to match the input data. Elevations should be in the same units. Default is 1.
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Single-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @references
#' Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of the IEEE, 69(1), pp.14-47.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' slpR <- makeSlope(dtm,
#'                   cellSize=1,
#'                   writeRaster=TRUE,
#'                   outName=paste0(pth, "slp.tif"),
#'                   device="cuda")
#' }
#' @export
makeSlope <- function(dtm, cellSize=1, writeRaster=FALSE, outName, device="cpu", blockRows=NULL){
  doSlope <- makeSlopeModule(cellSize=cellSize)

  .applyTerrain(dtm, doSlope, halo=1, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}


# Aspect ------------------------------------------------------------------

makeAspectModule <- torch::nn_module(
  "TopographicAspect",

  initialize = function(cellSize = 1, flatThreshold=1, mode="aspect") {
    # Store user-defined parameters.
    self$cellSize <- cellSize
    self$flatThreshold <- flatThreshold
    self$mode <- mode

    # Define the Sobel kernel for the x-derivative (east–west).
    # This kernel estimates change in elevation in the x-direction.
    kx_init <- torch::torch_tensor(
      array(c(-1,  0,  1,
              -2,  0,  2,
              -1,  0,  1),
            dim = c(1, 1, 3, 3)),
      dtype = torch::torch_float()
    )

    # Define the Sobel kernel for the y-derivative (north–south).
    # This kernel estimates change in elevation in the y-direction.
    ky_init <- torch::torch_tensor(
      array(c(-1, -2, -1,
              0,  0,  0,
              1,  2,  1),
            dim = c(1, 1, 3, 3)),
      dtype = torch::torch_float()
    )

    # Register these kernels as buffers (non-learnable parameters).
    self$kx_aspect <- torch::nn_buffer(kx_init$view(c(1, 1, 3, 3)))
    self$ky_aspect <- torch::nn_buffer(ky_init$view(c(1, 1, 3, 3)))
  },

  forward = function(inDTM) {
    # 1. Compute gradients using the Sobel kernels.
    #    dx estimates the east–west gradient and dy the north–south gradient.
    dx <- .padConv(inDTM, self$kx_aspect, 1)
    dy <- .padConv(inDTM, self$ky_aspect, 1)
    dx <- dx / (8 * self$cellSize)
    dy <- dy / (8 * self$cellSize)

    # 2. Compute upslope aspect (the direction the slope faces) in compass degrees.
    #    Using the formula:
    #       aspect = 90 - (atan2(dy, -dx) converted to degrees)
    #    This adjustment ensures:
    #       - North = 0°,
    #       - East  = 90°,
    #       - South = 180°,
    #       - West  = 270°.
    aspect <- 180 + torch::torch_atan2(dy, -dx) * 57.2958

    gradMag <- torch::torch_sqrt((dx*dx)+(dy*dy))
    slp <- torch::torch_atan(gradMag)*57.2958

    aspect <- torch::torch_where(slp > self$flatThreshold, aspect, -1)

    # Flat cells have no aspect, so indices are assigned their neutral value
    isFlat <- slp <= self$flatThreshold

    if(self$mode == "northness"){
      northness <- torch::torch_cos((aspect*(pi/180)))
      northness <- torch::torch_where(isFlat, 0, northness)
      return(northness)
    }else if(self$mode == "eastness"){
      eastness <- torch::torch_sin((aspect*(pi/180)))
      eastness <- torch::torch_where(isFlat, 0, eastness)
      return(eastness)
    }else if(self$mode == "trasp"){
      trasp <- (1.00-torch::torch_cos((pi/180)*(aspect-30.0)))/2.00
      trasp <- torch::torch_where(isFlat, 0.5, trasp)
      return(trasp)
    }else if(self$mode == "sei"){
      sei <- slp*(torch::torch_cos(pi*((aspect-180)/180)))
      sei <- torch::torch_where(isFlat, 0, sei)
      return(sei)
    }else{
      return(aspect)
    }
  }
)




#' Calculate topographic aspect or a related metric using torch
#'
#' Calculate topographic aspect, or slope orientation, or a related metric from a digital terrain model (DTM)
#' using torch. Processing on the GPU can be much faster than using base R and non-tensor-based calculations.
#'
#' @details
#' The rates of change in elevation toward the east (\eqn{p}{p}) and north (\eqn{q}{q}) are estimated from
#' the 3x3 window around each cell using the method of Horn (1981). Where the elevations in the window are
#' \deqn{\begin{array}{ccc} z_1 & z_2 & z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 & z_9 \end{array}}{z1 z2 z3 / z4 z5 z6 / z7 z8 z9 (rows from north to south)}
#' with north at the top, and \eqn{c}{c} is the cell size:
#' \deqn{p = \frac{\partial z}{\partial x} = \frac{(z_3 + 2z_6 + z_9) - (z_1 + 2z_4 + z_7)}{8c}}{p = dz/dx = ((z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)) / (8*c)}
#' \deqn{q = \frac{\partial z}{\partial y} = \frac{(z_1 + 2z_2 + z_3) - (z_7 + 2z_8 + z_9)}{8c}}{q = dz/dy = ((z1 + 2*z2 + z3) - (z7 + 2*z8 + z9)) / (8*c)}
#'
#' Aspect is the compass direction that the slope faces (i.e., the downslope direction) in degrees clockwise
#' from north, where atan2(y, x) is the two-argument arctangent:
#' \deqn{\mathrm{aspect} = \frac{180}{\pi} \mathrm{atan2}(-p, -q)}{aspect = (180/pi) * atan2(-p, -q)}
#' 360 is added to values of 0 or lower, so results are larger than 0 and no larger than 360, and slopes that face
#' directly north have a value of 360.
#'
#' The output depends on the mode argument. Where \eqn{A}{A} is aspect in degrees and \eqn{S}{S} is slope in
#' degrees (see \code{\link{makeSlope}}):
#' \describe{
#'   \item{"aspect"}{Topographic aspect in degrees, \eqn{A}{A}. Flat cells are coded to -1.}
#'   \item{"northness"}{Cosine of aspect. Ranges from -1 (south) to 1 (north). Flat cells are coded to 0.
#'     \deqn{\mathrm{northness} = \cos\left(\frac{\pi}{180} A\right)}{northness = cos((pi/180) * A)}}
#'   \item{"eastness"}{Sine of aspect. Ranges from -1 (west) to 1 (east). Flat cells are coded to 0.
#'     \deqn{\mathrm{eastness} = \sin\left(\frac{\pi}{180} A\right)}{eastness = sin((pi/180) * A)}}
#'   \item{"trasp"}{Topographic radiation aspect index. Ranges from 0 (north-northeast) to 1 (south-southwest).
#'     Flat cells are coded to 0.5.
#'     \deqn{\mathrm{trasp} = \frac{1 - \cos\left(\frac{\pi}{180}(A - 30)\right)}{2}}{trasp = (1 - cos((pi/180) * (A - 30))) / 2}}
#'   \item{"sei"}{Site exposure index. Ranges from -S (north) to S (south). Flat cells are coded to 0.
#'     \deqn{\mathrm{sei} = S \cos\left(\frac{\pi}{180}(A - 180)\right)}{sei = S * cos((pi/180) * (A - 180))}}
#' }
#'
#' Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. This is not read from the raster, so it must be
#' set to match the input data. Elevations should be in the same units. Default is 1.
#' @param flatThreshold Slope, in degrees, at or below which a cell is treated as flat. Default is 1.
#' @param mode "aspect", "northness", "eastness", "trasp", or "sei". Default is "aspect".
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Single-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @references
#' Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of the IEEE, 69(1), pp.14-47.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' aspR <- makeAspect(dtm,
#'                    cellSize=1,
#'                    flatThreshold=1,
#'                    mode="aspect",
#'                    writeRaster=TRUE,
#'                    outName=paste0(pth, "asp.tif"),
#'                    device="cuda")
#' }
#' @export
makeAspect <- function(dtm, cellSize=1, flatThreshold = 1, mode="aspect", writeRaster=FALSE, outName, device="cpu", blockRows=NULL){
  doAspect <- makeAspectModule(cellSize=cellSize, flatThreshold=flatThreshold, mode=mode)

  .applyTerrain(dtm, doAspect, halo=1, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}



# Hillshade ---------------------------------------------------------------

makeHillshadeModule <- torch::nn_module(
  "Hillshade",

  initialize = function(cellSize = 1, sunAzimuth = 315, sunAltitude = 45, doMD =TRUE) {
    # Store user-defined parameters and convert sun position angles to radians
    self$cellSize   <- cellSize
    self$doMD <- doMD

    self$register_buffer("sunAzimuthT", torch::torch_tensor(((360.0 - sunAzimuth) + 90.0) * (pi / 180.0)))
    self$register_buffer("sunAltitudeT", torch::torch_tensor((90.0 - sunAltitude) * (pi / 180.0)))

    self$register_buffer("sunAzimuthNT", torch::torch_tensor(((360.0 - 360.0) + 90.0) * (pi / 180.0)))
    self$register_buffer("sunAzimuthNWT", torch::torch_tensor(((360.0 - 315.0) + 90.0) * (pi / 180.0)))
    self$register_buffer("sunAzimuthWT", torch::torch_tensor(((360.0 - 270.0) + 90.0) * (pi / 180.0)))
    self$register_buffer("sunAzimuthSET", torch::torch_tensor(((360.0 - 135.0) + 90.0) * (pi / 180.0)))

    # Create Sobel kernels for gradient estimation
    kx_init <- torch::torch_tensor(
      array(c(-1,  0,  1,
              -2,  0,  2,
              -1,  0,  1),
            dim = c(1, 1, 3, 3)),
      dtype = torch::torch_float()
    )
    ky_init <- torch::torch_tensor(
      array(c(-1, -2, -1,
              0,  0,  0,
              1,  2,  1),
            dim = c(1, 1, 3, 3)),
      dtype = torch::torch_float()
    )

    # Register the kernels as buffers (not learnable parameters)
    self$kx <- torch::nn_buffer(kx_init$view(c(1, 1, 3, 3)))
    self$ky <- torch::nn_buffer(ky_init$view(c(1, 1, 3, 3)))
  },

  forward = function(inDTM) {
    # 1. Compute gradients using Sobel kernels
    dx <- .padConv(inDTM, self$kx, 1)
    dy <- .padConv(inDTM, self$ky, 1)
    dx <- (dx / (8.0 * self$cellSize))
    dy <- (dy / (8.0 * self$cellSize))

    # 2. Calculate the slope in radians
    slope <- torch::torch_atan(torch::torch_sqrt(dx * dx + dy * dy))

    # 3. Calculate the aspect in radians.
    # The conversion (pi/2 - atan2(-dy, dx)) aligns the result with the typical DEM coordinate system.
    aspect <- pi/2.0 - torch::torch_atan2(-dy, dx)

    # 4. Compute hillshade using the illumination model

    if(self$doMD == TRUE){
      hillshadeN <-  (torch::torch_cos(self$sunAltitudeT) * torch::torch_cos(slope) +
                            torch::torch_sin(self$sunAltitudeT) * torch::torch_sin(slope) *
                            torch::torch_cos(self$sunAzimuthNT - aspect)) * 255.0

      hillshadeNW <- (torch::torch_cos(self$sunAltitudeT) * torch::torch_cos(slope) +
                            torch::torch_sin(self$sunAltitudeT) * torch::torch_sin(slope) *
                            torch::torch_cos(self$sunAzimuthNWT - aspect)) * 255.0

      hillshadeW <- (torch::torch_cos(self$sunAltitudeT) * torch::torch_cos(slope) +
                            torch::torch_sin(self$sunAltitudeT) * torch::torch_sin(slope) *
                            torch::torch_cos(self$sunAzimuthWT - aspect)) * 255.0

      hillshadeSE <- (torch::torch_cos(self$sunAltitudeT) * torch::torch_cos(slope) +
                            torch::torch_sin(self$sunAltitudeT) * torch::torch_sin(slope) *
                            torch::torch_cos(self$sunAzimuthSET - aspect)) * 255.0

      hillshade <- (hillshadeN + (2.00*hillshadeNW) + hillshadeW + hillshadeSE)/5.0

      hillshade <- torch::torch_clamp(hillshade, min = 0.0, max = 255.0)
    }else{
      hillshade <- (torch::torch_cos(self$sunAltitudeT) * torch::torch_cos(slope) +
                            torch::torch_sin(self$sunAltitudeT) * torch::torch_sin(slope) *
                            torch::torch_cos(self$sunAzimuthT - aspect)) * 255.0

      hillshade <- torch::torch_clamp(hillshade, min = 0.0, max = 255.0)
    }

    return(hillshade)
  }
)


#' Calculate a hillshade using torch
#'
#' Calculate a hillshade from a digital terrain model (DTM) using torch. The user can specify an illuminating
#' position using an azimuth and altitude or generate a multidirectional hillshade.
#'
#' @details
#' The rates of change in elevation toward the east (\eqn{p}{p}) and north (\eqn{q}{q}) are estimated from
#' the 3x3 window around each cell using the method of Horn (1981). Where the elevations in the window are
#' \deqn{\begin{array}{ccc} z_1 & z_2 & z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 & z_9 \end{array}}{z1 z2 z3 / z4 z5 z6 / z7 z8 z9 (rows from north to south)}
#' with north at the top, and \eqn{c}{c} is the cell size:
#' \deqn{p = \frac{\partial z}{\partial x} = \frac{(z_3 + 2z_6 + z_9) - (z_1 + 2z_4 + z_7)}{8c}}{p = dz/dx = ((z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)) / (8*c)}
#' \deqn{q = \frac{\partial z}{\partial y} = \frac{(z_1 + 2z_2 + z_3) - (z_7 + 2z_8 + z_9)}{8c}}{q = dz/dy = ((z1 + 2*z2 + z3) - (z7 + 2*z8 + z9)) / (8*c)}
#'
#' Where \eqn{S}{S} is slope (\eqn{\arctan\sqrt{p^2 + q^2}}{atan(sqrt(p^2 + q^2))}), \eqn{A}{A} is aspect
#' (\eqn{\mathrm{atan2}(-p, -q)}{atan2(-p, -q)}), \eqn{Z}{Z} is the solar zenith angle (90 degrees minus
#' sunAltitude), and \eqn{\phi}{phi} is sunAzimuth, with all angles converted to radians, the hillshade is
#' calculated as:
#' \deqn{H(\phi) = 255 \left(\cos Z \cos S + \sin Z \sin S \cos(\phi - A)\right)}{H(phi) = 255 * (cos(Z)*cos(S) + sin(Z)*sin(S)*cos(phi - A))}
#'
#' If doMD = TRUE, a multidirectional hillshade is calculated as a weighted average of hillshades illuminated from
#' the north, northwest, west, and southeast, with the northwest given double weight. sunAzimuth is ignored,
#' while sunAltitude is used for all directions:
#' \deqn{H_{MD} = \frac{H(360) + 2H(315) + H(270) + H(135)}{5}}{H_MD = (H(360) + 2*H(315) + H(270) + H(135)) / 5}
#'
#' In both cases, the result is clamped to a range of 0 (dark) to 255 (bright). Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. This is not read from the raster, so it must be
#' set to match the input data. Elevations should be in the same units. Default is 1.
#' @param sunAzimuth Direction of illuminating source as a compass direction in degrees. Ignored if doMD = TRUE.
#' Default is 315 degrees or northwest.
#' @param sunAltitude Angle of illuminating source above the horizon from 0 degrees (horizon) to 90 degrees (zenith).
#' Default is 45 degrees.
#' @param doMD TRUE or FALSE. Whether or not to generate a multidirectional hillshade. Default is FALSE.
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Single-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @references
#' Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of the IEEE, 69(1), pp.14-47.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' hsR <- makeHillshade(dtm,
#'                      cellSize=1,
#'                      sunAzimuth=315,
#'                      sunAltitude=45,
#'                      doMD=FALSE,
#'                      writeRaster=TRUE,
#'                      outName=paste0(pth, "hs.tif"),
#'                      device="cuda")
#' }
#' @export
makeHillshade <- function(dtm,
                          cellSize=1,
                          sunAzimuth=315,
                          sunAltitude=45,
                          doMD = FALSE,
                          writeRaster=FALSE,
                          outName,
                          device="cpu", blockRows=NULL){
  if(doMD == TRUE){
    doHS <- makeHillshadeModule(cellSize = cellSize,
                                sunAzimuth = sunAzimuth,
                                sunAltitude = sunAltitude,
                                doMD=TRUE)
  }else{
    doHS <- makeHillshadeModule(cellSize = cellSize,
                                sunAzimuth = sunAzimuth,
                                sunAltitude = sunAltitude,
                                doMD=FALSE)
  }

  .applyTerrain(dtm, doHS, halo=1, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}


# Topographic Position Index ----------------------------------------------

makeTPIModule <- torch::nn_module(
  "TPI",

  initialize = function(cellSize=1,
                        mode="circle",
                        innerRadius=2,
                        outerRadius=5){


    self$cellSize      <- cellSize
    self$mode          <- mode
    self$innerRadius   <- innerRadius
    self$outerRadius   <- outerRadius

    if(mode == "annulus"){
      k_size <- 2 * outerRadius + 1
      k_ker <- torch::torch_zeros(c(1, 1, k_size, k_size), dtype = torch::torch_float())
      centerK <- outerRadius
      for(i in seq_len(k_size)) {
        for(j in seq_len(k_size)) {
          dist <- sqrt(((i - 1) - centerK)^2 + ((j - 1) - centerK)^2)
          if(dist >= innerRadius && dist <= outerRadius) {
            k_ker[1, 1, i, j] <- 1
          }
        }
      }
      self$tpi_kernel <- torch::nn_buffer(k_ker)
      self$tpi_area   <- torch::nn_buffer(k_ker$sum())  # store as buffer
    }else{
      k_size <- 2 * outerRadius + 1
      k_ker <- torch::torch_zeros(c(1, 1, k_size, k_size), dtype = torch::torch_float())
      centerK <- outerRadius
      for(i in seq_len(k_size)) {
        for(j in seq_len(k_size)) {
          dist <- sqrt(((i - 1) - centerK)^2 + ((j - 1) - centerK)^2)
          if(dist <= outerRadius) {
            k_ker[1, 1, i, j] <- 1
          }
        }
      }
      self$tpi_kernel <- torch::nn_buffer(k_ker)
      self$tpi_area   <- torch::nn_buffer(k_ker$sum())
    }

  },

  forward = function(inDTM) {
    neighborhood_sum <- .padConv(inDTM, self$tpi_kernel, self$outerRadius)

    neighborhood_mean <- neighborhood_sum$div(self$tpi_area)

    tpi <- inDTM-neighborhood_mean

    return(tpi)
  }
)

#' Calculate a topographic position index (TPI) using torch
#'
#' Calculate a topographic position index (TPI) from a digital terrain model (DTM) using torch. Large, positive
#' values indicate local topographic high points while large, negative values indicate topographic low points. Values
#' near zero indicate flat areas or uniform slopes. Larger windows can characterize the hillslope position of a cell
#' while smaller windows can capture local topographic variability.
#'
#' @details
#' TPI is calculated as the center cell elevation minus the mean elevation in a local moving window:
#' \deqn{\mathrm{TPI} = z_0 - \frac{1}{n} \sum_{i=1}^{n} z_i}{TPI = z0 - (1/n) * sum(z_i)}
#' where \eqn{z_0}{z0} is the elevation of the center cell and \eqn{z_i}{z_i} are the elevations of the
#' \eqn{n}{n} cells in the window. Where \eqn{d_i}{d_i} is the distance from the center cell in cells, the window
#' includes the following cells:
#' \itemize{
#'   \item mode = "circle": \eqn{d_i \le}{d_i <=} outerRadius. The center cell is included in the mean.
#'   \item mode = "annulus": innerRadius \eqn{\le d_i \le}{<= d_i <=} outerRadius.
#' }
#'
#' TPI is in the elevation units of the DTM. Radii are specified using cell counts as opposed to map distance.
#' Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. Included for consistency with the other terrain
#' functions. It does not impact the result, since the window is defined using a count of cells. Default is 1.
#' @param innerRadius Inner radius, in cells, when using an annulus moving window. Ignored if mode = "circle".
#' Default is 2.
#' @param outerRadius Outer radius, in cells, when using a circle or annulus moving window. Default is 10.
#' @param mode Either "circle" or "annulus". Default is "circle".
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Single-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' tpiA3_11 <- makeTPI(dtm,
#'                     cellSize=1,
#'                     innerRadius=3,
#'                     outerRadius=11,
#'                     mode="annulus",
#'                     writeRaster=TRUE,
#'                     outName=paste0(pth, "tpiA3_11.tif"),
#'                     device="cuda")
#' }
#' @export
makeTPI <- function(dtm,
                    cellSize=1,
                    innerRadius=2,
                    outerRadius=10,
                    mode="circle",
                    writeRaster=FALSE,
                    outName,
                    device="cpu", blockRows=NULL){

  doTPI <- makeTPIModule(cellSize=cellSize,
                         mode=mode,
                         innerRadius=innerRadius,
                         outerRadius=outerRadius)

  .applyTerrain(dtm, doTPI, halo=outerRadius, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}



# Topographic Roughness Index ---------------------------------------------

makeTRIModule <- torch::nn_module(
  "TRI",

  initialize = function(roughRadius = 7) {
    self$rr <- roughRadius
    # Row and column offsets of all neighbors in the circle, excluding the center cell
    off <- expand.grid(dr = -roughRadius:roughRadius, dc = -roughRadius:roughRadius)
    dist <- sqrt(off$dr^2 + off$dc^2)
    self$offsets <- off[dist > 0 & dist <= roughRadius, ]
  },

  forward = function(x) {
    # x: [..., H, W]
    rr <- self$rr
    h  <- x$size(-2)
    w  <- x$size(-1)
    xp <- torch::nnf_pad(x, rep(rr, 4), mode = "replicate")

    # Accumulate one neighbor at a time, reusing the same memory for each
    total <- torch::torch_zeros_like(x)
    diffs <- torch::torch_zeros_like(x)
    for (i in seq_len(nrow(self$offsets))) {
      neighbor <- xp$narrow(-2, rr + 1 + self$offsets$dr[i], h)$narrow(-1, rr + 1 + self$offsets$dc[i], w)
      diffs$copy_(neighbor)$sub_(x)$abs_()
      total$add_(diffs)
    }
    total$div_(nrow(self$offsets))
  }
)

#' Calculate a topographic roughness index (TRI) using torch
#'
#' Calculate a topographic roughness index (TRI) from a digital terrain model (DTM) using torch. Larger values
#' indicate rougher or steeper surfaces while a value of zero indicates a flat surface.
#'
#' @details
#' TRI is calculated as the mean absolute difference in elevation between the center cell and the other
#' cells in a circular moving window:
#' \deqn{\mathrm{TRI} = \frac{1}{n} \sum_{i=1}^{n} |z_i - z_0|}{TRI = (1/n) * sum(|z_i - z0|)}
#' where \eqn{z_0}{z0} is the elevation of the center cell and \eqn{z_i}{z_i} are the elevations of the
#' \eqn{n}{n} cells within roughRadius cells of the center cell, not including the center cell. This is the measure
#' described by Wilson et al. (2007) extended from a 3x3 window to a circular window of any radius.
#'
#' TRI is in the elevation units of the DTM. The radius is specified using a cell count as opposed to map distance.
#' Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. Included for consistency with the other terrain
#' functions. It does not impact the result, since the window is defined using a count of cells. Default is 1.
#' @param roughRadius Radius, in cells, of the circular moving window. Default is 7.
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Single-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @references
#' Wilson, M.F.J., O'Connell, B., Brown, C., Guinan, J.C. and Grehan, A.J., 2007. Multiscale terrain analysis of
#' multibeam bathymetry data for habitat mapping on the continental slope. Marine Geodesy, 30(1-2), pp.3-35.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' tri11 <- makeTRI(dtm,
#'                  cellSize=1,
#'                  roughRadius=11,
#'                  writeRaster=TRUE,
#'                  outName=paste0(pth, "tri11.tif"),
#'                  device="cuda")
#' }
#' @export
makeTRI <- function(dtm, cellSize=1,
                    roughRadius=7,
                    writeRaster=FALSE,
                    outName,
                    device="cpu", blockRows=NULL){

  doTRI <- makeTRIModule(roughRadius=roughRadius)

  .applyTerrain(dtm, doTRI, halo=roughRadius, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}


# Curvature -------------------------------------------------------


makeCrvModule <- torch::nn_module(
  "Curvature",

  initialize = function(cellSize=1,
                        mode = "mean",
                        smoothRadius=11) {
    #
    # 0. Store user-defined parameters
    #
    self$cellSize      <- cellSize
    self$mode          <- mode
    self$smoothRadius  <- smoothRadius

    #
    # 1. Create Slope / Curvature Kernels (kx, ky, kxx, kyy, kxy)
    #    We do this once and store as buffers.
    #
    kx_init <- torch::torch_tensor(
      array(c(-1,  0,  1,
              -2,  0,  2,
              -1,  0,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    )

    ky_init <- torch::torch_tensor(
      array(c(-1, -2, -1,
              0,  0,  0,
              1,  2,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    )

    # For curvature (normalized versions):
    kx_curv <- kx_init / 8.0
    ky_curv <- ky_init / 8.0

    kxx_curv <- torch::torch_tensor(
      array(c( 1, -2,  1,
               1, -2,  1,
               1, -2,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    ) / 3.0

    kyy_curv <- torch::torch_tensor(
      array(c( 1,  1,  1,
               -2, -2, -2,
               1,  1,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    ) / 3.0

    kxy_curv <- torch::torch_tensor(
      array(c( 1,  0, -1,
               0,  0,  0,
               -1,  0,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    ) / 4.0

    #
    # Register them as buffers (NOT as parameters)
    #
    self$kx_slope <- torch::nn_buffer(kx_init$view(c(1,1,3,3)))  # original slope kernel
    self$ky_slope <- torch::nn_buffer(ky_init$view(c(1,1,3,3)))

    self$kx_curv <- torch::nn_buffer(kx_curv)
    self$ky_curv <- torch::nn_buffer(ky_curv)
    self$kxx_curv <- torch::nn_buffer(kxx_curv)
    self$kyy_curv <- torch::nn_buffer(kyy_curv)
    self$kxy_curv <- torch::nn_buffer(kxy_curv)

    #
    # 5. Smoothness Kernel
    #

    smth_size <- 2 * smoothRadius + 1
    smth_ker <- torch::torch_zeros(c(1, 1, smth_size, smth_size), dtype = torch::torch_float())
    centerR <- smoothRadius
    for(i in seq_len(smth_size)) {
      for(j in seq_len(smth_size)) {
        dist <- sqrt(((i - 1) - centerR)^2 + ((j - 1) - centerR)^2)
        if(dist <= smoothRadius) {
          smth_ker[1, 1, i, j] <- 1
        }
      }
    }
    self$smth_kernel <- torch::nn_buffer(smth_ker)
    self$smth_area   <- torch::nn_buffer(smth_ker$sum())

  },

  forward = function(inDTM) {

    # 5. Curvatures

    sum_elev <- .padConv(inDTM, self$smth_kernel, self$smoothRadius)
    mean_elev <- sum_elev$div(self$smth_area)

    p <- .padConv(mean_elev, self$kx_curv, 1)
    q <- .padConv(mean_elev, self$ky_curv, 1)
    r_ <- .padConv(mean_elev, self$kxx_curv, 1)
    t_ <- .padConv(mean_elev, self$kyy_curv, 1)
    s_ <- .padConv(mean_elev, self$kxy_curv, 1)

    # Remove the singleton channel dimension (dimension 2) while keeping the batch dimension.
    p_ <- p$squeeze(2) / self$cellSize
    q_ <- q$squeeze(2) / self$cellSize
    r_ <- r_$squeeze(2) / self$cellSize^2
    s_ <- s_$squeeze(2) / self$cellSize^2
    t_ <- t_$squeeze(2) / self$cellSize^2

    slope_sq <- p_$pow(2) + q_$pow(2)

    if(self$mode == "profile"){
      crvPro <- (p_$pow(2) * r_ + 2.0 * p_ * q_ * s_ + q_$pow(2) * t_) /
        (slope_sq * (1.0 + slope_sq)$pow(1.5) + 1e-12)
      return(crvPro)
    }else if(self$mode == "planform"){
      crvPln <- (q_$pow(2) * r_ - 2.0 * p_ * q_ * s_ + p_$pow(2) * t_) /
        (slope_sq$pow(1.5) + 1e-12)
      return(crvPln)
    }else if(self$mode == "tangential"){
      crvTan <- (q_$pow(2) * r_ - 2.0 * p_ * q_ * s_ + p_$pow(2) * t_) /
        (slope_sq * (1.0 + slope_sq)$sqrt() + 1e-12)
      return(crvTan)
    }else{
      crvMn <- ((1.0 + q_$pow(2)) * r_ - 2.0 * p_ * q_ * s_ + (1.0 + p_$pow(2)) * t_) /
        (2.0 * (1.0 + slope_sq)$pow(1.5))
      return(crvMn)
    }
  }
)

#' Calculate surface curvature using torch
#'
#' Calculate mean, profile, planform, or tangential surface curvature from a digital terrain model (DTM) using torch.
#' The DTM is smoothed prior to calculating curvature to minimize the impact of local noise/variability.
#'
#' @details
#' The DTM is first smoothed using the mean within a circular moving window with a radius of smoothRadius cells.
#' Where the smoothed elevations in the 3x3 window around each cell are
#' \deqn{\begin{array}{ccc} z_1 & z_2 & z_3 \\ z_4 & z_5 & z_6 \\ z_7 & z_8 & z_9 \end{array}}{z1 z2 z3 / z4 z5 z6 / z7 z8 z9 (rows from north to south)}
#' with north at the top, and \eqn{c}{c} is the cell size, the first derivatives (\eqn{p}{p} toward the east and
#' \eqn{q}{q} toward the north) and second derivatives (\eqn{r}{r}, \eqn{s}{s}, and \eqn{t}{t}) of elevation are
#' estimated as:
#' \deqn{p = \frac{\partial z}{\partial x} = \frac{(z_3 + 2z_6 + z_9) - (z_1 + 2z_4 + z_7)}{8c}}{p = dz/dx = ((z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)) / (8*c)}
#' \deqn{q = \frac{\partial z}{\partial y} = \frac{(z_1 + 2z_2 + z_3) - (z_7 + 2z_8 + z_9)}{8c}}{q = dz/dy = ((z1 + 2*z2 + z3) - (z7 + 2*z8 + z9)) / (8*c)}
#' \deqn{r = \frac{\partial^2 z}{\partial x^2} = \frac{z_1 + z_3 + z_4 + z_6 + z_7 + z_9 - 2(z_2 + z_5 + z_8)}{3c^2}}{r = d2z/dx2 = (z1 + z3 + z4 + z6 + z7 + z9 - 2*(z2 + z5 + z8)) / (3*c^2)}
#' \deqn{s = \frac{\partial^2 z}{\partial x \partial y} = \frac{z_3 + z_7 - z_1 - z_9}{4c^2}}{s = d2z/dxdy = (z3 + z7 - z1 - z9) / (4*c^2)}
#' \deqn{t = \frac{\partial^2 z}{\partial y^2} = \frac{z_1 + z_2 + z_3 + z_7 + z_8 + z_9 - 2(z_4 + z_5 + z_6)}{3c^2}}{t = d2z/dy2 = (z1 + z2 + z3 + z7 + z8 + z9 - 2*(z4 + z5 + z6)) / (3*c^2)}
#'
#' The output depends on the mode argument:
#' \describe{
#'   \item{"mean"}{Mean curvature, or the average of profile and tangential curvature.
#'     \deqn{\frac{(1 + q^2)r - 2pqs + (1 + p^2)t}{2(1 + p^2 + q^2)^{3/2}}}{((1 + q^2)*r - 2*p*q*s + (1 + p^2)*t) / (2*(1 + p^2 + q^2)^(3/2))}}
#'   \item{"profile"}{Profile curvature, or curvature in the direction of maximum slope.
#'     \deqn{\frac{p^2 r + 2pqs + q^2 t}{(p^2 + q^2)(1 + p^2 + q^2)^{3/2}}}{(p^2*r + 2*p*q*s + q^2*t) / ((p^2 + q^2)*(1 + p^2 + q^2)^(3/2))}}
#'   \item{"planform"}{Planform curvature, or curvature of the contour line.
#'     \deqn{\frac{q^2 r - 2pqs + p^2 t}{(p^2 + q^2)^{3/2}}}{(q^2*r - 2*p*q*s + p^2*t) / (p^2 + q^2)^(3/2)}}
#'   \item{"tangential"}{Tangential curvature, or curvature of the surface perpendicular to the direction of
#'     maximum slope.
#'     \deqn{\frac{q^2 r - 2pqs + p^2 t}{(p^2 + q^2)(1 + p^2 + q^2)^{1/2}}}{(q^2*r - 2*p*q*s + p^2*t) / ((p^2 + q^2)*(1 + p^2 + q^2)^(1/2))}}
#' }
#'
#' Convex surfaces have negative values and concave surfaces have positive values. Curvatures are in units of 1/map units.
#' Planform and tangential curvature have the same sign, but planform curvature becomes very large on gentle slopes. Profile,
#' planform, and tangential curvature are not defined for a level surface and are assigned a value of 0. A very small constant
#' (1e-12) is added to their denominators to avoid dividing by zero. Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. This is not read from the raster, so it must be
#' set to match the input data. Elevations should be in the same units. Default is 1.
#' @param mode "mean", "profile", "planform", or "tangential". Default is "mean".
#' @param smoothRadius Radius, in cells, of the circular moving window used to smooth the DTM. Default is 7.
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Single-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @references
#' Schmidt, J., Evans, I.S. and Brinkmann, J., 2003. Comparison of polynomial models for land surface curvature
#' calculation. International Journal of Geographical Information Science, 17(8), pp.797-814.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' crvPro7 <- makeCrv(dtm,
#'                    cellSize=1,
#'                    mode="profile",
#'                    smoothRadius=7,
#'                    writeRaster=TRUE,
#'                    outName=paste0(pth, "crvPro7.tif"),
#'                    device="cuda")
#' }
#' @export
makeCrv <- function(dtm,
                    cellSize=1,
                    mode="mean",
                    smoothRadius=7,
                    writeRaster=FALSE,
                    outName,
                    device="cpu", blockRows=NULL){

  doCrv <- makeCrvModule(cellSize=cellSize,
                         mode=mode,
                         smoothRadius=smoothRadius)

  .applyTerrain(dtm, doCrv, halo=smoothRadius + 1, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}




# terrainVis --------------------------------------------------------------

makeTerrVisModule <- torch::nn_module(
  "lspModule",

  initialize = function(cellSize=1,
                        innerRadius=2,
                        outerRadius=5,
                        hsRadius=50) {
    #
    # 0. Store user-defined parameters
    #
    self$cellSize      <- cellSize
    self$innerRadius   <- innerRadius
    self$outerRadius   <- outerRadius
    self$hsRadius      <- hsRadius

    #
    # 1. Create Slope / Curvature Kernels (kx, ky, kxx, kyy, kxy)
    #    We do this once and store as buffers.
    #
    kx_init <- torch::torch_tensor(
      array(c(-1,  0,  1,
              -2,  0,  2,
              -1,  0,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    )

    ky_init <- torch::torch_tensor(
      array(c(-1, -2, -1,
              0,  0,  0,
              1,  2,  1),
            dim = c(1,1,3,3)),
      dtype = torch::torch_float()
    )

    #
    # Register them as buffers (NOT as parameters)
    #
    self$kx_slope <- torch::nn_buffer(kx_init$view(c(1,1,3,3)))  # original slope kernel
    self$ky_slope <- torch::nn_buffer(ky_init$view(c(1,1,3,3)))

    #
    # 2. Create Annulus Kernel
    #
    annulus_size <- 2 * outerRadius + 1
    annulus_ker <- torch::torch_zeros(c(1, 1, annulus_size, annulus_size), dtype = torch::torch_float())
    centerA <- outerRadius
    for(i in seq_len(annulus_size)) {
      for(j in seq_len(annulus_size)) {
        dist <- sqrt(((i - 1) - centerA)^2 + ((j - 1) - centerA)^2)
        if(dist >= innerRadius && dist <= outerRadius) {
          annulus_ker[1, 1, i, j] <- 1
        }
      }
    }
    self$annulus_kernel <- torch::nn_buffer(annulus_ker)
    self$annulus_area   <- torch::nn_buffer(annulus_ker$sum())  # store as buffer

    #
    # 3. Hillslope Kernel
    #
    hs_size <- 2 * hsRadius + 1
    hs_ker <- torch::torch_zeros(c(1, 1, hs_size, hs_size), dtype = torch::torch_float())
    centerHS <- hsRadius
    for(i in seq_len(hs_size)) {
      for(j in seq_len(hs_size)) {
        dist <- sqrt(((i - 1) - centerHS)^2 + ((j - 1) - centerHS)^2)
        if(dist <= hsRadius) {
          hs_ker[1, 1, i, j] <- 1
        }
      }
    }
    self$hs_kernel <- torch::nn_buffer(hs_ker)
    self$hs_area   <- torch::nn_buffer(hs_ker$sum())

  },

  forward = function(inDTM) {

    # 1. Slope calculation

    dx <- .padConv(inDTM, self$kx_slope, 1)
    dy <- .padConv(inDTM, self$ky_slope, 1)
    dx <- dx/(8*self$cellSize)
    dy <- dy/(8*self$cellSize)
    gradMag <- torch::torch_sqrt((dx*dx)+(dy*dy))
    slp <- torch::torch_atan(gradMag)*57.2958
    slp <- torch::torch_sqrt(slp)
    slp <- torch::torch_clamp(slp, 0, 10)/(10.0)


    # 2. Local TPI

    neighborhood_sum <- .padConv(inDTM, self$annulus_kernel, self$outerRadius)
    neighborhood_mean <- neighborhood_sum$div(self$annulus_area)
    tpiL <- inDTM - neighborhood_mean
    tpiL <- torch::torch_clamp(tpiL, -10, 10)
    tpiL <- (tpiL + 10.0) / 20.0


    # 3. Hillslope TPI (conditional)


    hs_sum <- .padConv(inDTM, self$hs_kernel, self$hsRadius)
    hs_mean <- hs_sum$div(self$hs_area)
    tpiHS <- inDTM - hs_mean
    tpiHS <- torch::torch_clamp(tpiHS, -10, 10)
    tpiHS <- (tpiHS + 10.0) / 20.0


    outLSPs <- torch::torch_cat(list(tpiHS, slp, tpiL),
                                dim = 1)

    return(outLSPs)
  }
)


#' Make a three-band terrain stack using torch
#'
#' Create a three-band raster stack from a digital terrain model (DTM) of bare earth surface elevations using torch.
#' This implementation is faster than the terra-based implementation (\code{\link{makeTerrainVisTerra}}), especially when
#' using GPU-based computation.
#'
#' @details
#' The bands are rescaled to a range of 0 to 1 and provided in floating point:
#' \enumerate{
#'   \item Hillslope-scale topographic position index (TPI), calculated using a circular moving window with a radius of hsRadius:
#'     \deqn{b_1 = \frac{\mathrm{clamp}(\mathrm{TPI}_{hs}, -10, 10) + 10}{20}}{b1 = (clamp(TPI_hs, -10, 10) + 10) / 20}
#'   \item Square root of slope in degrees:
#'     \deqn{b_2 = \frac{\mathrm{clamp}(\sqrt{\mathrm{slope}}, 0, 10)}{10}}{b2 = clamp(sqrt(slope), 0, 10) / 10}
#'   \item Local-scale TPI, calculated using an annulus moving window with radii of innerRadius and outerRadius:
#'     \deqn{b_3 = \frac{\mathrm{clamp}(\mathrm{TPI}_{local}, -10, 10) + 10}{20}}{b3 = (clamp(TPI_local, -10, 10) + 10) / 20}
#' }
#'
#' Here, clamp(x, a, b) sets values lower than a to a and values larger than b to b. TPI is the elevation of the
#' center cell (\eqn{z_0}{z0}) minus the mean elevation of the \eqn{n}{n} cells in the window (\eqn{z_i}{z_i}):
#' \deqn{\mathrm{TPI} = z_0 - \frac{1}{n} \sum_{i=1}^{n} z_i}{TPI = z0 - (1/n) * sum(z_i)}
#' Slope is calculated from the rates of change in elevation toward the east (\eqn{p}{p}) and north (\eqn{q}{q})
#' estimated using the method of Horn (1981):
#' \deqn{\mathrm{slope} = \frac{180}{\pi} \arctan\left(\sqrt{p^2 + q^2}\right)}{slope = (180/pi) * atan(sqrt(p^2 + q^2))}
#' See \code{\link{makeSlope}} and \code{\link{makeTPI}} for more details. Radii are specified using cell counts, unlike
#' \code{\link{makeTerrainVisTerra}}, which uses map units. The results of the two functions are comparable when the cell size is 1.
#' Cells along the edge of the raster are calculated by repeating the outermost rows and columns.
#'
#' The clamping range for TPI assumes that elevations are in meters. The stack was originally proposed by William Odom
#' of the United States Geological Survey (USGS) and is described in Maxwell et al. (2023).
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. This is not read from the raster, so it must be
#' set to match the input data. Elevations should be in the same units. Default is 1.
#' @param innerRadius Inner radius, in cells, of annulus moving window used for local TPI calculation.
#' Default is 2.
#' @param outerRadius Outer radius, in cells, of annulus moving window used for local TPI calculation.
#' Default is 10.
#' @param hsRadius Radius, in cells, of circular moving window used for hillslope TPI calculation.
#' Default is 50.
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @param device "cpu" or "cuda". Use "cuda" for GPU computation. Without using the GPU,
#' the implementation will not be significantly faster than using non-tensor-based computation.
#' Default is "cpu".
#' @param blockRows Number of rows to process at a time. Larger rasters are processed in strips
#' to limit memory use. This does not impact the results. Smaller values use less memory but are slower.
#' Default is NULL, or selected automatically (around 1 million cells per strip).
#' @return Three-band SpatRaster object. If writeRaster = TRUE, the raster is also written to disk.
#' @references
#' Maxwell, A.E., W.E. Odom, C.M. Shobe, D.H. Doctor, M.S. Bester, and T. Ore,
#' 2023. Exploring the influence of input feature space on CNN-based geomorphic
#' feature extraction from digital terrain data, Earth and Space Science,
#' 10: e2023EA002845. \doi{10.1029/2023EA002845}
#'
#' Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of the IEEE, 69(1), pp.14-47.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' tVis <- makeTerrainVisTorch(dtm,
#'                             cellSize=1,
#'                             innerRadius=2,
#'                             outerRadius=10,
#'                             hsRadius=50,
#'                             writeRaster=TRUE,
#'                             outName=paste0(pth, "tVisTorch.tif"),
#'                             device="cuda")
#' }
#' @export
makeTerrainVisTorch <- function(dtm,
                                cellSize=1,
                                innerRadius = 2,
                                outerRadius = 10,
                                hsRadius = 50,
                                writeRaster=FALSE,
                                outName,
                                device="cpu", blockRows=NULL){

  doTV <- makeTerrVisModule(cellSize=cellSize,
                             innerRadius=innerRadius,
                             outerRadius=outerRadius,
                             hsRadius=hsRadius)

  .applyTerrain(dtm, doTV, halo=max(1, outerRadius, hsRadius), nOut=3, blockRows=blockRows,
                writeRaster=writeRaster, outName=outName, device=device)
}


#' Make a three-band terrain stack using terra
#'
#' Create a three-band raster stack from a digital terrain model (DTM) of bare earth surface elevations using terra.
#' This implementation is slower than the torch-based implementation (\code{\link{makeTerrainVisTorch}}), especially when the
#' torch-based implementation uses GPU-based computation.
#'
#' @details
#' The bands are rescaled to a range of 0 to 1 and provided in floating point:
#' \enumerate{
#'   \item Hillslope-scale topographic position index (TPI), calculated using a circular moving window with a radius of hsRadius:
#'     \deqn{b_1 = \frac{\mathrm{clamp}(\mathrm{TPI}_{hs}, -10, 10) + 10}{20}}{b1 = (clamp(TPI_hs, -10, 10) + 10) / 20}
#'   \item Square root of slope in degrees:
#'     \deqn{b_2 = \frac{\mathrm{clamp}(\sqrt{\mathrm{slope}}, 0, 10)}{10}}{b2 = clamp(sqrt(slope), 0, 10) / 10}
#'   \item Local-scale TPI, calculated using an annulus moving window with radii of innerRadius and outerRadius:
#'     \deqn{b_3 = \frac{\mathrm{clamp}(\mathrm{TPI}_{local}, -10, 10) + 10}{20}}{b3 = (clamp(TPI_local, -10, 10) + 10) / 20}
#' }
#'
#' Here, clamp(x, a, b) sets values lower than a to a and values larger than b to b. TPI is the elevation of the
#' center cell (\eqn{z_0}{z0}) minus the mean elevation of the \eqn{n}{n} cells in the window (\eqn{z_i}{z_i}):
#' \deqn{\mathrm{TPI} = z_0 - \frac{1}{n} \sum_{i=1}^{n} z_i}{TPI = z0 - (1/n) * sum(z_i)}
#' Slope is calculated from the rates of change in elevation toward the east (\eqn{p}{p}) and north (\eqn{q}{q})
#' estimated using the method of Horn (1981):
#' \deqn{\mathrm{slope} = \frac{180}{\pi} \arctan\left(\sqrt{p^2 + q^2}\right)}{slope = (180/pi) * atan(sqrt(p^2 + q^2))}
#' Slope is calculated using \code{terra::terrain()}, which determines the cell size from the raster, and is NA along the
#' edge of the raster. Radii are specified using map units, unlike \code{\link{makeTerrainVisTorch}}, which uses cell counts. The
#' results of the two functions are comparable when the cell size is 1.
#'
#' The clamping range for TPI assumes that elevations are in meters. The stack was originally proposed by William Odom
#' of the United States Geological Survey (USGS) and is described in Maxwell et al. (2023).
#'
#' @param dtm Input SpatRaster object representing bare earth surface elevations.
#' @param cellSize Cell size of the DTM in map units. Used to define the moving windows, so it must be
#' set to match the input data. Default is 1.
#' @param innerRadius Inner radius, in map units, of annulus moving window used for local TPI calculation.
#' Default is 2.
#' @param outerRadius Outer radius, in map units, of annulus moving window used for local TPI calculation.
#' Default is 10.
#' @param hsRadius Radius, in map units, of circular moving window used for hillslope TPI calculation.
#' Default is 50.
#' @param writeRaster TRUE or FALSE. Save output to disk. Default is FALSE.
#' @param outName Name of output raster with full file path and extension. Only required if writeRaster = TRUE.
#' @return Three-band SpatRaster object with bands named "tpi1", "sqrtslp", and "tpi2". If writeRaster = TRUE,
#' the raster is also written to disk.
#' @references
#' Maxwell, A.E., W.E. Odom, C.M. Shobe, D.H. Doctor, M.S. Bester, and T. Ore,
#' 2023. Exploring the influence of input feature space on CNN-based geomorphic
#' feature extraction from digital terrain data, Earth and Space Science,
#' 10: e2023EA002845. \doi{10.1029/2023EA002845}
#'
#' Horn, B.K.P., 1981. Hill shading and the reflectance map. Proceedings of the IEEE, 69(1), pp.14-47.
#' @examples
#' \dontrun{
#' pth <- "OUTPUT PATH"
#' dtm <- terra::rast(paste0(pth, "dtm.tif"))
#' tVisT <- makeTerrainVisTerra(dtm,
#'                              cellSize=1,
#'                              innerRadius=2,
#'                              outerRadius=10,
#'                              hsRadius=50,
#'                              writeRaster=TRUE,
#'                              outName=paste0(pth, "tVisTerra.tif"))
#' }
#' @export
makeTerrainVisTerra <- function(dtm,
                                cellSize = 1,
                                innerRadius = 2,
                                outerRadius = 10,
                                hsRadius = 50,
                                writeRaster = FALSE,
                                outName){
  slp <- terra::terrain(dtm, v = "slope", neighbors = 8, unit = "degrees")
  slp1 <- sqrt(slp)
  slp2 <- terra::clamp(slp1, 0, 10, values = TRUE)
  slp3 <- slp2/(10)
  message("Completed Slope.")

  fAnnulus <- MultiscaleDTM::annulus_window(radius = c(innerRadius,outerRadius), unit = "map", resolution = cellSize)
  fCircle <- MultiscaleDTM::circle_window(radius = c(hsRadius), unit = "map", resolution = cellSize)
  tpiC <- dtm - terra::focal(dtm, fCircle, "mean", na.rm = TRUE)
  tpiA <- dtm - terra::focal(dtm, fAnnulus, "mean", na.rm = TRUE)
  tpiC2 <- terra::clamp(tpiC, -10, 10, values = TRUE)
  tpiA2 <- terra::clamp(tpiA, -10, 10, values = TRUE)
  tpiC3 <- (tpiC2 - (-10))/(10-(-10))
  tpiA3 <- (tpiA2 - (-10))/(10-(-10))
  message("Completed TPIs.")

  stackOut <- c(tpiC3, slp3, tpiA3)
  names(stackOut) <- c("tpi1", "sqrtslp", "tpi2")

  if(writeRaster==TRUE){
    terra::writeRaster(stackOut, outName, overwrite = TRUE)
    message("Results stacked and written to disk.")
  }

  return(stackOut)
}
