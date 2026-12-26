#' Define a dataset using chips saved to disk
#'
#' Instantiate a subclass of torch::dataset() for geospatial semantic segmentation
#'
#' This function instantiates a subclass of torch::dataset() that loads
#' data generated using the makeChips() function. Can also
#' define random augmentations to combat overfitting. Note that horizontal and vertical
#' flips will affect the alignment of the image and associated mask chips. As a result,
#' the same augmentation will be applied to both the image and the mask. Changes in
#' brightness, contrast, gamma, hue, and saturation will not be applied to the masks
#' since alignment is not impacted by these transformations. Predictor variables are
#' generated with three dimensions (channel/variable, height, width) regardless of
#' the number of channels/variables. Masks are generated as three-dimensional tensors
#' with a single channel of class indices (1, height, width).
#'
#' When \code{useEdgeDist = TRUE} the dataset expects \code{chpDF} to contain a
#' \code{distPth} column (produced by \code{makeChipsDF} with \code{useEdgeDist = TRUE}).
#' Each distance chip is loaded as a single-band float32 tensor of shape (1, H, W).
#' Spatial augmentations (flips, rotation) are applied consistently across the image,
#' mask, and distance grid. Photometric augmentations (brightness, contrast, gamma,
#' hue, saturation) are applied to the image only and do not affect the distance grid.
#' When \code{useEdgeDist = TRUE} the returned list contains a third element named
#' \code{dist}. When training with luz, use \code{\link{callback_edge_dist}} to provide this element
#' to the loss. In a custom training loop, pass it as the third argument to the loss function.
#'
#' @param chpDF Data frame of image chip and mask paths created using makeChipsDF().
#' @param folder Full path or path relative to the working directory to the
#' folder containing the image chips and associated masks. You must include the
#' final forward slash in the path (e.g., "C:/data/chips/").
#' @param normalize TRUE or FALSE. Whether to apply normalization. If FALSE,
#' bMns and bSDs are ignored. Default is FALSE. If TRUE, you must provide bMns
#' and bSDs.
#' @param rescaleFactor A rescaling factor to rescale the bands to 0 to 1. For
#' example, this could be set to 255 to rescale 8-bit data. Default is 1 or no
#' rescaling.
#' @param mskRescale Can be used to rescale binary masks that are not scaled from
#' 0 to 1. For example, if masks are scaled from 0 and 255, you can divide by 255 to
#' obtain a 0 to 1 scale. Default is 1 or no rescaling.
#' @param mskAdd Value to add to mask class numeric codes. For example, if class indices
#' start at 0, 1 can be added so that indices start at 1. Default is 0 (return
#' original class codes). Note that several other functions in this package have a zeroStart
#' parameter. In those functions, zeroStart should be set to TRUE if the class codes returned by the
#' dataset start at 0 or FALSE if they start at 1. The importance of this arises from the use of one-hot
#' encoding internally, which requires that class indices start at 1.
#' @param bands Vector of bands to include. The default is to only include the
#' first 3 bands. If you want to use a different subset of bands, you must provide
#' a vector of band indices here to override the default.
#' @param bMns Vector of band means. Length should be the same as the number of bands.
#' Normalization is applied before any rescaling within the function.
#' @param bSDs Vector of band standard deviations. Length should be the same
#' as the number of bands. Normalization is applied before any rescaling.
#' @param doAugs TRUE or FALSE. Whether or not to apply data augmentations to combat
#' overfitting. If FALSE, all augmentation parameters are ignored. Data augmentations
#' are generally only applied to the training set. Default is FALSE.
#' @param maxAugs 0 to 8. Maximum number of random augmentations to apply. Default is 0
#' or no augmentations. Must be changed if augmentations are desired.
#' @param probVFlip 0 to 1. Probability of applying vertical flips. Default is 0
#' or no augmentations. Must be changed if augmentations are desired.
#' @param probHFlip 0 to 1. Probability of applying horizontal flips. Default is 0
#' or no augmentations. Must be changed if augmentations are desired.
#' @param probRotation 0 to 1. Probability of applying rotation by 0-, 90-, 180- or 270-degrees.
#' Default is 0 or no augmentations. Must be changed if augmentations are desired.
#' @param probBrightness 0 to 1. Probability of applying brightness augmentation.
#' Default is 0 or no augmentations. Must be changed if augmentations are desired.
#' @param probContrast 0 to 1. Probability of applying contrast augmentations.
#' Default is 0 or no augmentations. Must be changed if augmentations are desired.
#' @param probGamma 0 to 1. Probability of applying gamma augmentations. Default is 0
#' or no augmentations. Must be changed if augmentations are desired.
#' @param probHue 0 to 1. Probability of applying hue augmentations. Default is 0
#' or no augmentations. Must be changed if augmentations are desired.
#' This is only applicable to RGB data.
#' @param probSaturation 0 to 1. Probability of applying saturation augmentations.
#' Default is 0 or no augmentations. Must be changed if augmentations are desired.
#' This is only applicable to RGB data.
#' @param brightFactor Vector of smallest and largest brightness adjustment factors.
#' Random value will be selected between these extremes. The default is 0.8 to 1.2.
#' Can be any non-negative number. For example, 0 gives a black image, 1 gives the original
#' image, and 2 increases the brightness by a factor of 2.
#' @param contrastFactor Vector of smallest and largest contrast adjustment factors.
#' Random value will be selected between these extremes. The default is 0.8 to 1.2.
#' Can be any non-negative number. For example, 0 gives a solid gray image, 1 gives the original
#' image, and 2 increases the contrast by a factor of 2.
#' @param gammaFactor Vector of smallest and largest gamma values and gain value
#' for a total of 3 values. Random value will be selected between these extremes.
#' The default gamma value range is 0.8 to 1.2 and the default gain is 1. The gain
#' is not randomly altered, only the gamma. Non-negative real number. A gamma larger
#' than 1 makes the shadows darker while a gamma smaller than 1 makes dark regions
#' lighter.
#' @param hueFactor Vector of smallest and largest hue adjustment factors.
#' Random value will be selected between these extremes. The default is -0.2 to 0.2.
#' Should be in range -0.5 to 0.5. 0.5 and -0.5 give complete reversal of hue channel
#' in HSV space in positive and negative direction, respectively. 0 means no shift.
#' Therefore, both -0.5 and 0.5 will give an image with complementary colors while
#' 0 gives the original image.
#' @param saturationFactor Vector of smallest and largest saturation adjustment factors.
#' Random value will be selected between these extremes. The default is 0.8 to 1.2.
#' For example, 0 will give a black-and-white image, 1 will give the original image, and 2 will
#' enhance the saturation by a factor of 2.
#' @param useEdgeDist TRUE or FALSE. Whether to load and return the distance-to-class-boundary
#' grid for each chip. Requires a \code{distPth} column in \code{chpDF}, produced by
#' \code{makeChipsDF} with \code{useEdgeDist = TRUE}. When TRUE, the returned list
#' includes a \code{dist} element of shape (1, H, W). Default is FALSE.
#' @return A dataset object that can be provided to torch::dataloader(). Each item is a
#' named list with elements \code{image} and \code{mask}. When \code{useEdgeDist = TRUE}
#' a third element \code{dist} is also returned.
#' @examples
#' \dontrun{
#' #Define training dataset and augmentations
#' trainDS <- defineSegDataSet(
#'   chpDF=trainDF,
#'   folder="PATH TO CHIPS FOLDER",
#'   normalize = FALSE,
#'   rescaleFactor = 255,
#'   mskRescale= 255,
#'   bands = c(1,2,3),
#'   mskAdd=1,
#'   useEdgeDist=TRUE,
#'   doAugs = TRUE,
#'   maxAugs = 1,
#'   probVFlip = .5,
#'   probHFlip = .5,
#'   probBrightness = 0,
#'   probContrast = 0,
#'   probGamma = 0,
#'   probHue = 0,
#'   probRotation = 0,
#'   probSaturation = 0,
#'   brightFactor = c(.9,1.1),
#'   contrastFactor = c(.9,1.1),
#'   gammaFactor = c(.9, 1.1, 1),
#'   hueFactor = c(-.1, .1),
#'   saturationFactor = c(.9, 1.1))
#' }
#' @export
defineSegDataSet <- torch::dataset(

  name = "segDataSet",

  initialize = function(chpDF,
                        folder,
                        normalize = FALSE,
                        rescaleFactor = 1,
                        mskRescale=1,
                        mskAdd=0,
                        bands = c(1,2,3),
                        bMns=1,
                        bSDs=1,
                        doAugs = FALSE,
                        maxAugs = 0,
                        probVFlip = 0,
                        probHFlip = 0,
                        probRotation = 0,
                        probBrightness = 0,
                        probContrast = 0,
                        probGamma = 0,
                        probHue = 0,
                        probSaturation = 0,
                        brightFactor = c(.8,1.2),
                        contrastFactor = c(.8,1.2),
                        gammaFactor = c(.8, 1.2, 1),
                        hueFactor = c(-.2, .2),
                        saturationFactor = c(.8, 1.2),
                        useEdgeDist = FALSE){
     self$chpDF <- chpDF
     self$folder <- folder
     self$normalize <- normalize
     self$rescaleFactor <- rescaleFactor
     self$mskRescale <- mskRescale
     self$mskAdd <- mskAdd
     self$bands <- bands
     self$bMns <- bMns
     self$bSDs <- bSDs
     self$doAugs <- doAugs
     self$maxAugs <- maxAugs
     self$probVFlip <- probVFlip
     self$probHFlip <- probHFlip
     self$probRotation <- probRotation
     self$probBrightness <- probBrightness
     self$probContrast <- probContrast
     self$probGamma <- probGamma
     rgbOK <- !doAugs || .rgbAugOK(bands, probHue, probSaturation)
     self$probHue <- if(rgbOK) probHue else 0
     self$probSaturation <- if(rgbOK) probSaturation else 0
     self$brightFactor <- brightFactor
     self$contrastFactor <- contrastFactor
     self$gammaFactor <- gammaFactor
     self$hueFactor <- hueFactor
     self$saturationFactor <- saturationFactor
     self$useEdgeDist <- useEdgeDist
   },

  .getitem = function(i){
     image_name <- unlist(self$chpDF[i, "chpPth"], use.names=FALSE)
     mask_name  <- unlist(self$chpDF[i, "mskPth"], use.names=FALSE)
     image <- terra::rast(paste0(self$folder, image_name))
     mask  <- terra::rast(paste0(self$folder, mask_name))

     if (self$useEdgeDist) {
       dist_name <- unlist(self$chpDF[i, "distPth"], use.names=FALSE)
       dist <- terra::rast(paste0(self$folder, dist_name))
       dist <- terra::as.array(dist)
       dist <- torch::torch_tensor(dist, dtype=torch::torch_float32())
       dist <- dist$permute(c(3L, 1L, 2L))
     }

     image <- terra::subset(image, self$bands)

     image <- terra::as.array(image)
     mask  <- terra::as.array(mask)/self$mskRescale
     mask  <- mask + self$mskAdd

     image <- torch::torch_tensor(image, dtype=torch::torch_float32())
     image <- image$permute(c(3,1,2))

     mask <- torch::torch_tensor(mask, dtype=torch::torch_long())
     mask <- mask$permute(c(3,1,2))

     if(self$normalize == TRUE){
       image <- torchvision::transform_normalize(image, self$bMns, self$bSDs, inplace = FALSE)
     }

     image <- torch::torch_div(image, self$rescaleFactor)

     if(self$doAugs == TRUE){

       probVFlipX      <- runif(1) < self$probVFlip
       probHFlipX      <- runif(1) < self$probHFlip
       probBrightnessX <- runif(1) < self$probBrightness
       probContrastX   <- runif(1) < self$probContrast
       probGammaX      <- runif(1) < self$probGamma
       probHueX        <- runif(1) < self$probHue
       probSaturationX <- runif(1) < self$probSaturation
       probRotateX     <- runif(1) < self$probRotation

       augIndex <- sample(c(1:8), self$maxAugs, replace=FALSE)

       if(probVFlipX == TRUE & 1 %in% augIndex){
         image <- torchvision::transform_vflip(image)
         mask  <- torchvision::transform_vflip(mask)
         if (self$useEdgeDist) dist <- torchvision::transform_vflip(dist)
       }

       if(probHFlipX == TRUE & 2 %in% augIndex){
         image <- torchvision::transform_hflip(image)
         mask  <- torchvision::transform_hflip(mask)
         if (self$useEdgeDist) dist <- torchvision::transform_hflip(dist)
       }

       if(probBrightnessX == TRUE & 3 %in% augIndex){
         brightFactor = runif(1, self$brightFactor[1], self$brightFactor[2])
         image <- .photoAug(image, "brightness", brightFactor)
       }

       if(probContrastX == TRUE & 4 %in% augIndex){
         contrastFactor = runif(1, self$contrastFactor[1], self$contrastFactor[2])
         image <- .photoAug(image, "contrast", contrastFactor)
       }

       if(probGammaX == TRUE & 5 %in% augIndex){
         gainIn = self$gammaFactor[3]
         gammaFactor = runif(1, self$gammaFactor[1], self$gammaFactor[2])
         image <- .photoAug(image, "gamma", gammaFactor, gain=gainIn)
       }

       if(probHueX == TRUE & 6 %in% augIndex){
         hueFactor = runif(1, self$hueFactor[1], self$hueFactor[2])
         image <- .photoAug(image, "hue", hueFactor)
       }

       if(probSaturationX == TRUE & 7 %in% augIndex){
         saturationFactor = runif(1, self$saturationFactor[1], self$saturationFactor[2])
         image <- .photoAug(image, "saturation", saturationFactor)
       }

       if(probRotateX == TRUE & 8 %in% augIndex){
         selectedAngle <- dplyr::sample_n(data.frame(angles = c(0, 90, 180, 270)), 1, replace=FALSE)[1,1]
         image <- torchvision::transform_rotate(image, angle=selectedAngle)
         mask  <- torchvision::transform_rotate(mask, angle=selectedAngle)
         if (self$useEdgeDist) dist <- torchvision::transform_rotate(dist, angle=selectedAngle)
       }
     }

     if (self$useEdgeDist) {
       return(list(image=image, mask=mask, dist=dist))
     }
     return(list(image=image, mask=mask))
   },

   .length = function(){
     return(nrow(self$chpDF))
   }
)
