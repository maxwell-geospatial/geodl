#' Predict to spatial data
#'
#' Apply a trained semantic segmentation model to predict back to geospatial raster data
#'
#' This function generates a pixel-by-pixel prediction using input data and a
#' trained semantic segmentation model. Can return either hard classifications, logits, or
#' rescaled logits with a sigmoid or softmax activation applied. Note that this package treats
#' all problems as multiclass problems and does not differentiate between binary and multiclass
#' classification. As a result, in our workflow the multiclass mode should be used. Result is written
#' to disk and provided as a SpatRaster object that references the file on disk. The image is read, predicted,
#' and written one row of chips at a time. So, memory use depends on the width of the image and chpSize as
#' opposed to the number of rows in the image. predOut cannot be the same file as the input image.
#'
#' @param imgIn Input image to classify. Can be a file path (full or relative to
#' current working directory) or a SpatRaster object. Should have the same number
#' of bands as the data used to train the model. Bands must also be in the same
#' order.
#' @param model Instantiated model object as nn_module subclass as opposed to luz fitted object.
#' Make sure to place model in evaluation mode.
#' @param predOut Name of output prediction with full path or path relative to
#' the working directory. Must also include the file extension (e.g., ".tif").
#' @param mode Either "multiclass" or "binary". Default is "multiclass". If model
#' returns a single logit for the positive case, should be "binary". If two or more
#' class logits are returned, this should be "multiclass". This package treats all cases as multiclass.
#' @param predType "class", "logit", or "prob". Default is "class". Whether to generate a "hard"
#' classification ("class"), logit(s) ("logit"), or rescaled logit(s) ("prob") with a
#' sigmoid or softmax activation applied for the positive class or each predicted class.
#' If "class", a single-band raster of class indices is returned. If "logit" or "prob",
#' the positive class probability is returned as a single-band raster grid for a binary
#' classification. If "logit" or "prob" for a multiclass problem, a multiband raster grid
#' is returned with a channel for each class.
#' @param biThresh When mode = "binary" and predType = "class", threshold to use to indicate
#' the presence class. This threshold is applied to the rescaled logits after a sigmoid
#' activation is applied. Default is 0.5. If the rescaled logit is greater than or equal
#' to this threshold, pixel will be mapped to the positive case. Otherwise, it will be
#' mapped to the negative or background class. This parameter is ignored for multiclass classification.
#' @param doPad TRUE or FALSE. Whether or not to add padding to chips. This is only necessary when using defineTerrainSeg().
#' Default is FALSE.
#' @param predPad Only needed when using defineTerrainSeg() and doPad = TRUE. Should be the same
#' as tCrop parameter in defineTerrainSeg(). Default is 0.
#' @param useCUDA TRUE or FALSE. Whether or not to perform the inference on a GPU.
#' If TRUE, the GPU is used. If FALSE, the CPU is used. Must have access to a CUDA-
#' enabled graphics card. Default is FALSE. Note that using a GPU significantly
#' speeds up inference.
#' @param nCls Number of classes being differentiated. Should be 1 for a binary
#' classification problem where only the positive case logit is predicted or
#' the number of classes being differentiated for a multiclass classification problem.
#' @param chpSize Size of image chips that will be fed through the prediction process.
#' We recommend using the size of the image chips used to train the model. However,
#' this is not strictly necessary.
#' @param stride_x Stride in the x direction. We recommend using a 50% overlap. Strides larger than
#' chpSize - 2*crop would leave gaps between chips and are reduced to that value with a warning.
#' @param stride_y Stride in the y direction. We recommend using a 50% overlap. See stride_x.
#' @param crop Number of rows and columns to crop from each side of the image chip
#' to reduce edge effects. We recommend at least 20.
#' @param nChn Number of input channels. Default is 3.
#' @param normalize TRUE or FALSE. Whether to apply normalization. If FALSE,
#' bMns and bSDs are ignored. Default is FALSE. If TRUE, you must provide bMns
#' and bSDs. This should match the setting used in defineSegDataSet().
#' @param bMns Vector of band means. Length should be the same as the number of bands.
#' Normalization is applied before any rescaling within the function. This should
#' match the setting used in defineSegDataSet() when model was trained.
#' @param bSDs Vector of band standard deviations. Length should be the same
#' as the number of bands. Normalization is applied before any rescaling within
#' the function. This should match the setting used in defineSegDataSet().
#' @param rescaleFactor A rescaling factor to rescale the bands to 0 to 1. For
#' example, this could be set to 255 to rescale 8-bit data. Default is 1 or no
#' rescaling. This should match the setting used in defineSegDataSet().
#' @param usedDS TRUE or FALSE. If model is configured to use deep supervision,
#' this must be set to TRUE. Default is FALSE, or it is assumed that deep supervision
#' is not used.
#' @return A SpatRaster object and a raster grid saved to disk of predicted class
#' indices (predType = "class"), logits (predType = "logit"), or rescaled logits
#' (predType = "prob").
#' @examples
#' \dontrun{
#' #Predict classification
#' predCls <- predictSpatial(imgIn="INPUT IMAGE NAME AND PATH",
#'                           model=model,
#'                           predOut="OUTPUT RASTER NAME AND PATH",
#'                           mode="multiclass",
#'                           predType="class",
#'                           useCUDA=TRUE,
#'                           nCls=2,
#'                           chpSize=256,
#'                           stride_x=128,
#'                           stride_y=128,
#'                           crop=50,
#'                           nChn=3,
#'                           normalize=FALSE,
#'                           rescaleFactor=255,
#'                           usedDS=FALSE)
#' }
#' @export
#' @importFrom stats predict
predictSpatial <- function(imgIn,
                           model,
                           predOut,
                           mode="multiclass",
                           predType="class",
                           biThresh = 0.5,
                           doPad = FALSE,
                           predPad = 0,
                           useCUDA=FALSE,
                           nCls,
                           chpSize,
                           stride_x,
                           stride_y,
                           crop,
                           nChn=3,
                           normalize=FALSE,
                           bMns,
                           bSDs,
                           rescaleFactor=1,
                           usedDS=FALSE){

  model2 <- model
  model2$eval()
  if (useCUDA) model2$cuda()

  # Accept either a file path or an existing SpatRaster
  if (!inherits(imgIn, "SpatRaster")) {
    imgIn <- terra::rast(imgIn)
  }
  image <- imgIn

  # One band per class for multiclass logits/probabilities; otherwise a single band
  outBands <- if(mode == "multiclass" & predType %in% c("logit", "prob")) nCls else 1

  size       <- chpSize
  n_channels <- nChn
  across_cnt <- terra::ncol(image)
  down_cnt   <- terra::nrow(image)

  if (size > across_cnt || size > down_cnt) {
    stop("chpSize (", size, ") is larger than one or both image dimensions (",
         down_cnt, " rows x ", across_cnt, " cols).")
  }

  # Each chip only contributes its center once the margins are cropped, so a
  # larger stride would leave unpredicted gaps between chips.
  maxStride <- size - (2 * crop)
  if (maxStride < 1) {
    stop("crop must be less than half of chpSize.")
  }
  if (stride_x > maxStride || stride_y > maxStride) {
    warning("stride_x and stride_y cannot be larger than chpSize - 2*crop (", maxStride,
            ") without leaving gaps in the prediction. Using a stride of ", maxStride, " where needed.")
    stride_x <- min(stride_x, maxStride)
    stride_y <- min(stride_y, maxStride)
  }

  if (terra::nlyr(image) < n_channels) {
    stop("nChn (", n_channels, ") is larger than the number of bands in the image (",
         terra::nlyr(image), ").")
  }

  outGrd <- terra::rast(image[[1]], nlyrs = outBands)
  names(outGrd) <- if(outBands > 1) paste0("Class_", seq_len(outBands)) else "Class"

  # Only read the bands that are used
  if (terra::nlyr(image) > n_channels) {
    image <- image[[seq_len(n_channels)]]
    if (normalize == TRUE) {
      if (length(bMns) > n_channels) bMns <- bMns[seq_len(n_channels)]
      if (length(bSDs) > n_channels) bSDs <- bSDs[seq_len(n_channels)]
    }
  }

  # First column and row of each chip. Chips that extend past the right or bottom edge
  # are shifted back inside the image, and repeated positions are dropped.
  colStarts <- unique(pmin(seq(1, across_cnt, by = stride_x), across_cnt - size + 1))
  rowStarts <- unique(pmin(seq(1, down_cnt,   by = stride_y), down_cnt - size + 1))

  # Where chips overlap, the later chip is used. So, each chip only has to fill the
  # cells from its cropped top/left margin up to where the next chip takes over.
  colFrom <- ifelse(colStarts == 1, 1, colStarts + crop)
  rowFrom <- ifelse(rowStarts == 1, 1, rowStarts + crop)
  colTo   <- c(colFrom[-1] - 1, across_cnt)
  rowTo   <- c(rowFrom[-1] - 1, down_cnt)

  message(paste0("Processing ",
                 as.character(length(colStarts)),
                 " columns by ",
                 as.character(length(rowStarts)),
                 " rows."))

  device <- if(useCUDA == TRUE) "cuda" else "cpu"

  terra::readStart(image)
  on.exit(terra::readStop(image), add = TRUE)

  # Do not leave a partial prediction on disk if processing stops early
  writing <- FALSE
  on.exit(if(writing){
    try(terra::writeStop(outGrd), silent = TRUE)
    unlink(predOut)
  }, add = TRUE)

  # Process one row of chips at a time so that neither the full image nor the full
  # prediction has to be held in memory
  for(i in seq_along(rowStarts)){
    vals <- terra::readValues(image, row = rowStarts[i], nrows = size, mat = TRUE)
    storage.mode(vals) <- "double"

    # terra provides values in row-major order: (cells, bands) -> (bands, rows, columns)
    strip <- torch::torch_tensor(vals, dtype = torch::torch_float32())
    rm(vals)
    strip <- strip$t()$reshape(c(n_channels, size, across_cnt))$to(device = device)

    if(normalize == TRUE){
      strip <- torchvision::transform_normalize(strip,
                                                bMns,
                                                bSDs,
                                                inplace = FALSE)
    }
    strip <- strip / rescaleFactor

    nRows  <- rowTo[i] - rowFrom[i] + 1
    rowOff <- rowFrom[i] - rowStarts[i] + 1
    result <- torch::torch_zeros(c(outBands, nRows, across_cnt), device = device)

    for(j in seq_along(colStarts)){
      ten1 <- strip$narrow(3, colStarts[j], size)$contiguous()$unsqueeze(1)

      torch::with_no_grad({
        preds <- model2(ten1)
      })

      if(usedDS == TRUE){
        preds <- preds[[1]]
      }

      if(mode == "multiclass"){
        if(predType == "prob"){
          preds <- torch::nnf_softmax(preds, dim=2)
        }else if(predType != "logit"){
          preds <- torch::torch_argmax(preds, dim=2)
        }
      }else{
        if(predType == "prob"){
          preds <- torch::nnf_sigmoid(preds)
        }else if(predType != "logit"){
          preds <- torch::nnf_sigmoid(preds) >= biThresh
        }
      }

      if(length(dim(preds)) == 4){
        preds <- torch::torch_squeeze(preds, dim=1)
      }

      if(doPad == TRUE){
        preds <- torch::nnf_pad(preds, pad = c(predPad, predPad, predPad, predPad), mode = "constant", value = 0)
      }

      nCols  <- colTo[j] - colFrom[j] + 1
      colOff <- colFrom[j] - colStarts[j] + 1
      result$narrow(3, colFrom[j], nCols)$copy_(
        preds$narrow(1, 1, outBands)$narrow(2, rowOff, nRows)$narrow(3, colOff, nCols)
      )
    }

    # The output is opened after the first row of chips succeeds, so that a problem with
    # the model or settings does not remove an existing file
    if(!writing){
      terra::writeStart(outGrd, predOut, overwrite = TRUE)
      writing <- TRUE
    }
    terra::writeValues(outGrd, as.numeric(result$flatten()$cpu()), rowFrom[i], nRows)

    # Tensors are only released once R collects them
    rm(strip, result, ten1, preds)
    gc(verbose = FALSE)
  }

  outGrd <- terra::writeStop(outGrd)
  writing <- FALSE

  message("Prediction completed!")
  return(outGrd)
}
