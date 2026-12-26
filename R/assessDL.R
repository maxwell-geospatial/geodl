#' Assess a model using a DataLoader
#'
#' Assess semantic segmentation model using all samples in a torch DataLoader.
#'
#' This function generates a set of summary assessment metrics based on all samples
#' within a torch data loader. Results are returned as a list object. For
#' multiclass assessment, the class names ($Classes), count of samples per class
#' in the reference data ($referenceCounts), count of samples per class in the
#' predictions ($predictionCounts), confusion matrix ($confusionMatrix),
#' aggregated assessment metrics ($aggMetrics) (OA = overall accuracy, macroF1 = macro-averaged
#' class aggregated F1-score, macroPA = macro-averaged class aggregated producer's
#' accuracy or recall, and macroUA = macro-averaged class aggregated user's accuracy or
#' precision), class-level user's accuracies or precisions ($userAccuracies),
#' class-level producer's accuracies or recalls ($producerAccuracies), and class-level
#' F1-scores ($f1Scores). For a binary case, the $Classes, $referenceCounts,
#' $predictionCounts, and $confusionMatrix objects are also returned; however, the $aggMetrics
#' object is replaced with $Mets, which stores the following metrics: overall accuracy, recall,
#' precision, specificity, negative predictive value (NPV), and F1-score.
#' For binary cases, the second class is assumed to be the positive case.
#'
#'
#' @param dl torch DataLoader object.
#' @param model instantiated model object as nn_module subclass as opposed to luz fitted object.
#' The model is placed in evaluation mode by this function.
#' @param multiclass TRUE or FALSE. If more than two classes are differentiated,
#' use TRUE. If only two classes are differentiated and there are positive and
#' background/negative classes, use FALSE. Default is TRUE. For binary cases, the second
#' class is assumed to be the positive case.
#' @param batchSize Not used. The mini-batch size is determined by the DataLoader. Retained for backward
#' compatibility.
#' @param size Not used. The chip size is determined by the DataLoader. Retained for backward compatibility.
#' @param nCls number of classes being differentiated.
#' @param cCodes class indices as a vector of integer values equal in length to the number of
#' classes.
#' @param cNames class names as a vector of character strings with a length equal to the
#' number of classes and in the correct order. Class codes and names are matched by position in
#' the cCodes and cNames vectors. The first class predicted by the model is matched to the first
#' code, the second to the second code, and so on. For a binary case, the rows and columns of the confusion
#' matrix are named "Negative" (first class) and "Positive" (second class) as opposed to using these names.
#' @param cropFactorMsk Number of rows and columns of cells to not include in assessment to
#' minimize edge effects for reference mask. Default is 0 or no cropping.
#' @param cropFactorPred Number of rows and columns of cells to not include in assessment to
#' minimize edge effects for prediction. Default is 0 or no cropping.
#' @param usedDS TRUE or FALSE. Whether or not deep supervision was used. Default is FALSE, or
#' it is assumed that deep supervision was not used.
#' @param useCUDA TRUE or FALSE. Whether or not to use GPU. Default is FALSE, or GPU is not used.
#' We recommend using a CUDA-enabled GPU if one is available since this will speed up computation.
#' @param decimals Number of decimal places to return for assessment metrics. Default is 4.
#' @return List object containing the resulting metrics and ancillary information.
#' @examples
#' \dontrun{
#' metricsOut <- assessDL(dl=testDL,
#'                        model=model,
#'                        nCls=2,
#'                        multiclass=FALSE,
#'                        cCodes=c(1,2),
#'                        cNames=c("Not Mine", "Mine"),
#'                        usedDS=FALSE,
#'                        useCUDA=TRUE,
#'                        decimals=4)
#' }
#' @export
#' @importFrom stats predict
assessDL <- function(dl,
                     model,
                     multiclass=TRUE,
                     batchSize,
                     size,
                     nCls,
                     cCodes,
                     cNames,
                     cropFactorMsk=0,
                     cropFactorPred=0,
                     usedDS=FALSE,
                     useCUDA=FALSE,
                     decimals=4){

  if(length(cCodes) != nCls){
    stop("cCodes must have a length equal to nCls.")
  }

  model$eval()

  # Confusion matrix counts (rows = predicted, columns = reference). Predicted
  # class i corresponds to cCodes[i], so row/column order always follows cCodes.
  cm <- matrix(0, nrow=nCls, ncol=nCls)
  unknownRef <- FALSE

  # disable gradient tracking to reduce memory usage
  torch::with_no_grad({
    coro::loop(for (b in dl) {

      images <- b$image
      if(useCUDA == TRUE){
        images <- images$to(device="cuda")
      }

      preds <- model(images)

      if(usedDS==TRUE){
        preds <- preds[[1]]
      }

      # Crop the predictions, not the model input, so that edge effects are removed
      preds <- cropTensor(preds, crpFactor=cropFactorPred)
      masks <- cropTensor(b$mask, crpFactor=cropFactorMsk)

      predi <- torch::torch_argmax(preds, dim=2)$to(device="cpu")
      refi <- masks$squeeze(2)$to(device="cpu")

      if(!identical(as.integer(predi$shape), as.integer(refi$shape))){
        stop("Predictions and masks have different spatial dimensions after cropping. ",
             "Check cropFactorPred and cropFactorMsk.")
      }

      predV <- as.numeric(as.array(predi))
      refV <- match(as.numeric(as.array(refi)), cCodes)
      if(anyNA(refV)) unknownRef <- TRUE

      cm <- cm + unclass(table(factor(predV, levels=seq_len(nCls)),
                               factor(refV, levels=seq_len(nCls))))
    })
  })

  if(unknownRef){
    warning("Some mask values are not in cCodes. These pixels were excluded from the assessment.")
  }

  t1 <- as.table(unname(cm))

  if(multiclass == TRUE){
    colnames(t1) <- cNames
    rownames(t1) <- cNames
    dimnames(t1) <- stats::setNames(dimnames(t1),c("Predicted", "Reference"))

    diag1 <- diag(t1)
    col1 <- colSums(t1)
    row1 <- rowSums(t1)

    pa <- diag1/col1
    ua <- diag1/row1
    names(pa) <- cNames
    names(ua) <- cNames

    f1 <- (2*pa*ua)/(pa+ua)
    names(f1) <- cNames

    aUA <- mean(ua)
    aPA <- mean(pa)
    oa <- sum(diag1)/sum(t1)
    aF1 <- (2*aUA*aPA)/(aUA+aPA)
    results <- list(Classes = cNames,
                    referenceCounts = col1,
                    predictionCounts = row1,
                    confusionMatrix = t1,
                    aggMetrics = data.frame(OA = round(oa, digits=decimals),
                                            macroF1 = round(aF1, digits=decimals),
                                            macroPA = round(aPA, digits=decimals),
                                            macroUA = round(aUA, digits=decimals)),
                    userAccuracies = round(ua, digits=decimals),
                    producerAccuracies = round(pa, digits=decimals),
                    f1Scores = round(f1, digits=decimals))
  }else{
    colnames(t1) <- c("Negative", "Positive")
    rownames(t1) <- c("Negative", "Positive")
    dimnames(t1) <- stats::setNames(dimnames(t1),c("Predicted", "Reference"))

    diag1 <- diag(t1)
    col1 <- colSums(t1)
    row1 <- rowSums(t1)

    pa <- diag1/col1
    ua <- diag1/row1
    names(pa) <- cNames
    names(ua) <- cNames

    f1 <- (2*pa*ua)/(pa+ua)
    names(f1) <- cNames

    aUA <- mean(ua)
    aPA <- mean(pa)
    oa <- sum(diag1)/sum(t1)
    f1bi <- (2*ua[2]*pa[2])/(ua[2]+pa[2])
    results <- list(Classes = cNames,
                    referenceCounts = col1,
                    predictionCounts = row1,
                    confusionMatrix = t1,
                    Mets = data.frame(OA = round(oa, digits=decimals),
                                      Recall = round(pa[2], digits=decimals),
                                      Precision = round(ua[2], digits=decimals),
                                      Specificity = round(pa[1], digits=decimals),
                                      NPV = round(ua[1], digits=decimals),
                                      F1Score = round(f1bi, digits=decimals)
                    )
    )
  }

  return(results)

}


