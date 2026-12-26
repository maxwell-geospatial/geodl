#' Assess predictions at point locations
#'
#' Assess semantic segmentation model using point locations
#'
#' This function generates a set of summary assessment metrics when provided
#' reference and predicted classes. Results are returned as a list object. For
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
#' @param reference Data frame column or vector of reference classes.
#' @param predicted Data frame column or vector of predicted classes.
#' @param multiclass TRUE or FALSE. If more than two classes are differentiated,
#' use TRUE. If only two classes are differentiated and there are positive and
#' background/negative classes, use FALSE. Default is TRUE.
#' @param mappings Vector of class names. These must be in the same order
#' as the factor levels so that they are correctly matched to the correct category.
#' If no mappings are provided, then the factor levels are used by default. For a
#' binary classification, it is assumed that the first class is "Background" and
#' the second class is "Positive".
#' @param aliases Optional vector of display names used to label the output (confusion
#' matrix row/column names, class name lists, and metric name vectors). Must be the
#' same length as \code{mappings} and provided in the same order. If NULL (default),
#' the \code{mappings} values are used as labels.
#' @param decimals Number of decimal places to return for assessment metrics. Default is 4.
#' @return List object containing the resulting metrics and ancillary information.
#' @examples
#' #Multiclass example
#'
#' #Generate example data as data frame of class predictions
#' inDF <- data.frame(ref = sample(c("Class A", "Class B", "Class C"), 1000, replace=TRUE),
#' pred = sample(c("Class A", "Class B", "Class C"), 1000, replace=TRUE))
#'
#' #Calculate metrics
#' metsOut <- assessPnts(reference=inDF$ref,
#'                      predicted=inDF$pred,
#'                      multiclass=TRUE,
#'                      mappings = c("Class A", "Class B", "Class C"),
#'                      decimals=4)
#'
#' print(metsOut)
#'
#' #Multiclass example with aliases to rename output labels
#' inDF2 <- data.frame(ref  = sample(c("cls_a", "cls_b", "cls_c"), 1000, replace=TRUE),
#'                     pred = sample(c("cls_a", "cls_b", "cls_c"), 1000, replace=TRUE))
#'
#' metsOut2 <- assessPnts(reference=inDF2$ref,
#'                        predicted=inDF2$pred,
#'                        multiclass=TRUE,
#'                        mappings = c("cls_a", "cls_b", "cls_c"),
#'                        aliases  = c("Class A", "Class B", "Class C"),
#'                        decimals=4)
#'
#' print(metsOut2)
#'
#' #Binary example
#'
#' #Generate example data as data frame of class predictions
#' inDF <- data.frame(ref = sample(c("Background", "Positive"), 1000, replace=TRUE),
#'                   pred = sample(c("Background", "Positive"), 1000, replace=TRUE))
#'
#' #Calculate metrics
#' metsOut <- assessPnts(reference=inDF$ref,
#'                      predicted=inDF$pred,
#'                      multiclass=FALSE,
#'                      mappings = c("Background", "Positive"),
#'                      decimals=4)
#'
#' print(metsOut)
#' @export
assessPnts <- function(reference,
                      predicted,
                      multiclass=TRUE,
                      mappings = levels(as.factor(reference)),
                      aliases = NULL,
                      decimals=4){

  if (!is.null(aliases) && length(aliases) != length(mappings))
    stop("'aliases' must be the same length as 'mappings'.")

  labels <- if (!is.null(aliases)) aliases else mappings

  if(multiclass == TRUE){
    reference <- factor(reference, levels=mappings)
    predicted  <- factor(predicted,  levels=mappings)
    t1 <- table(predicted, reference)

    colnames(t1) <- labels
    rownames(t1) <- labels
    dimnames(t1) <- stats::setNames(dimnames(t1),c("Predicted", "Reference"))

    diag1 <- diag(t1)
    col1 <- colSums(t1)
    row1 <- rowSums(t1)

    pa <- diag1/col1
    ua <- diag1/row1
    names(pa) <- labels
    names(ua) <- labels

    f1 <- (2*pa*ua)/(pa+ua)
    names(f1) <- labels

    aUA <- mean(ua)
    aPA <- mean(pa)
    oa <- sum(diag1)/sum(t1)
    aF1 <- (2*aUA*aPA)/(aUA+aPA)
    results <- list(Classes = labels,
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
    reference <- factor(reference, levels=mappings, ordered=TRUE)
    predicted <- factor(predicted, levels=mappings, ordered=TRUE)

    t1 <- table(predicted, reference)

    colnames(t1) <- labels
    rownames(t1) <- labels
    dimnames(t1) <- stats::setNames(dimnames(t1),c("Predicted", "Reference"))

    diag1 <- diag(t1)
    col1 <- colSums(t1)
    row1 <- rowSums(t1)

    pa <- diag1/col1
    ua <- diag1/row1
    names(pa) <- labels
    names(ua) <- labels

    f1 <- (2*pa*ua)/(pa+ua)
    names(f1) <- labels

    aUA <- mean(ua)
    aPA <- mean(pa)
    oa <- sum(diag1)/sum(t1)
    f1bi <- (2*ua[2]*pa[2])/(ua[2]+pa[2])
    results <- list(Classes = labels,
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
