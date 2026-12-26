ref <- c(1, 1, 2, 2, 3, 3, 1, 2, 3)
prd <- c(1, 1, 2, 2, 2, 3, 1, 1, 3)
cls <- c("W", "F", "B")
# Rows are predictions and columns are reference
cm <- matrix(c(3, 0, 0, 1, 2, 0, 0, 1, 2), 3)

check_multiclass <- function(x) {
  expect_equal(matrix(x$confusionMatrix, 3), cm)
  expect_equal(names(dimnames(x$confusionMatrix)), c("Predicted", "Reference"))
  expect_equal(x$referenceCounts, c(W = 3, F = 3, B = 3))
  expect_equal(x$predictionCounts, c(W = 4, F = 3, B = 2))
  expect_equal(x$userAccuracies, c(W = .75, F = 2 / 3, B = 1), tolerance = 1e-4)
  expect_equal(x$producerAccuracies, c(W = 1, F = 2 / 3, B = 2 / 3), tolerance = 1e-4)
  expect_equal(x$f1Scores, c(W = 6 / 7, F = 2 / 3, B = .8), tolerance = 1e-4)
  expect_equal(x$aggMetrics$OA, 7 / 9, tolerance = 1e-4)
  ua <- mean(c(.75, 2 / 3, 1))
  pa <- mean(c(1, 2 / 3, 2 / 3))
  expect_equal(x$aggMetrics$macroUA, ua, tolerance = 1e-4)
  expect_equal(x$aggMetrics$macroPA, pa, tolerance = 1e-4)
  expect_equal(x$aggMetrics$macroF1, 2 * ua * pa / (ua + pa), tolerance = 1e-4)
}

check_binary <- function(x) {
  # TP = 2, FP = 1, FN = 1, TN = 4
  expect_equal(x$Mets$OA, .75)
  expect_equal(x$Mets$Recall, 2 / 3, tolerance = 1e-4)
  expect_equal(x$Mets$Precision, 2 / 3, tolerance = 1e-4)
  expect_equal(x$Mets$Specificity, .8)
  expect_equal(x$Mets$NPV, .8)
  expect_equal(x$Mets$F1Score, 2 / 3, tolerance = 1e-4)
}
bin_ref <- c(1, 1, 1, 0, 0, 0, 0, 0)
bin_prd <- c(1, 1, 0, 1, 0, 0, 0, 0)

test_that("assessPnts() calculates multiclass and binary metrics", {
  check_multiclass(assessPnts(cls[ref], cls[prd], mappings = cls))
  check_multiclass(assessPnts(ref, prd, mappings = c("1", "2", "3"), aliases = cls))
  check_binary(assessPnts(bin_ref, bin_prd, multiclass = FALSE, mappings = c("0", "1"),
                          aliases = c("Neg", "Pos")))
  expect_error(assessPnts(ref, prd, aliases = "a"), "same length")
})

test_that("assessRaster() calculates multiclass and binary metrics", {
  r <- function(v, n) make_rast(length(v) / n, n, v)
  check_multiclass(assessRaster(r(ref, 3), r(prd, 3), mappings = cls))
  check_binary(assessRaster(r(bin_ref, 4), r(bin_prd, 4), multiclass = FALSE,
                            mappings = c("Neg", "Pos")))
})

test_that("assessRaster() supports missing classes, labels, and default names", {
  r <- function(v) make_rast(3, 3, v)
  no3 <- ifelse(prd == 3, 2, prd)
  x <- assessRaster(r(ref), r(no3), mappings = cls)
  expect_equal(dim(x$confusionMatrix), c(3L, 3L))
  expect_equal(x$predictionCounts[["B"]], 0)

  expect_equal(names(assessRaster(r(ref), r(prd))$referenceCounts), c("1", "2", "3"))
  x <- assessRaster(r(ref), r(prd), mappings = c(cls, "X"), cCodes = 1:4)
  expect_equal(x$referenceCounts[["X"]], 0)

  lab <- r(ref)
  levels(lab) <- data.frame(id = 1:3, cls = cls)
  check_multiclass(assessRaster(lab, r(prd)))
  expect_true(terra::is.factor(lab))

  other <- r(prd)
  levels(other) <- data.frame(id = 1:3, cls = rev(cls))
  expect_error(assessRaster(lab, other), "different labels")
  expect_error(assessRaster(r(ref), r(prd), mappings = c("a", "b")), "mapping")
  expect_error(assessRaster(r(ref), r(prd), cCodes = 1:2), "not in cCodes")
  expect_error(assessRaster(r(ref), r(prd), multiclass = FALSE), "two classes")
})

test_that("assessDL() matches a direct comparison of predictions and masks", {
  skip_if_no_torch()
  set.seed(1)
  # The model returns the class stored in the image as logits
  oracle <- torch::nn_module(
    initialize = function(ds = FALSE) self$ds <- ds,
    forward = function(x) {
      y <- torch::nnf_one_hot(x$to(dtype = torch::torch_long())$squeeze(2), 3)
      y <- y$permute(c(1, 4, 2, 3))$to(dtype = torch::torch_float32())
      if (self$ds) list(y, y) else y
    })
  msk <- array(sample(3, 5 * 144, TRUE, prob = c(.6, .3, .1)), c(5, 1, 12, 12))
  img <- msk
  flip <- sample(length(img), 150)
  img[flip] <- sample(3, 150, TRUE)
  run <- function(msk, ds = FALSE, ...) {
    assessDL(array_loader(img, msk), oracle(ds), batchSize = 2, size = 12, nCls = 3,
             cCodes = 1:3, cNames = cls, usedDS = ds, ...)
  }
  tbl <- function(p, r) matrix(table(factor(p, 1:3), factor(r, 1:3)), 3)

  x <- run(msk)
  expect_equal(matrix(x$confusionMatrix, 3), tbl(img, msk))
  expect_equal(x$aggMetrics$OA, mean(img == msk), tolerance = 1e-4)
  expect_equal(matrix(run(msk, ds = TRUE)$confusionMatrix, 3), tbl(img, msk))

  k <- 3:10
  x <- run(msk, cropFactorMsk = 2, cropFactorPred = 2)
  expect_equal(matrix(x$confusionMatrix, 3), tbl(img[, , k, k], msk[, , k, k]))

  msk2 <- msk
  msk2[msk2 == 3] <- 9
  expect_warning(x <- run(msk2), "not in cCodes")
  expect_equal(sum(x$confusionMatrix), sum(msk != 3))
  expect_error(run(msk, cropFactorMsk = 2), "spatial dimensions")
})
