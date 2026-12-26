# Logits hold the image and a constant, so predictions can be compared to the input
echo <- function(ds = FALSE) {
  torch::nn_module(initialize = function() {}, forward = function(x) {
    y <- torch::torch_cat(list(x[, 1, , , drop = FALSE], torch::torch_zeros_like(x[, 1, , , drop = FALSE]) + 280.5), 2)
    if (ds) list(y, y) else y
  })()
}
run_predict <- function(r, net, ..., nChn = 1, nCls = 2, chpSize = 8, crop = 2,
                        stride_x = 4, stride_y = 4, predOut = tempfile(fileext = ".tif")) {
  quiet(predictSpatial(r, net, predOut, nCls = nCls, chpSize = chpSize, nChn = nChn, crop = crop,
                       stride_x = stride_x, stride_y = stride_y, ...))
}

test_that("predictSpatial() returns every cell at its original location", {
  skip_if_no_torch()
  r <- make_rast(20, 28, 1:560)
  for (s in list(c(4, 4), c(4, 3), c(1, 4))) {
    f <- tempfile(fileext = ".tif")
    p <- run_predict(r, echo(), predType = "logit", stride_x = s[1], stride_y = s[2], predOut = f)
    expect_equal(names(p), c("Class_1", "Class_2"))
    expect_equal(vals(p[[1]]), 1:560)
    expect_equal(vals(terra::rast(f)[[1]]), 1:560)
    expect_true(terra::compareGeom(p, r, lyrs = FALSE))
  }
  expect_equal(vals(run_predict(r, echo(), predType = "logit", crop = 0, stride_x = 8, stride_y = 8)[[1]]), 1:560)
  # Images that are only one chip wide or tall
  expect_equal(vals(run_predict(make_rast(20, 8, 1:160), echo(), predType = "logit")[[1]]), 1:160)
  expect_equal(vals(run_predict(make_rast(8, 20, 1:160), echo(), predType = "logit")[[1]]), 1:160)
})

test_that("predictSpatial() passes north-up chips to the model", {
  skip_if_no_torch()
  # Difference between each row and the row above
  m <- torch::nn_module(initialize = function() {}, forward = function(x) {
    d <- torch::torch_zeros_like(x)
    d[, , 2:8, ] <- x[, , 2:8, ] - x[, , 1:7, ]
    torch::torch_cat(list(d, x), 2)
  })()
  p <- as.matrix(run_predict(make_rast(20, 28, 1:560), m, predType = "logit")[[1]], wide = TRUE)
  expect_true(all(p[2:20, ] == 28))
})

test_that("predictSpatial() supports each mode and prediction type", {
  skip_if_no_torch()
  r <- make_rast(20, 28, 1:560)
  truth <- ifelse(1:560 > 280.5, 1, 2)
  expect_equal(vals(run_predict(r, echo())), truth)
  expect_equal(vals(run_predict(r, echo(ds = TRUE), usedDS = TRUE)), truth)
  prob <- run_predict(r, echo(), predType = "prob")
  expect_equal(vals(prob[[1]]), stats::plogis(1:560 - 280.5), tolerance = 1e-5)
  expect_equal(vals(sum(prob)), rep(1, 560), tolerance = 1e-5)

  bin <- torch::nn_module(initialize = function() {}, forward = function(x) x - 280.5)()
  b <- function(...) run_predict(r, bin, mode = "binary", nCls = 1, ...)
  expect_equal(vals(b()), as.numeric(1:560 > 280.5))
  expect_equal(vals(b(biThresh = .9)), as.numeric(stats::plogis(1:560 - 280.5) >= .9))
  expect_equal(vals(b(predType = "logit")), 1:560 - 280.5)
  expect_equal(vals(b(predType = "prob")), stats::plogis(1:560 - 280.5), tolerance = 1e-5)
})

test_that("predictSpatial() scales the image and only uses the requested bands", {
  skip_if_no_torch()
  r <- make_rast(20, 28, cbind(1:560, 560:1, 5))
  int <- terra::rast(to_file(r, datatype = "INT2S"))
  for (x in list(r, int, terra::sources(int))) {
    p <- run_predict(x, echo(), predType = "logit", nChn = 2, normalize = TRUE,
                     bMns = c(100, 0, 0), bSDs = c(50, 1, 1), rescaleFactor = 2)
    expect_equal(vals(p[[1]]), (1:560 - 100) / 50 / 2, tolerance = 1e-5)
  }
  int[5, 5] <- NA
  p <- run_predict(int, echo(), predType = "logit")
  expect_equal(which(is.na(vals(p[[1]]))), 4 * 28 + 5)
})

test_that("predictSpatial() pads models that crop their output", {
  skip_if_no_torch()
  m <- torch::nn_module(initialize = function() {}, forward = function(x) {
    torch::torch_cat(list(x, x), 2)[, , 3:6, 3:6]
  })()
  p <- as.matrix(run_predict(make_rast(20, 28, 1:560), m, predType = "logit",
                             doPad = TRUE, predPad = 2)[[1]], wide = TRUE)
  S <- matrix(1:560, 20, byrow = TRUE)
  expect_equal(p[3:18, 3:26], S[3:18, 3:26], ignore_attr = TRUE)
  expect_true(all(p[c(1:2, 19:20), ] == 0))
})

test_that("predictSpatial() checks sizes and protects existing files", {
  skip_if_no_torch()
  r <- make_rast(20, 28, 1:560)
  expect_warning(p <- run_predict(r, echo(), predType = "logit", stride_x = 8, stride_y = 8), "gaps")
  expect_equal(vals(p[[1]]), 1:560)
  expect_error(run_predict(r, echo(), chpSize = 24), "larger than")
  expect_error(run_predict(r, echo(), crop = 4), "less than half")
  expect_error(run_predict(r, echo(), nChn = 2), "number of bands")

  f <- tempfile(fileext = ".tif")
  run_predict(r, echo(), predOut = f)
  sum1 <- tools::md5sum(f)
  fail_after <- function(n) {
    k <- 0
    torch::nn_module(initialize = function() {}, forward = function(x) {
      k <<- k + 1
      if (k > n) stop("failed")
      torch::torch_cat(list(x, x), 2)
    })()
  }
  # An error on the first row of chips does not remove an existing file
  expect_error(run_predict(r, fail_after(0), predOut = f), "failed")
  expect_equal(tools::md5sum(f), sum1)
  # A later error does not leave a partial prediction behind
  f <- tempfile(fileext = ".tif")
  expect_error(run_predict(r, fail_after(10), predOut = f), "failed")
  expect_false(file.exists(f))
})
