# Independent implementation of the unified focal loss using base R.
# pred: (N, C, H, W) logits; target: (N, H, W) codes from 1; e: (N, H, W) edge weights
ref_loss <- function(pred, target, lambda = .5, gamma = .5, delta = .6, wd = rep(1, 3),
                     wr = rep(1, 3), e = array(1, dim(target)), e_dist = e, e_reg = e) {
  n <- dim(pred)[2]
  p <- exp(pred)
  tot <- apply(p, c(1, 3, 4), sum)
  p <- lapply(1:n, function(k) p[, k, , ] / tot)
  pt <- Reduce(`+`, lapply(1:n, function(k) p[[k]] * (target == k)))
  w <- array(wd[target], dim(target)) * e_dist
  dist <- sum((1 - pt)^(1 - gamma) * -log(pt) * w) / sum(w)
  tversky <- sapply(1:n, function(k) {
    y <- target == k
    tp <- sum(p[[k]] * y * e_reg)
    fp <- sum(p[[k]] * (1 - y) * e_reg)
    fn <- sum((1 - p[[k]]) * y * e_reg)
    tp / (tp + (1 - delta) * fp + delta * fn)
  })
  lambda * dist + (1 - lambda) * sum(wr * (1 - tversky)^gamma) / sum(wr)
}

loss_data <- function() {
  set.seed(1)
  list(pred = array(rnorm(2 * 3 * 36), c(2, 3, 6, 6)),
       target = array(sample(3, 72, TRUE), c(2, 6, 6)),
       dist = array(runif(72, 0, 20), c(2, 6, 6)))
}
as_pred <- function(a) torch::torch_tensor(a, dtype = torch::torch_float32())
as_mask <- function(a) torch::torch_tensor(a, dtype = torch::torch_long())$unsqueeze(2)
ufl <- function(...) defineUnifiedFocalLoss(nCls = 3, zeroStart = FALSE, device = "cpu", ...)

test_that("defineUnifiedFocalLoss() matches an independent calculation", {
  skip_if_no_torch()
  x <- loss_data()
  run <- function(...) num(ufl(...)(as_pred(x$pred), as_mask(x$target)))
  expect_equal(run(), ref_loss(x$pred, x$target), tolerance = 1e-5)
  for (lambda in c(0, .3, 1)) {
    for (gamma in c(.2, 1)) {
      expect_equal(run(lambda = lambda, gamma = gamma, delta = .7),
                   ref_loss(x$pred, x$target, lambda, gamma, .7), tolerance = 1e-5)
    }
  }
  expect_equal(run(clsWghtsDist = c(1, 2, 3), clsWghtsReg = c(3, 1, 1)),
               ref_loss(x$pred, x$target, wd = c(1, 2, 3), wr = c(3, 1, 1)), tolerance = 1e-5)
})

test_that("special cases reduce to cross entropy and Dice", {
  skip_if_no_torch()
  x <- loss_data()
  p <- as_pred(x$pred)
  t <- as_mask(x$target)
  expect_equal(num(ufl(lambda = 1, gamma = 1)(p, t)),
               num(torch::nnf_cross_entropy(p, t$squeeze(2))), tolerance = 1e-5)
  expect_equal(num(ufl(lambda = 1, gamma = 1, labelSmoothing = .1)(p, t)),
               num(.9 * torch::nnf_cross_entropy(p, t$squeeze(2)) -
                     .1 * torch::nnf_log_softmax(p, 2)$mean()), tolerance = 1e-5)
  region <- num(ufl(lambda = 0)(p, t))
  expect_equal(num(ufl(lambda = 0, useLogCosH = TRUE)(p, t)), log(cosh(region)), tolerance = 1e-5)

  # A confident, correct prediction has a loss near zero
  good <- 30 * torch::nnf_one_hot(t$squeeze(2), 3)$permute(c(1, 4, 2, 3))$to(dtype = torch::torch_float32())
  expect_lt(num(ufl()(good, t)), 1e-2)
})

test_that("class averaging, zero-based codes, and cropping work", {
  skip_if_no_torch()
  x <- loss_data()
  p <- as_pred(x$pred)
  t <- as_mask(x$target)
  ce <- torch::nnf_cross_entropy(p, t$squeeze(2), reduction = "none") |> as.array()
  expect_equal(num(ufl(lambda = 1, gamma = 1, classAvgDist = TRUE)(p, t)),
               mean(tapply(c(ce), c(x$target), mean)), tolerance = 1e-5)
  zero <- defineUnifiedFocalLoss(nCls = 3, zeroStart = TRUE, device = "cpu")
  expect_equal(num(zero(p, t - 1L)), num(ufl()(p, t)))
  expect_equal(num(ufl(cropFactorMsk = 1, cropFactorPred = 1)(p, t)),
               ref_loss(x$pred[, , 2:5, 2:5], x$target[, 2:5, 2:5]), tolerance = 1e-5)
})

test_that("edge weighting matches the definition of each mode", {
  skip_if_no_torch()
  x <- loss_data()
  p <- as_pred(x$pred)
  t <- as_mask(x$target)
  d <- as_pred(x$dist)$unsqueeze(2)
  gauss <- ifelse(x$dist <= 9, exp(-x$dist^2 / (2 * 3^2)), 0)
  near <- list(threshold = (x$dist <= 9) * 1, linear = 1 - pmin(x$dist / 9, 1), gaussian = gauss)
  one <- array(1, dim(x$target))
  for (m in names(near)) {
    nr <- array(near[[m]], dim(x$target))
    run <- function(...) {
      num(ufl(useEdgeDist = TRUE, edgeMode = m, distThreshold = 9, minWght = .2, maxWght = 1.5,
              ...)(p, t, d))
    }
    e <- .2 + 1.3 * nr
    expect_equal(run(), ref_loss(x$pred, x$target, e = e), tolerance = 1e-5)
    expect_equal(run(prioritizeEdge = FALSE), ref_loss(x$pred, x$target, e = 1.7 - e), tolerance = 1e-5)
    expect_equal(run(applyDistWght = "region"),
                 ref_loss(x$pred, x$target, e_dist = one, e_reg = e), tolerance = 1e-5)
    expect_equal(run(applyDistWght = "distribution"),
                 ref_loss(x$pred, x$target, e_dist = e, e_reg = one), tolerance = 1e-5)
  }
  expect_error(ufl(useEdgeDist = TRUE)(p, t), "callback_edge_dist")
})

test_that("invalid loss settings are rejected", {
  skip_if_no_torch()
  expect_error(ufl(labelSmoothing = 1), "labelSmoothing")
  expect_error(ufl(useEdgeDist = TRUE, edgeMode = "a"), "edgeMode")
  expect_error(ufl(useEdgeDist = TRUE, applyDistWght = "a"), "applyDistWght")
  expect_error(ufl(useEdgeDist = TRUE, minWght = 2), "minWght")
  expect_error(ufl(useEdgeDist = TRUE, distThreshold = 0), "distThreshold")
})

test_that("gradients are finite for very confident predictions", {
  skip_if_no_torch()
  for (gap in c(12, 17, 30, 40)) {
    p <- torch::torch_zeros(1, 3, 4, 4)
    p[1, 1, , ] <- gap
    p$requires_grad_(TRUE)
    t <- torch::torch_ones(1, 1, 4, 4, dtype = torch::torch_long())
    if (gap < 40) t[1, 1, 1, 1] <- 2L
    ufl()(p, t)$backward()
    expect_true(as.logical(torch::torch_isfinite(p$grad)$all()))
  }
})

test_that("defineUnifiedFocalLossDS() is a weighted average over the outputs", {
  skip_if_no_torch()
  x <- loss_data()
  t <- as_mask(x$target)
  preds <- lapply(1:4, function(i) as_pred(x$pred) * i)
  w <- c(.5, .3, .15, .15)
  each <- vapply(preds, function(p) num(ufl()(p, t)), numeric(1))
  ds <- function(...) {
    defineUnifiedFocalLossDS(nCls = 3, zeroStart = FALSE, device = "cpu", ...)(preds, t)
  }
  expect_equal(num(ds(dsWghts = w)), sum(w * each) / sum(w), tolerance = 1e-5)
  expect_equal(num(ds(weight_env = make_ds_weights(w))), sum(w * each) / sum(w), tolerance = 1e-5)
  expect_equal(num(ds(weight_env = make_ds_weights(c(1, 0, 0, 0)))), each[1], tolerance = 1e-5)
})

test_that("defineRegressionLoss() matches the definitions", {
  skip_if_no_torch()
  set.seed(1)
  a <- rnorm(50, sd = 2)
  b <- rnorm(50, sd = 2)
  r <- a - b
  expected <- list(mse = r^2, mae = abs(r), log_cosh = log(cosh(r)),
                   huber = ifelse(abs(r) <= 1.5, r^2 / 2, 1.5 * (abs(r) - .75)))
  for (type in names(expected)) {
    run <- function(red) {
      defineRegressionLoss(type, delta = 1.5, reduction = red)(torch::torch_tensor(a), torch::torch_tensor(b))
    }
    expect_equal(num(run("mean")), mean(expected[[type]]), tolerance = 1e-5)
    expect_equal(num(run("sum")), sum(expected[[type]]), tolerance = 1e-5)
    expect_equal(num(run("none")), expected[[type]], tolerance = 1e-4)
  }
  big <- defineRegressionLoss("log_cosh")(torch::torch_tensor(1000), torch::torch_tensor(0))
  expect_equal(num(big), 1000 - log(2), tolerance = 1e-5)
  expect_error(defineRegressionLoss("huber", delta = 0), "positive")
  expect_error(defineRegressionLoss("bad"))
})
