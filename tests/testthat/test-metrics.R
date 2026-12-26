metric_value <- function(metric, batches) {
  m <- metric$new()
  for (b in batches) m$update(b$pred, b$target)
  as.numeric(m$compute())
}

test_that("multiclass metrics match hand calculations over several batches", {
  skip_if_no_torch()
  set.seed(1)
  pred <- array(sample(3, 288, TRUE), c(2, 4, 6, 6))
  tgt <- array(sample(3, 288, TRUE), c(2, 4, 6, 6))
  hot <- function(a) {
    t <- torch::torch_tensor(a, dtype = torch::torch_long())
    torch::nnf_one_hot(t, 3)$permute(c(1, 4, 2, 3))$to(dtype = torch::torch_float32())
  }
  batch <- function(i, zero = FALSE, ds = FALSE) {
    p <- hot(pred[i, , , ])
    t <- torch::torch_tensor(tgt[i, , , ], dtype = torch::torch_long())$unsqueeze(2)
    list(pred = if (ds) list(p, p) else p, target = if (zero) t - 1L else t)
  }
  stats <- function(p, t) {
    cm <- table(factor(p, 1:3), factor(t, 1:3))
    list(tp = diag(cm), p = rowSums(cm), t = colSums(cm))
  }
  s <- stats(pred, tgt)
  recall <- (s$tp + 1) / (s$t + 1)
  precision <- (s$tp + 1) / (s$p + 1)
  b <- lapply(1:2, batch)
  mv <- function(gen, batches = b, ...) metric_value(gen(nCls = 3, zeroStart = FALSE, ...), batches)

  expect_equal(mv(luz_metric_recall), mean(recall), tolerance = 1e-6)
  expect_equal(mv(luz_metric_precision), mean(precision), tolerance = 1e-6)
  expect_equal(mv(luz_metric_overall_accuracy), mean(pred == tgt), tolerance = 1e-2)
  w <- c(3, 1, 1)
  expect_equal(mv(luz_metric_recall, clsWghts = w), weighted.mean(recall, w), tolerance = 1e-6)

  f1 <- mv(luz_metric_f1score, smooth = 1e-8)
  expect_gt(f1, 0)
  expect_equal(f1, mean(2 * s$tp / (s$p + s$t)), tolerance = 1e-2)

  zero <- lapply(1:2, batch, zero = TRUE)
  ds <- lapply(1:2, batch, ds = TRUE)
  for (gen in list(luz_metric_recall, luz_metric_precision, luz_metric_f1score,
                   luz_metric_overall_accuracy)) {
    expect_equal(metric_value(gen(nCls = 3, zeroStart = TRUE), zero), mv(gen))
    expect_equal(mv(gen, ds, usedDS = TRUE), mv(gen))
  }

  k <- 2:5
  s <- stats(pred[, , k, k], tgt[, , k, k])
  expect_equal(mv(luz_metric_recall, cropFactorMsk = 1, cropFactorPred = 1),
               mean((s$tp + 1) / (s$t + 1)), tolerance = 1e-6)
})

test_that("binary metrics match hand calculations", {
  skip_if_no_torch()
  # TP = 2, FP = 1, FN = 1, TN = 12
  p <- c(5, 5, -5, 5, rep(-5, 12))
  t <- c(1, 1, 1, 0, rep(0, 12))
  b <- list(list(pred = torch::torch_tensor(p)$view(c(1, 1, 4, 4)),
                 target = torch::torch_tensor(t)$view(c(1, 1, 4, 4))))
  mv <- function(gen) metric_value(gen(nCls = 1, mode = "binary", smooth = 1e-8), b)
  expect_equal(mv(luz_metric_recall), 2 / 3, tolerance = 1e-5)
  expect_equal(mv(luz_metric_precision), 2 / 3, tolerance = 1e-5)
  expect_equal(mv(luz_metric_f1score), 2 / 3, tolerance = 1e-5)
  expect_equal(mv(luz_metric_overall_accuracy), 14 / 16, tolerance = 1e-5)
})

test_that("a perfect prediction scores one", {
  skip_if_no_torch()
  t <- torch::torch_randint(1, 4, c(2, 6, 6), dtype = torch::torch_long())
  p <- torch::nnf_one_hot(t, 3)$permute(c(1, 4, 2, 3))$to(dtype = torch::torch_float32())
  b <- list(list(pred = p, target = t$unsqueeze(2)))
  for (gen in list(luz_metric_recall, luz_metric_precision, luz_metric_f1score,
                   luz_metric_overall_accuracy)) {
    expect_equal(metric_value(gen(nCls = 3, zeroStart = FALSE), b), 1, tolerance = 1e-6)
  }
})
