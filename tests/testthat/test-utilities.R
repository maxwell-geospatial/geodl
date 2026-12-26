test_that("addCoordNoise() moves points within the requested distance", {
  set.seed(1)
  p <- sf::st_as_sf(data.frame(id = 1:300, x = 0, y = 0), coords = c("x", "y"), crs = 32617)
  xy <- function(...) sf::st_coordinates(addCoordNoise(p, 10, ...))
  d <- sqrt(rowSums(xy(method = "disc")^2))
  expect_lte(max(d), 10)
  # Uniform over the area of the circle: half of the points are within r / sqrt(2)
  expect_equal(mean(d < 10 / sqrt(2)), .5, tolerance = .2)
  u <- xy(method = "uniform")
  expect_lte(max(abs(u)), 10)
  expect_gt(max(sqrt(rowSums(u^2))), 10)
  expect_equal(stats::sd(xy(method = "gaussian")), 10, tolerance = .15)

  out <- addCoordNoise(p, 10, seed = 1)
  expect_equal(out, addCoordNoise(p, 10, seed = 1))
  expect_equal(out$id, p$id)
  expect_equal(sf::st_crs(out), sf::st_crs(p))
  expect_error(addCoordNoise(data.frame(), 1), "sf object")
  expect_error(addCoordNoise(sf::st_buffer(p, 1), 1), "POINT")
  expect_warning(addCoordNoise(sf::st_transform(p[1, ], 4326), .1), "degrees")
})

test_that("make_ds_weights() creates an updatable set of weights", {
  w <- make_ds_weights(c(.6, .4))
  expect_true(is.environment(w))
  expect_equal(w$values, c(.6, .4))
  expect_error(make_ds_weights(c(1, -1)), "non-negative")
})

test_that("setSeed() makes R and torch reproducible", {
  skip_if_no_torch()
  draw <- function() {
    setSeed(42)
    c(runif(2), as.numeric(torch::torch_rand(2)))
  }
  expect_equal(draw(), draw())
})

test_that("plotTrainingSchedule() returns the plotted schedules", {
  plot_it <- function(...) with_null_device(plotTrainingSchedule(...))
  lrs <- c(1e-5, 1e-4, 1e-3)
  out <- plot_it(lrs, 10, initialWeights = c(.6, .2, .1, .1), primary_only_frac = .2,
                 scheduler = list(type = "cosine_annealing", eta_min = 1e-6))
  expect_equal(out$lr$lr, lrs)
  expect_equal(out$lr_trace$lr[10], 1e-6)
  expect_equal(out$weights$Primary, rep(.6, 10))
  expect_equal(out$weights$`Aux 1`, .2 * pmax(0, 1 - 1:10 / 8))

  one <- plot_it(lrs, 10, scheduler = list(type = "one_cycle", max_lr = .01, div_factor = 10))$lr_trace$lr
  expect_equal(one[1], .001)
  expect_equal(max(one), .01)
  expect_equal(which.max(one), 4)
  step <- plot_it(lrs, 10, scheduler = list(type = "step", base_lr = 1, step_size = 5, gamma = .1))$lr_trace$lr
  expect_equal(step, c(rep(1, 4), rep(.1, 5), .01))
  expect_named(plot_it(lrs, 10), "lr")

  expect_error(plot_it(c(0, 1), 10), "positive")
  expect_error(plot_it(lrs, 0), "epochs")
  expect_error(plot_it(lrs, 10, scheduler = list(type = "bad")), "type")
  expect_error(plot_it(lrs, 10, stageNames = "a"), "stageNames")
})
