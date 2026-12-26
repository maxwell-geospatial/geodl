# End-to-end check: raster -> chips -> training -> prediction -> assessment.
# The class depends on whether a cell is higher than the cell to the north. A model
# can only learn and map this if chips have the same orientation in every step.
test_that("a model trained on chips maps the correct classes back to the raster", {
  skip_on_cran()
  skip_if_no_torch()
  set.seed(1)
  setSeed(1)
  n <- 96
  z <- matrix(runif(n * n), n)
  above <- z[c(1, 1:(n - 1)), ]
  img <- make_rast(n, n, as.vector(t(z)))
  msk <- make_rast(n, n, as.vector(t((z > above) * 1)))
  d <- new_dir()
  makeChips(img, msk, n_channels = 1, size = 32, stride_x = 32, stride_y = 32, outDir = d)
  df <- makeChipsDF(d)
  ds <- defineSegDataSet(df, d, bands = 1, mskAdd = 1)
  dl <- torch::dataloader(ds, batch_size = 3, shuffle = TRUE)

  fitted <- suppressWarnings(
    defineUNet |>
      luz::setup(loss = defineUnifiedFocalLoss(nCls = 2, zeroStart = FALSE, device = "cpu"),
                 optimizer = torch::optim_adamw,
                 metrics = list(luz_metric_overall_accuracy(nCls = 2, zeroStart = FALSE),
                                luz_metric_f1score(nCls = 2, zeroStart = FALSE))) |>
      luz::set_hparams(inChn = 1, nCls = 2, enChn = c(8, 8, 8, 8), dcChn = c(8, 8, 8, 8), btnChn = 8) |>
      luz::set_opt_hparams(lr = 1e-2) |>
      luz::fit(dl, epochs = 25, accelerator = luz::accelerator(cpu = TRUE), verbose = FALSE)
  )
  model <- fitted$model
  f <- tempfile(fileext = ".tif")
  pred <- quiet(predictSpatial(img, model, f, nCls = 2, chpSize = 32, stride_x = 16, stride_y = 16,
                               crop = 4, nChn = 1))
  # The same codes as in the training masks
  acc <- assessRaster(msk + 1, pred, mappings = c("lower", "higher"))
  expect_gt(acc$aggMetrics$OA, .85)

  # Assessment using the data loader is consistent with the training chips
  acc <- suppressWarnings(assessDL(torch::dataloader(ds, batch_size = 3), model, batchSize = 3, size = 32,
                                   nCls = 2, cCodes = 1:2, cNames = c("lower", "higher")))
  expect_equal(sum(acc$confusionMatrix), 9 * 32 * 32)
  expect_gt(acc$aggMetrics$OA, .85)
})
