key <- "e1.dConv.0.weight"
cpu_loss <- function(gen = defineUnifiedFocalLoss, ...) gen(nCls = 3, zeroStart = FALSE, device = "cpu", ...)

fit_unet <- function(callbacks = list(), loss = cpu_loss(), epochs = 2, dist = FALSE, hparams = list()) {
  set.seed(1)
  torch::torch_manual_seed(1)
  dl <- random_loader(dist = dist)
  m <- luz::setup(defineUNet, loss = loss, optimizer = torch::optim_adamw)
  m <- do.call(luz::set_hparams, c(list(m), small_unet, hparams))
  m <- luz::set_opt_hparams(m, lr = 1e-2)
  luz::fit(m, data = dl, valid_data = dl, epochs = epochs, callbacks = callbacks,
           accelerator = luz::accelerator(cpu = TRUE), verbose = FALSE)
}

# Run a function at the end of each epoch
at_epoch_end <- function(fun) {
  luz::luz_callback("test_probe", on_epoch_end = function() fun(self$ctx))()
}

test_that("callback_ema() validates with and saves the averaged weights", {
  skip_on_cran()
  skip_if_no_torch()
  s <- new.env()
  current <- function(ctx) ctx$model$named_parameters()[[key]]$detach()$clone()
  probe <- luz::luz_callback(
    "ema_probe",
    on_fit_begin = function() s$avg <- current(self$ctx),
    on_train_batch_end = function() {
      s$raw <- current(self$ctx)
      s$avg <- s$avg * .9 + s$raw * .1
    },
    on_valid_batch_begin = function() s$valid <- current(self$ctx),
    on_epoch_end = function() s$end <- current(self$ctx)
  )
  d <- new_dir()
  quiet(fit_unet(list(probe(), callback_ema(decay = .9, save_dir = d, prefix = "e"))))
  saved <- torch::torch_load(paste0(d, "e_002.pt"))
  expect_lt(max_diff(saved[[key]], s$avg), 1e-6)
  expect_lt(max_diff(s$valid, s$avg), 1e-6)
  expect_equal(max_diff(s$end, s$raw), 0)
  expect_gt(max_diff(s$avg, s$raw), 1e-4)
  expect_error(callback_ema(decay = 1), "decay")
  expect_error(callback_ema(warmup_steps = -1), "warmup_steps")
})

test_that("frozen stages stop changing until they are unfrozen", {
  skip_on_cran()
  skip_if_no_torch()
  enc <- dec <- bn <- list()
  probe <- at_epoch_end(function(ctx) {
    e <- ctx$epoch
    p <- ctx$model$state_dict()
    grab <- function(pattern) as.array(p[[grep(pattern, names(p))[1]]]$detach()$clone())
    enc[[e]] <<- grab("^e1\\..*weight")
    bn[[e]] <<- grab("^e1\\..*running_mean")
    dec[[e]] <<- grab("^d1\\..*weight")
  })
  quiet(fit_unet(list(callback_freeze_stages(list(list(epoch = 1, components = "e1"))),
                      callback_unfreeze_stages(list(list(epoch = 3, components = "e1"))),
                      probe), epochs = 4))
  expect_equal(enc[[2]], enc[[1]])
  expect_equal(enc[[3]], enc[[1]])
  expect_equal(bn[[3]], bn[[1]])
  expect_gt(max(abs(enc[[4]] - enc[[3]])), 0)
  expect_gt(max(abs(dec[[2]] - dec[[1]])), 0)
})

test_that("freeze and unfreeze schedules are checked", {
  skip_if_no_torch()
  for (cb in list(callback_freeze_stages, callback_unfreeze_stages)) {
    expect_error(cb("e1"), "must be a list")
    expect_error(cb(list(list(epoch = 1))), "components")
    expect_error(cb(list(list(epoch = 1:2, components = "e1"))), "single integer")
    expect_error(cb(list(list(epoch = 1, components = 1))), "character")
  }
})

test_that("callback_edge_dist() passes distances to the loss", {
  skip_on_cran()
  skip_if_no_torch()
  edge <- cpu_loss(useEdgeDist = TRUE)
  expect_error(fit_unet(loss = edge, dist = TRUE, epochs = 1), "callback_edge_dist")

  same <- 0
  probe <- luz::luz_callback("dist_probe", on_train_batch_after_pred = function() {
    same <<- same + identical(as.array(edge$distEnv$dist), as.array(self$ctx$batch$dist))
  })
  fit_unet(list(callback_edge_dist(edge), probe()), loss = edge, dist = TRUE, epochs = 1)
  expect_equal(same, 2)
  expect_null(edge$distEnv$dist)

  ds <- cpu_loss(defineUnifiedFocalLossDS, useEdgeDist = TRUE)
  expect_no_error(fit_unet(list(callback_edge_dist(ds)), loss = ds, dist = TRUE, epochs = 1,
                           hparams = list(useDS = TRUE)))
  expect_error(fit_unet(list(callback_edge_dist(edge)), loss = edge, epochs = 1), "dist")
  expect_error(callback_edge_dist(torch::nn_mse_loss()), "defineUnifiedFocalLoss")
})

test_that("per-stage learning rates, weight decay, and logging work together", {
  skip_on_cran()
  skip_if_no_torch()
  w <- make_ds_weights(c(.6, .2, .1, .1))
  log <- file.path(new_dir(), "sub", "log.csv")
  lrs <- (1:9) / 10000
  loss <- cpu_loss(defineUnifiedFocalLossDS, weight_env = w)
  fit_unet(list(callback_per_stage_optimizer(), callback_ds_weight_decay(w, primary_only_frac = .5),
                callback_training_log(log, weight_env = w)),
           loss = loss, epochs = 4, hparams = list(useDS = TRUE, stageLRs = lrs))
  # Auxiliary weights decrease linearly and reach zero after epoch 2 of 4
  expect_equal(w$values, c(.6, 0, 0, 0))
  out <- utils::read.csv(log)
  expect_equal(out$epoch, 1:4)
  expect_equal(unlist(out[1, paste0("lr_", 1:9)]), lrs, ignore_attr = TRUE)
  expect_equal(out$ds_primary, rep(.6, 4))
  expect_equal(out$ds_aux1, c(.1, 0, 0, 0))
  expect_error(callback_ds_weight_decay(w, decay = "bad"), "linear")
  expect_error(callback_ds_weight_decay(w, primary_only_frac = 1), "primary_only_frac")
})

test_that("callback_reconfigure_loss() changes the loss after the given epoch", {
  skip_on_cran()
  skip_if_no_torch()
  loss <- cpu_loss()
  seen <- numeric()
  probe <- at_epoch_end(function(ctx) seen <<- c(seen, loss$lambda))
  cb <- callback_reconfigure_loss(loss, list(list(epoch = 2, params = list(
    lambda = .2, gamma = .8, delta = .7, clsWghtsDist = c(1, 2, 3), clsWghtsReg = c(3, 2, 1)))))
  quiet(fit_unet(list(cb, probe), loss = loss, epochs = 2))
  expect_equal(seen, c(.5, .2))

  # Same result as a loss that was defined with these settings
  p <- torch::torch_rand(2, 3, 8, 8)
  t <- torch::torch_randint(1, 4, c(2, 1, 8, 8), dtype = torch::torch_long())
  new <- cpu_loss(lambda = .2, gamma = .8, delta = .7, clsWghtsDist = c(1, 2, 3), clsWghtsReg = c(3, 2, 1))
  expect_equal(num(loss(p, t)), num(new(p, t)))
  expect_warning(geodl:::.apply_loss_param(loss, "bad", 1, "cpu"), "unknown parameter")
  expect_error(callback_reconfigure_loss(loss, list(list(epoch = 1))), "params")
})

test_that("callback_save_model_state_dict() saves weights that can be loaded", {
  skip_on_cran()
  skip_if_no_torch()
  d <- new_dir()
  fitted <- quiet(fit_unet(list(callback_save_model_state_dict(d, prefix = "m"))))
  expect_setequal(list.files(d), c("m_001.pt", "m_002.pt"))
  m <- tiny_unet()
  m$load_weights(paste0(d, "m_002.pt"))
  expect_equal(max_diff(m$named_parameters()[[key]], fitted$model$named_parameters()[[key]]$cpu()), 0)
})
