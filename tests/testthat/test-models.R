shape_of <- function(model, inChn = 3, size = 32, batch = 1) {
  model$eval()
  out <- torch::with_no_grad(model(torch::torch_rand(batch, inChn, size, size)))
  if (is.list(out)) lapply(out, function(o) o$shape) else out$shape
}

# Models with a pretrained encoder option, without downloading weights
backbone_models <- list(
  mobile = function(...) quiet(defineMobileUNet(pretrainedEncoder = FALSE, freezeEncoder = FALSE, ...)),
  resnet = function(...) quiet(defineResNetUNet(backbone = "resnet18", pretrainedEncoder = FALSE, ...)),
  efficient = function(...) quiet(defineEfficientUNetB2(pretrainedEncoder = FALSE, ...))
)

test_that("defineUNet() options return the expected output size", {
  skip_if_no_torch()
  expect_equal(shape_of(tiny_unet(inChn = 5, nCls = 4), 5), c(1, 4, 32, 32))
  options <- c(
    lapply(c("relu", "lrelu", "swish", "gelu"), function(a) list(actFunc = a, btnBlock = "aspp")),
    lapply(c("double", "dws", "convnext"), function(b) list(encBlocks = b, decBlocks = b, btnBlock = b)),
    list(list(useRes = TRUE, btnBlock = "dws"), list(useAttn = TRUE, useSE = TRUE), list(useCBAM = TRUE),
         list(encBlocks = c("double", "dws", "convnext", "double")))
  )
  for (o in options) {
    expect_equal(shape_of(do.call(tiny_unet, o)), c(1, 3, 32, 32), info = paste(names(o), o, collapse = " "))
  }
  ds <- shape_of(tiny_unet(useDS = TRUE))
  expect_length(ds, 4)
  expect_equal(ds[[1]], c(1, 3, 32, 32))
})

test_that("defineUNet() checks its settings", {
  skip_if_no_torch()
  expect_error(tiny_unet(encBlocks = c("double", "dws")), "length 1 or 4")
  expect_error(tiny_unet(decBlocks = "bad"), "invalid 'decBlocks'")
  expect_error(tiny_unet(btnBlock = "bad"))
  expect_warning(tiny_unet(useASPP = TRUE), "deprecated")
  expect_warning(tiny_unet(useCBAM = TRUE, useSE = TRUE), "ignoring")
})

test_that("defineUNet3p() and defineDLab() return the expected output size", {
  skip_if_no_torch()
  u3 <- function(...) {
    defineUNet3p(inChn = 4, nCls = 2, enChn = c(8, 8, 8, 8), outChn = 8, btnChn = 8, ...)
  }
  expect_equal(shape_of(u3(), 4), c(1, 2, 32, 32))
  expect_equal(shape_of(u3(encBlocks = "dws", btnBlock = "aspp", skipProj = "conv1x1", useRes = TRUE), 4),
               c(1, 2, 32, 32))
  expect_equal(shape_of(u3(useDS = TRUE), 4)[[1]], c(1, 2, 32, 32))
  expect_error(u3(encBlocks = "bad"), "invalid")

  dl <- function(...) {
    defineDLab(inChn = 4, nCls = 2, enChn = c(8, 8, 8, 8), btnChn = 8, lowLevelChn = 8, dcChn = 8,
               dilChn = c(8, 8, 8, 8), ...)
  }
  expect_equal(shape_of(dl(), 4), c(1, 2, 32, 32))
  expect_equal(shape_of(dl(encBlocks = "convnext", decBlock = "dws", useRes = TRUE), 4), c(1, 2, 32, 32))
  m <- dl()
  m$train()
  expect_true(m$aspp$training)
  m$eval()
  expect_false(m$aspp$training)
})

test_that("models with a backbone support any number of channels and all options", {
  skip_on_cran()
  skip_if_no_torch()
  for (nm in names(backbone_models)) {
    f <- backbone_models[[nm]]
    expect_equal(shape_of(f(inChn = 3, nCls = 2), 3, 64), c(1, 2, 64, 64), info = nm)
    expect_equal(shape_of(f(inChn = 6, nCls = 2, useAttn = TRUE), 6, 64), c(1, 2, 64, 64), info = nm)
    ds <- shape_of(f(inChn = 3, nCls = 2, useDS = TRUE), 3, 64)
    expect_length(ds, 4)
    expect_equal(ds[[1]], c(1, 2, 64, 64), info = nm)
  }
  expect_equal(shape_of(backbone_models$efficient(useASPP = TRUE), 3, 64), c(1, 3, 64, 64))
})

test_that("stage learning rates create one group per stage that covers every trained parameter once", {
  skip_if_no_torch()
  check <- function(model, n, size = 32) {
    # Backbones include layers of the original classifier that are not used
    out <- model(torch::torch_rand(2, 3, size, size))
    if (!is.list(out)) out <- list(out)
    Reduce(`+`, lapply(out, function(o) o$sum()))$backward()
    trained <- Filter(function(p) !torch::is_undefined_tensor(p$grad), model$parameters)
    lrs <- seq_len(n) / 1000
    g <- model$get_param_groups(lrs)
    expect_length(g, n)
    expect_equal(vapply(g, function(x) x$lr, numeric(1)), lrs)
    cnt <- function(ps) sum(vapply(ps, function(p) as.numeric(p$numel()), numeric(1)))
    expect_equal(sum(vapply(g, function(x) cnt(x$params), numeric(1))), cnt(trained))
    expect_error(model$get_param_groups(c(1, 2)), paste("length", n))
    expect_length(model$get_param_groups(NULL), 1)
  }
  check(tiny_unet(), 9)
  check(tiny_unet(useDS = TRUE, useAttn = TRUE, useSE = TRUE), 9)
  check(tiny_unet(useDS = TRUE, useCBAM = TRUE), 9)
  check(defineUNet3p(enChn = c(8, 8, 8, 8), outChn = 8, btnChn = 8, useDS = TRUE), 9)
  skip_on_cran()
  for (f in backbone_models) check(f(useDS = TRUE, useAttn = TRUE), 11, 64)
})

test_that("encoder weights can be loaded and frozen", {
  skip_if_no_torch()
  torch::torch_manual_seed(1)
  models <- list(
    unet = list(f = function(...) tiny_unet(...), enc = "e2.", dec = "d1.", size = 32),
    unet3p = list(f = function(...) defineUNet3p(enChn = c(8, 8, 8, 8), outChn = 8, btnChn = 8, ...),
                  enc = "encoder2.", dec = "d1Blk.", size = 32))
  if (identical(Sys.getenv("NOT_CRAN"), "true")) {
    for (nm in names(backbone_models)) {
      models[[nm]] <- list(f = backbone_models[[nm]], enc = "e2.", dec = "d1.", size = 64)
    }
  }
  for (nm in names(models)) {
    m <- models[[nm]]
    x <- torch::torch_rand(2, 3, m$size, m$size)
    a <- m$f(nCls = 3)
    a$train()
    a(x)
    f <- tempfile(fileext = ".pt")
    torch::torch_save(a$state_dict(), f)

    # A different number of classes means that only the encoder can be loaded
    b <- m$f(nCls = 5)
    copy <- function(model) lapply(model$state_dict(), function(t) t$clone())
    before <- copy(b)
    b$load_weights(f, encoderOnly = TRUE, freezeEncoder = TRUE)
    after <- copy(b)
    src <- a$state_dict()
    enc <- names(after)[startsWith(names(after), m$enc)]
    dec <- names(after)[startsWith(names(after), m$dec)]
    expect_gt(length(enc), 0)
    expect_gt(length(dec), 0)
    for (k in enc) expect_true(torch::torch_equal(after[[k]], src[[k]]), info = paste(nm, k))
    for (k in dec) expect_true(torch::torch_equal(after[[k]], before[[k]]), info = paste(nm, k))

    # Frozen batch normalization statistics do not change during training
    b$train()
    b(x)
    trained <- b$state_dict()
    for (k in enc) expect_true(torch::torch_equal(trained[[k]], after[[k]]), info = paste(nm, k))
    grads <- vapply(b$named_parameters(), function(p) p$requires_grad, logical(1))
    expect_false(any(grads[startsWith(names(grads), m$enc)]))
    expect_true(all(grads[startsWith(names(grads), m$dec)]))

    b$freeze_encoder(FALSE)
    expect_true(all(vapply(b$parameters, function(p) p$requires_grad, logical(1))))
  }
  expect_error(tiny_unet(encBlocks = "dws")$load_weights(f, encoderOnly = TRUE))
})

test_that("full weights can be saved and loaded", {
  skip_if_no_torch()
  a <- tiny_unet()
  f <- tempfile(fileext = ".pt")
  torch::torch_save(a$state_dict(), f)
  b <- tiny_unet()
  b$load_weights(f)
  a$eval()
  b$eval()
  x <- torch::torch_rand(1, 3, 32, 32)
  torch::with_no_grad(expect_lt(max_diff(a(x), b(x)), 1e-6))
  expect_error(tiny_unet(encBlocks = "convnext")$load_weights(f, encoderOnly = TRUE), "encoder")
})

test_that("defineTerrainSeg() crops the output and works on the CPU", {
  skip_if_no_torch()
  for (gp in c(FALSE, TRUE)) {
    m <- defineTerrainSeg(tiny_unet(inChn = if (gp) 31 else 6), spatDim = 48, tCrop = 8,
                          hsRadius = 5, outerRadius = 5, smoothRadius = 3, doGP = gp)
    expect_equal(shape_of(m, 1, 48), c(1, 3, 32, 32))
  }
})

test_that("countParams() counts trainable and frozen parameters", {
  skip_if_no_torch()
  m <- tiny_unet()
  x <- torch::torch_rand(2, 3, 32, 32)
  total <- sum(vapply(m$parameters, function(p) as.numeric(p$numel()), numeric(1)))
  out <- countParams(m, x)
  expect_equal(out$total_trainable, total)
  expect_equal(out$total_non_trainable, 0)
  expect_equal(out$output_size, c(2, 3, 32, 32))
  m$freeze_encoder(TRUE)
  out <- countParams(m, x)
  expect_equal(out$total_trainable + out$total_non_trainable, total)
  expect_gt(out$total_non_trainable, 0)
  expect_equal(sum(out$layer_params$non_trainable), out$total_non_trainable)
})
