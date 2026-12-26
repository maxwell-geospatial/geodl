# Tests that create tensors need the libtorch/Lantern runtime, which torch
# downloads separately. It is not available on CRAN or when torch is newly installed.
skip_if_no_torch <- function() {
  skip_if_not(torch::torch_is_installed(), "torch runtime is not installed")
  # CRAN allows at most two threads
  torch::torch_set_num_threads(2L)
}

# New, empty directory with a trailing slash, as expected by the chip functions
new_dir <- function() {
  d <- gsub("\\\\", "/", tempfile("geodl_"))
  dir.create(d)
  paste0(d, "/")
}

quiet <- function(expr) suppressMessages(expr)

vals <- function(x) as.vector(terra::values(x))

num <- function(x) as.numeric(x$detach()$cpu())

max_diff <- function(a, b) as.numeric((a - b)$abs()$max())

# Raster in projected coordinates. v is in row-major order, one column per band.
make_rast <- function(nrow, ncol, v, res = 1) {
  v <- as.matrix(v)
  r <- terra::rast(nrows = nrow, ncols = ncol, nlyrs = ncol(v),
                   xmin = 0, xmax = ncol * res, ymin = 0, ymax = nrow * res,
                   crs = "EPSG:32617")
  terra::values(r) <- v
  r
}

to_file <- function(r, ...) {
  f <- gsub("\\\\", "/", tempfile(fileext = ".tif"))
  terra::writeRaster(r, f, ...)
  f
}

# Draw to a null device so that no Rplots.pdf file is created
with_null_device <- function(expr) {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  force(expr)
}

# Non-square image where each cell has a unique value. The right half is positive.
chip_inputs <- function() {
  set.seed(1)
  img <- make_rast(20, 28, cbind(1:560, runif(560), runif(560)))
  msk <- make_rast(20, 28, rep(rep(0:1, each = 14), 20))
  list(img = img, msk = msk)
}

make_test_chips <- function(...) {
  d <- new_dir()
  x <- chip_inputs()
  makeChips(x$img, x$msk, n_channels = 3, size = 8, stride_x = 8, stride_y = 8,
            outDir = d, ...)
  d
}

# Dataset that returns pre-defined arrays: images (N, C, H, W), masks (N, 1, H, W)
array_loader <- function(images, masks, dist = NULL, batch_size = 2) {
  ds <- torch::dataset(
    initialize = function() {},
    .getitem = function(i) {
      get <- function(a, type) {
        torch::torch_tensor(array(a[i, , , ], dim(a)[-1]), dtype = type)
      }
      out <- list(image = get(images, torch::torch_float32()),
                  mask = get(masks, torch::torch_long()))
      if (!is.null(dist)) out$dist <- get(dist, torch::torch_float32())
      out
    },
    .length = function() dim(images)[1]
  )
  torch::dataloader(ds(), batch_size = batch_size)
}

random_loader <- function(n = 4, size = 16, nCls = 3, nChn = 3, dist = FALSE, batch_size = 2) {
  dims <- function(chn) c(n, chn, size, size)
  array_loader(array(runif(prod(dims(nChn))), dims(nChn)),
               array(sample(nCls, prod(dims(1)), replace = TRUE), dims(1)),
               if (dist) array(runif(prod(dims(1)), 0, 20), dims(1)),
               batch_size = batch_size)
}

# Small, fast UNet settings
small_unet <- list(enChn = c(8, 8, 8, 8), dcChn = c(8, 8, 8, 8), btnChn = 8)
tiny_unet <- function(...) do.call(defineUNet, c(small_unet, list(...)))
