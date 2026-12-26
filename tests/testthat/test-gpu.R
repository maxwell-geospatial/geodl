# Set GEODL_TEST_GPU=true to also run these on a machine with a CUDA-enabled GPU
test_that("results on the GPU match the CPU", {
  skip_on_cran()
  skip_if_not(identical(Sys.getenv("GEODL_TEST_GPU"), "true"), "GEODL_TEST_GPU is not set to true")
  skip_if_no_torch()
  skip_if_not(torch::cuda_is_available(), "no CUDA device")

  set.seed(1)
  r <- make_rast(50, 40, 300 + cumsum(rnorm(2000)))
  for (f in list(makeSlope, makeTRI, makeCrv, makeTPI)) {
    expect_equal(vals(f(r, device = "cuda", blockRows = 20)), vals(f(r)), tolerance = 1e-4)
  }

  x <- make_rast(40, 48, runif(1920))
  m <- tiny_unet(inChn = 1)
  p <- function(cuda) {
    quiet(predictSpatial(x, m, tempfile(fileext = ".tif"), predType = "prob", nCls = 3, chpSize = 32,
                         stride_x = 8, stride_y = 8, crop = 4, nChn = 1, useCUDA = cuda))
  }
  cpu <- vals(p(FALSE))
  expect_equal(vals(p(TRUE)), cpu, tolerance = 1e-4)

  a <- torch::torch_rand(2, 3, 8, 8)
  t <- torch::torch_randint(1, 4, c(2, 1, 8, 8), dtype = torch::torch_long())
  loss <- function(dev) {
    num(defineUnifiedFocalLoss(nCls = 3, zeroStart = FALSE, device = dev)(a$to(device = dev), t$to(device = dev)))
  }
  expect_equal(loss("cuda"), loss("cpu"), tolerance = 1e-5)
})
