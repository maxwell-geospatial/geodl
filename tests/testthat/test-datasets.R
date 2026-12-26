test_that("defineSegDataSet() returns correctly oriented and scaled tensors", {
  skip_if_no_torch()
  d <- make_test_chips()
  df <- makeChipsDF(d)
  i <- which(df$chpN == "chip_9_1.tif")
  x <- chip_inputs()
  S <- as.matrix(x$img[[1]], wide = TRUE)[1:8, 9:16]
  M <- as.matrix(x$msk, wide = TRUE)[1:8, 9:16]

  suppressWarnings({
    item <- defineSegDataSet(df, d, mskAdd = 1)$.getitem(i)
    expect_equal(item$image$shape, c(3, 8, 8))
    expect_equal(item$mask$shape, c(1, 8, 8))
    expect_equal(as.array(item$image[1, , ]), S, ignore_attr = TRUE)
    expect_equal(as.array(item$mask[1, , ]), M + 1, ignore_attr = TRUE)

    item <- defineSegDataSet(df, d, bands = c(2, 1), normalize = TRUE, bMns = c(0, 100),
                             bSDs = c(1, 50), rescaleFactor = 2)$.getitem(i)
    expect_equal(as.array(item$image[2, , ]), (S - 100) / 50 / 2, ignore_attr = TRUE, tolerance = 1e-6)
  })
  expect_length(defineSegDataSet(df, d), 12)
})

test_that("geometric augmentations are applied to the image, mask, and distance grid", {
  skip_if_no_torch()
  d <- make_test_chips()
  suppressWarnings(makeBoundaryDistance(sub("/$", "", d)))
  df <- makeChipsDF(d, useEdgeDist = TRUE)
  i <- which(df$chpN == "chip_9_1.tif")
  item <- function(...) {
    suppressWarnings(defineSegDataSet(df, d, useEdgeDist = TRUE, maxAugs = 8, ...)$.getitem(i))
  }
  arr <- function(x) lapply(x, function(t) as.array(t[1, , ]))
  o <- arr(item())
  v <- arr(item(doAugs = TRUE, probVFlip = 1))
  h <- arr(item(doAugs = TRUE, probHFlip = 1))
  for (nm in c("image", "mask", "dist")) {
    expect_equal(v[[nm]], o[[nm]][8:1, ], ignore_attr = TRUE)
    expect_equal(h[[nm]], o[[nm]][, 8:1], ignore_attr = TRUE)
  }

  # The same rotation has to be used for all grids
  set.seed(1)
  rot90 <- function(m) t(m[8:1, ])
  for (k in 1:6) {
    r <- arr(item(doAugs = TRUE, probRotation = 1))
    turns <- lapply(o, function(m) list(m, rot90(m), rot90(rot90(m)), rot90(rot90(rot90(m)))))
    hit <- which(vapply(turns$image, function(m) isTRUE(all.equal(m, r$image)), logical(1)))
    expect_length(hit, 1)
    expect_equal(r$mask, turns$mask[[hit]], ignore_attr = TRUE)
    expect_equal(r$dist, turns$dist[[hit]], ignore_attr = TRUE)
  }
})

test_that("photometric augmentations preserve the data range", {
  skip_if_no_torch()
  torch::torch_manual_seed(1)
  aug <- geodl:::.photoAug
  for (nb in c(1, 3, 4)) {
    y <- torch::torch_randn(nb, 8, 8)
    expect_lt(max_diff(aug(y, "brightness", 1), y), 1e-5)
    types <- c("brightness", "contrast", "gamma", if (nb == 3) c("hue", "saturation"))
    for (type in types) {
      out <- aug(y, type, if (type == "hue") 0.1 else 1.1)
      expect_equal(out$shape, y$shape)
      expect_gte(as.numeric(out$min()), as.numeric(y$min()) - 1e-5)
      expect_lte(as.numeric(out$max()), as.numeric(y$max()) + 1e-5)
      expect_gt(max_diff(out, y), 0)
    }
  }
  # RGB data scaled from 0 to 1 are treated as in torchvision
  y <- torch::torch_rand(3, 8, 8)
  expect_lt(max_diff(aug(y, "contrast", 1.1),
                     torchvision::transform_adjust_contrast(y, 1.1)), 1e-6)
})

test_that("describeBatch() summarizes the first batch", {
  skip_if_no_torch()
  img <- array(runif(4 * 2 * 8 * 8), c(4, 2, 8, 8))
  msk <- array(rep(c(1, 2, 2, 3), 64), c(4, 1, 8, 8))
  out <- describeBatch(array_loader(img, msk, batch_size = 4))
  expect_equal(out$batchSize, 4)
  expect_equal(out$imageShape, c("4", "2", "8", "8"))
  expect_equal(out$maskShape, c("4", "1", "8", "8"))
  expect_equal(out$bndMns, apply(img, 2, mean), tolerance = 1e-5)
  expect_equal(out$bndSDs, apply(img, 2, sd), tolerance = 1e-5)
  expect_equal(c(out$minIndex, out$maxIndex), c(1, 3))
  expect_equal(sum(out$maskCount), 256)
  expect_equal(tail(out$maskCount, 3), c(64, 128, 64))
  expect_equal(tail(describeBatch(array_loader(img, msk - 1, batch_size = 4),
                                  zeroStart = TRUE)$maskCount, 3), c(64, 128, 64))
})
