# 200 x 200 image with one feature from 90 to 110 in both directions
dynamic_inputs <- function(ext = "gpkg") {
  d <- new_dir()
  set.seed(1)
  terra::writeRaster(make_rast(200, 200, matrix(runif(160000), ncol = 4)), paste0(d, "img.tif"))
  sq <- function(a, b) {
    sf::st_polygon(list(rbind(c(a, a), c(b, a), c(b, b), c(a, b), c(a, a))))
  }
  geom <- function(...) sf::st_sfc(..., crs = 32617)
  w <- function(x, n) {
    suppressWarnings(sf::st_write(x, paste0(d, n, ".", ext), quiet = TRUE))
  }
  feat <- geom(sq(90, 110))
  w(sf::st_sf(code = 1, class = "x", geometry = feat), "feat")
  w(sf::st_sf(id = 1, geometry = geom(sq(0, 200))), "ext")
  w(sf::st_sf(code = c(1, 1), class = "x",
              geometry = geom(sf::st_point(c(100, 100)), sf::st_point(c(5, 5)))), "pnt")
  list(feat = feat, dir = d, make = function(...) {
    makeDynamicChipsSF(pntPth = d, pntName = paste0("pnt.", ext),
                       featPth = d, featName = paste0("feat.", ext),
                       extentPth = d, extentName = paste0("ext.", ext),
                       imgPth = d, imgName = "img.tif", ...)
  })
}

test_that("makeDynamicChipsSF() crops the extent for either sign and any format", {
  for (ext in c("gpkg", "shp")) {
    x <- dynamic_inputs(ext)
    expect_equal(nrow(x$make(extentCrop = 50)), 1)
    expect_equal(nrow(x$make(extentCrop = -50)), 1)
    expect_equal(nrow(x$make(extentCrop = 0)), 2)
  }
  expect_error(x$make(extentCrop = 150), "No area remains")
})

test_that("makeDynamicChipsSF() places background points away from features", {
  x <- dynamic_inputs()
  s <- x$make(extentCrop = 20, doBackground = TRUE, backgroundCnt = 50, backgroundDist = 40,
              useSeed = TRUE, seed = 1, doShuffle = TRUE)
  b <- s[s$class == "Background", ]
  expect_equal(nrow(b), 50)
  expect_equal(nrow(s), 51)
  expect_equal(s$chipID, 1:51)
  expect_true(all(b$code == 0))
  expect_gte(min(as.numeric(sf::st_distance(b, x$feat))), 40)
  bb <- sf::st_bbox(b)
  expect_true(all(bb[1:2] >= 20) && all(bb[3:4] <= 180))

  expect_warning(
    s <- x$make(doBackground = TRUE, backgroundCnt = 5, backgroundDist = 500),
    "Only 0 of 5")
  expect_equal(nrow(s), 1)
})

test_that("checkDynamicChips() and saveDynamicChips() handle chips past the image edge", {
  x <- dynamic_inputs()
  s <- x$make(extentCrop = 0)
  chk <- checkDynamicChips(s, chipSize = 32, cellSize = 1)
  expect_equal(chk$cCntImg[1], 32)
  expect_equal(chk$rCntMsk[1], 32)
  expect_equal(chk$bCntImg[1], 4)
  expect_equal(chk$naCntImg[1], 0)
  # The second point is 5 units from the corner of the image
  expect_lt(chk$cCntImg[2], 32)

  s <- x$make(extentCrop = 20, doBackground = TRUE, backgroundCnt = 2, backgroundDist = 30)
  for (mode in c("All", "Positive", "Divided")) {
    d <- new_dir()
    saveDynamicChips(s, chipSize = 32, cellSize = 1, outDir = d, mode = mode)
    n <- length(list.files(paste0(d, "images"), pattern = "\\.tif$", recursive = TRUE))
    expect_equal(n, if (mode == "Positive") 1 else 3)
  }
  expect_length(list.files(paste0(d, "masks/positive")), 1)
  # The 20 x 20 feature is inside of the chip
  expect_equal(sum(vals(terra::rast(paste0(d, "masks/positive/chip_1.tif")))), 400)
  expect_message(saveDynamicChips(s, outDir = d, mode = "bad"), "Invalid Mode")
})

test_that("defineDynamicSegDataSet() returns image and mask tensors", {
  skip_if_no_torch()
  x <- dynamic_inputs()
  s <- x$make(extentCrop = 20)
  img <- as.matrix(terra::rast(paste0(x$dir, "img.tif"))[[2]], wide = TRUE)

  item <- defineDynamicSegDataSet(s, chipSize = 32, cellSize = 1, bands = c(2, 3),
                                  mskAdd = 1)$.getitem(1)
  expect_equal(item$image$shape, c(2, 32, 32))
  expect_equal(item$mask$shape, c(1, 32, 32))
  expect_equal(as.array(item$image[1, , ]), img[85:116, 85:116], ignore_attr = TRUE, tolerance = 1e-6)
  msk <- as.array(item$mask[1, , ])
  expect_equal(sum(msk == 2), 400)
  expect_true(all(msk[7:26, 7:26] == 2))

  expect_warning(
    ds <- defineDynamicSegDataSet(s, chipSize = 32, cellSize = 1, bands = 1:4, normalize = TRUE,
                                  bMns = rep(.5, 4), bSDs = rep(.3, 4), doAugs = TRUE, maxAugs = 8,
                                  probVFlip = 1, probHFlip = 1, probRotate = 1, probBrightness = 1,
                                  probContrast = 1, probGamma = 1, probHue = 1, probSaturation = 1),
    "three bands")
  item <- ds$.getitem(1)
  expect_equal(item$image$shape, c(4, 32, 32))
  # Normalized data must not be clamped to 0 to 1
  expect_lt(as.numeric(item$image$min()), -0.5)
  expect_equal(as.numeric(item$mask$sum()), 400)
})
