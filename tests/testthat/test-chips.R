read_chip <- function(d, name, band = 1, type = "images") {
  suppressWarnings(as.matrix(terra::rast(paste0(d, type, "/", name))[[band]], wide = TRUE))
}

test_that("makeChips() keeps chips north-up and aligned with the image", {
  d <- make_test_chips()
  x <- chip_inputs()
  S <- as.matrix(x$img[[1]], wide = TRUE)
  M <- as.matrix(x$msk, wide = TRUE)

  # Names hold the starting column, then the starting row
  expect_equal(read_chip(d, "chip_9_1.tif"), S[1:8, 9:16], ignore_attr = TRUE)
  expect_equal(read_chip(d, "chip_1_9.tif"), S[9:16, 1:8], ignore_attr = TRUE)
  expect_equal(read_chip(d, "chip_9_1.tif", type = "masks"), M[1:8, 9:16], ignore_attr = TRUE)
  expect_equal(read_chip(d, "chip_9_1.tif", band = 2),
               as.matrix(x$img[[2]], wide = TRUE)[1:8, 9:16], ignore_attr = TRUE, tolerance = 1e-6)

  # Chips past the right and bottom edges are shifted back inside the image
  expect_equal(read_chip(d, "chip_25_17.tif"), S[13:20, 21:28], ignore_attr = TRUE)
  expect_length(list.files(paste0(d, "images")), 12)
  expect_setequal(list.files(paste0(d, "images")), list.files(paste0(d, "masks")))
})

test_that("makeChips() modes separate positive and background chips", {
  div <- make_test_chips(mode = "Divided")
  cnt <- function(p) length(list.files(paste0(div, p), pattern = "\\.tif$"))
  # Columns 1-8 hold no positive cells
  expect_equal(cnt("images/background"), 3)
  expect_equal(cnt("images/positive"), 9)
  expect_equal(cnt("masks/background"), 3)
  expect_equal(cnt("masks/positive"), 9)

  pos <- make_test_chips(mode = "Positive")
  expect_length(list.files(paste0(pos, "images"), pattern = "\\.tif$"), 9)

  expect_message(makeChips("a", "b", outDir = "c", mode = "bad"), "Invalid Mode")
})

test_that("makeChips() accepts files, skips missing data, and checks the chip size", {
  x <- chip_inputs()
  x$img[2, 2] <- NA
  f <- to_file(x$img)
  d <- new_dir()
  makeChips(f, to_file(x$msk), size = 8, stride_x = 8, stride_y = 8, outDir = d)
  chips <- list.files(paste0(d, "images"))
  base <- sub("\\.tif$", "", basename(f))
  expect_length(chips, 11)
  expect_false(paste0(base, "_1_1.tif") %in% chips)
  expect_true(paste0(base, "_9_1.tif") %in% chips)
  expect_error(makeChips(x$img, x$msk, size = 24, outDir = new_dir()), "larger than")
})

test_that("makeChipsMultiClass() is deprecated and only writes positive chips", {
  x <- chip_inputs()
  d <- new_dir()
  expect_warning(
    makeChipsMultiClass(x$img, x$msk, size = 8, stride_x = 8, stride_y = 8, outDir = d),
    "deprecated")
  expect_length(list.files(paste0(d, "images")), 9)
})

test_that("makeChipsDF() lists chips and masks", {
  d <- make_test_chips()
  df <- makeChipsDF(d)
  expect_named(df, c("chpN", "chpPth", "mskPth"))
  expect_equal(nrow(df), 12)
  expect_true(all(file.exists(paste0(d, df$chpPth), paste0(d, df$mskPth))))

  csv <- tempfile(fileext = ".csv")
  shuffled <- makeChipsDF(d, outCSV = csv, shuffle = TRUE, saveCSV = TRUE, useEdgeDist = TRUE)
  expect_setequal(shuffled$chpN, df$chpN)
  expect_equal(shuffled$distPth, paste0("dist/", shuffled$chpN))
  expect_equal(utils::read.csv(csv)$chpN, shuffled$chpN)

  div <- makeChipsDF(make_test_chips(mode = "Divided"), mode = "Divided")
  expect_equal(c(table(div$division)), c(Background = 3, Positive = 9))
})

test_that("describeChips() summarizes bands and mask classes", {
  d <- make_test_chips()
  out <- suppressWarnings(describeChips(d, subSample = FALSE, subSamplePix = FALSE))
  expect_equal(nrow(out$ImageStats), 3)
  expect_equal(out$ImageStats$n, rep(12 * 64, 3))
  expect_equal(out$mskStats$value, c(0, 1))
  expect_equal(sum(out$mskStats$cnt), 12 * 64)

  all_vals <- unlist(lapply(list.files(paste0(d, "images")), function(n) read_chip(d, n)))
  expect_equal(out$ImageStats$mean[1], mean(all_vals))

  sub <- suppressWarnings(describeChips(d, numChips = 2, sampsPerChip = 5))
  expect_equal(sub$ImageStats$n, rep(10, 3))
})

test_that("makeMasks() rasterizes features, reprojects, and crops", {
  img <- make_rast(20, 20, runif(400))
  sq <- function(a, b) {
    sf::st_polygon(list(rbind(c(a, a), c(b, a), c(b, b), c(a, b), c(a, a))))
  }
  feat <- tempfile(fileext = ".gpkg")
  ext <- tempfile(fileext = ".gpkg")
  sf::st_write(sf::st_sf(code = 3, geometry = sf::st_sfc(sq(5, 10), crs = 32617)), feat, quiet = TRUE)
  sf::st_write(sf::st_transform(sf::st_sf(id = 1, geometry = sf::st_sfc(sq(0, 12), crs = 32617)), 4326),
               ext, quiet = TRUE)
  f <- to_file(img)
  out_i <- tempfile(fileext = ".tif")
  out_m <- tempfile(fileext = ".tif")

  makeMasks(f, feat, field = "code", outImage = out_i, outMask = out_m)
  m <- terra::rast(out_m)
  expect_equal(sum(vals(m) == 3), 25)
  expect_equal(sum(vals(m) == 0), 375)
  # Row 1 is north, so y from 5 to 10 is rows 11 to 15
  expect_true(all(as.matrix(m, wide = TRUE)[11:15, 6:10] == 3))
  expect_equal(vals(terra::rast(out_i)), vals(terra::rast(f)))

  expect_error(makeMasks(f, feat, crop = TRUE, field = "code", outMask = out_m, mode = "Mask"),
               "extent is required")
  makeMasks(f, feat, crop = TRUE, extent = ext, field = "code", outMask = out_m, mode = "Mask")
  expect_equal(dim(terra::rast(out_m))[1:2], c(12, 12))
  expect_equal(sum(vals(terra::rast(out_m)) == 3), 25)
  expect_message(makeMasks(f, feat, field = "code", mode = "bad"), "Invalid Mode")
})

test_that("makeBoundaryDistance() returns distances in pixels for any chip size", {
  d <- new_dir()
  dir.create(paste0(d, "masks"))
  for (n in c(16, 200)) {
    a <- matrix(0, n, n)
    a[, (n / 2 + 1):n] <- 1
    terra::writeRaster(terra::rast(a), paste0(d, "masks/m", n, ".tif"))
  }
  terra::writeRaster(terra::rast(matrix(1, 16, 16)), paste0(d, "masks/single.tif"))
  makeBoundaryDistance(sub("/$", "", d), noDataValue = 99)

  for (n in c(16, 200)) {
    out <- suppressWarnings(as.matrix(terra::rast(paste0(d, "dist/m", n, ".tif")), wide = TRUE))
    half <- n / 2
    # Cells on both sides of the boundary have a distance of zero
    expect_equal(out[3, ], c((half - 1):0, 0:(half - 1)), ignore_attr = TRUE, tolerance = 1e-5)
  }
  expect_true(all(suppressWarnings(vals(terra::rast(paste0(d, "dist/single.tif")))) == 99))

  div <- make_test_chips(mode = "Divided")
  makeBoundaryDistance(sub("/$", "", div))
  expect_length(list.files(paste0(div, "dist/positive")), 9)
  expect_length(list.files(paste0(div, "dist/background")), 3)
  expect_error(makeBoundaryDistance(tempdir()), "masks")
})
