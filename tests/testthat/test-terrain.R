terrain_fns <- list(
  slope = function(r, ...) makeSlope(r, ...),
  aspect = function(r, ...) makeAspect(r, ...),
  hillshade = function(r, ...) makeHillshade(r, ...),
  hillshade_md = function(r, ...) makeHillshade(r, doMD = TRUE, ...),
  tpi = function(r, ...) makeTPI(r, outerRadius = 4, ...),
  tpi_annulus = function(r, ...) makeTPI(r, outerRadius = 4, mode = "annulus", ...),
  tri = function(r, ...) makeTRI(r, roughRadius = 3, ...),
  curvature = function(r, ...) makeCrv(r, smoothRadius = 3, ...),
  vis = function(r, ...) makeTerrainVisTorch(r, outerRadius = 4, hsRadius = 6, ...)
)

# Surface from a function of x and y relative to the center of a 61 x 61 grid
surface <- function(f, res = 1) {
  r <- make_rast(61, 61, rep(0, 3721), res)
  xy <- terra::crds(r) - 30.5 * res
  terra::values(r) <- f(xy[, 1], xy[, 2])
  r
}
bumpy <- function() surface(function(x, y) .3 * x + .1 * y + .01 * x^2 + 3 * sin(y / 6))

inner_diff <- function(a, b, res = 1) {
  e <- terra::ext(20, 40, 20, 40)
  max(abs(vals(terra::crop(a, e)) - vals(terra::crop(b, e))))
}

test_that("slope, aspect, and hillshade match terra", {
  skip_if_no_torch()
  z <- bumpy()
  expect_lt(inner_diff(makeSlope(z), terra::terrain(z, "slope")), 1e-3)
  expect_lt(inner_diff(makeAspect(z, flatThreshold = 0), terra::terrain(z, "aspect")), 1e-3)
  hs <- terra::shade(terra::terrain(z, "slope", unit = "radians"),
                     terra::terrain(z, "aspect", unit = "radians"), 45, 315)
  expect_lt(inner_diff(makeHillshade(z), terra::clamp(hs * 255, 0, 255)), 1e-2)
})

test_that("slope and aspect use compass directions and the cell size", {
  skip_if_no_torch()
  at <- function(r) r[30, 30][[1]]
  # Downslope directions
  expect_equal(at(makeAspect(surface(function(x, y) -y))) %% 360, 0, tolerance = 1e-3)
  expect_equal(at(makeAspect(surface(function(x, y) -x))), 90, tolerance = 1e-3)
  expect_equal(at(makeAspect(surface(function(x, y) y))), 180, tolerance = 1e-3)
  expect_equal(at(makeAspect(surface(function(x, y) x))), 270, tolerance = 1e-3)
  expect_equal(at(makeSlope(surface(function(x, y) x))), 45, tolerance = 1e-3)
  expect_equal(at(makeSlope(surface(function(x, y) x, 10), cellSize = 10)), 45, tolerance = 1e-3)

  south <- surface(function(x, y) y)
  expect_equal(at(makeAspect(south, mode = "northness")), -1, tolerance = 1e-3)
  expect_equal(at(makeAspect(south, mode = "eastness")), 0, tolerance = 1e-3)
  expect_equal(at(makeAspect(south, mode = "sei")), 45, tolerance = 1e-3)
  expect_equal(at(makeAspect(south, mode = "trasp")), (1 - cos(150 * pi / 180)) / 2, tolerance = 1e-3)
})

test_that("flat ground has neutral values everywhere, including the edges", {
  skip_if_no_torch()
  f <- surface(function(x, y) 0 * x + 100)
  for (g in list(makeSlope, makeTPI, makeTRI, makeCrv)) expect_lt(max(abs(vals(g(f)))), 1e-4)
  neutral <- c(aspect = -1, northness = 0, eastness = 0, trasp = .5, sei = 0)
  for (m in names(neutral)) {
    expect_equal(range(vals(makeAspect(f, mode = m))), rep(neutral[[m]], 2), info = m)
  }
})

test_that("curvatures match analytic values", {
  skip_if_no_torch()
  modes <- c("mean", "profile", "tangential", "planform")
  crv <- function(r, ...) {
    vapply(modes, function(m) makeCrv(r, mode = m, smoothRadius = 0, ...)[46, 40][[1]], numeric(1))
  }
  # On a sphere, mean, profile, and tangential curvature are all -1/radius
  for (res in c(1, 5)) {
    dome <- surface(function(x, y) sqrt((200 * res)^2 - x^2 - y^2), res)
    expect_equal(unname(crv(dome, cellSize = res)[1:3]), rep(-1 / (200 * res), 3), tolerance = 5e-3)
  }

  s <- surface(function(x, y) .01 * x^2 - .004 * y^2 + .006 * x * y + .2 * x + .1 * y)
  xy <- terra::xyFromCell(s, terra::cellFromRowCol(s, 46, 40)) - 30.5
  p <- .02 * xy[1] + .006 * xy[2] + .2
  q <- -.008 * xy[2] + .006 * xy[1] + .1
  r <- .02
  t <- -.008
  c0 <- .006
  g <- p^2 + q^2
  across <- q^2 * r - 2 * p * q * c0 + p^2 * t
  exact <- c(mean = ((1 + q^2) * r - 2 * p * q * c0 + (1 + p^2) * t) / (2 * (1 + g)^1.5),
             profile = (p^2 * r + 2 * p * q * c0 + q^2 * t) / (g * (1 + g)^1.5),
             tangential = across / (g * sqrt(1 + g)),
             planform = across / g^1.5)
  expect_equal(crv(s), exact, tolerance = 1e-3)
})

test_that("TPI and TRI match direct calculations, including edges and missing data", {
  skip_if_no_torch()
  set.seed(1)
  M <- matrix(cumsum(rnorm(600)), 20, 30)
  M[10:11, 12:14] <- NA
  r <- make_rast(20, 30, as.vector(t(M)))
  neighbors <- function(k, keep) {
    P <- M[pmin(pmax((1 - k):(20 + k), 1), 20), pmin(pmax((1 - k):(30 + k), 1), 30)]
    o <- expand.grid(a = -k:k, b = -k:k)
    o <- o[keep(sqrt(o$a^2 + o$b^2)), ]
    lapply(seq_len(nrow(o)), function(i) P[k + 1:20 + o$a[i], k + 1:30 + o$b[i]])
  }
  avg <- function(l) Reduce(`+`, l) / length(l)
  for (k in c(1, 3)) {
    tri <- avg(lapply(neighbors(k, function(d) d > 0 & d <= k), function(n) abs(n - M)))
    expect_equal(as.matrix(makeTRI(r, roughRadius = k), wide = TRUE), tri, ignore_attr = TRUE,
                 tolerance = 1e-5)
  }
  M[is.na(M)] <- 0
  r <- make_rast(20, 30, as.vector(t(M)))
  expect_equal(as.matrix(makeTPI(r, outerRadius = 3), wide = TRUE),
               M - avg(neighbors(3, function(d) d <= 3)), ignore_attr = TRUE, tolerance = 1e-5)
  expect_equal(as.matrix(makeTPI(r, innerRadius = 2, outerRadius = 3, mode = "annulus"), wide = TRUE),
               M - avg(neighbors(3, function(d) d >= 2 & d <= 3)), ignore_attr = TRUE, tolerance = 1e-5)
})

test_that("the number of rows per strip does not change the results", {
  skip_if_no_torch()
  set.seed(1)
  r <- make_rast(41, 27, 300 + 20 * sin(1:1107 / 40) + runif(1107))
  r[20:21, 10:12] <- NA
  for (nm in names(terrain_fns)) {
    f <- terrain_fns[[nm]]
    whole <- f(r)
    expect_true(terra::compareGeom(whole, r, lyrs = FALSE), info = nm)
    # Smaller than the window radius, uneven, and larger than the raster
    for (b in c(2, 17, 100)) {
      out <- f(r, blockRows = b)
      expect_equal(is.na(vals(out)), is.na(vals(whole)), info = paste(nm, b))
      d <- abs(vals(out) - vals(whole))
      if (nm == "aspect") d <- pmin(d, abs(360 - d))
      expect_lt(max(d, na.rm = TRUE), 5e-3)
    }
  }
})

test_that("integer DTMs with missing data give the same results as decimal DTMs", {
  skip_if_no_torch()
  set.seed(1)
  r <- make_rast(30, 30, round(300 + cumsum(rnorm(900)) * 3))
  r[14:15, 14:15] <- NA
  int <- terra::rast(to_file(r, datatype = "INT2S"))
  dbl <- terra::rast(to_file(r, datatype = "FLT4S"))
  for (nm in names(terrain_fns)) {
    expect_equal(vals(terrain_fns[[nm]](int)), vals(terrain_fns[[nm]](dbl)), tolerance = 1e-5, info = nm)
  }
})

test_that("terrain functions write files and check their inputs", {
  skip_if_no_torch()
  z <- bumpy()
  f <- tempfile(fileext = ".tif")
  for (b in list(NULL, 10)) {
    out <- makeSlope(z, writeRaster = TRUE, outName = f, blockRows = b)
    expect_equal(vals(terra::rast(f)), vals(makeSlope(z)), tolerance = 1e-5)
    expect_equal(vals(out), vals(terra::rast(f)))
  }
  expect_error(makeSlope(c(z, z)), "single band")
  for (b in list(0, NA, "a", 1:2)) expect_error(makeSlope(z, blockRows = b), "blockRows")
  # The input file must not be damaged
  src <- to_file(z)
  sum1 <- tools::md5sum(src)
  expect_error(suppressWarnings(makeSlope(terra::rast(src), writeRaster = TRUE, outName = src)))
  expect_equal(tools::md5sum(src), sum1)
})

test_that("the torch and terra terrain visualizations agree", {
  skip_on_cran()
  skip_if_no_torch()
  z <- bumpy()
  a <- makeTerrainVisTorch(z, hsRadius = 8, outerRadius = 6)
  b <- quiet(makeTerrainVisTerra(z, hsRadius = 8, outerRadius = 6))
  expect_equal(terra::nlyr(a), 3)
  for (i in 1:3) expect_lt(inner_diff(a[[i]], b[[i]]), 1e-3)
})
