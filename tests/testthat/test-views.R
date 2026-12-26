codes <- list(cCodes = 1:3, cNames = c("a", "b", "c"), cColors = c("red", "green", "blue"))

test_that("batch viewing functions draw and restore graphics settings", {
  skip_if_no_torch()
  set.seed(1)
  dl <- random_loader(dist = TRUE)
  with_null_device({
    before <- graphics::par(c("mar", "mfrow"))
    expect_no_error(do.call(viewBatch, c(list(dl), codes)))
    for (mode in c("threshold", "linear", "gaussian")) {
      expect_no_error(do.call(viewDist, c(list(dl, edgeMode = mode), codes)))
    }
    expect_equal(graphics::par(c("mar", "mfrow")), before)
    expect_error(do.call(viewDist, c(list(random_loader()), codes)), "dist")
  })
})

test_that("viewBatchPreds() draws classes and probabilities", {
  skip_if_no_torch()
  set.seed(1)
  dl <- random_loader()
  show <- function(...) do.call(viewBatchPreds, c(list(dl, ..., useCUDA = FALSE), codes))
  m <- tiny_unet()
  with_null_device({
    expect_no_error(show(m))
    expect_no_error(show(m, probs = TRUE))
    expect_no_error(show(tiny_unet(useDS = TRUE), usedDS = TRUE))
  })
  bin <- random_loader(nCls = 2)
  with_null_device({
    for (p in c(TRUE, FALSE)) {
      expect_no_error(viewBatchPreds(bin, tiny_unet(nCls = 1), mode = "binary", probs = p, useCUDA = FALSE,
                                     cCodes = 0:2, cNames = c("a", "b", "c"),
                                     cColors = c("red", "green", "blue")))
    }
  })
})

test_that("viewChips() supports fewer or more samples than grid cells", {
  d <- make_test_chips(mode = "Divided")
  df <- makeChipsDF(d, mode = "Divided")
  show <- function(...) {
    viewChips(df, d, cCodes = 0:1, cNames = c("a", "b"), cColors = c("red", "blue"), useSeed = TRUE, ...)
  }
  with_null_device(suppressWarnings({
    for (mode in c("both", "image", "mask")) expect_no_error(show(nSamps = 4, mode = mode))
    expect_no_error(show(nSamps = 3, justPositive = TRUE, rescale = TRUE, rescaleVal = 2))
  }))
  with_null_device(expect_warning(show(nSamps = 5, cCnt = 2, rCnt = 2), "larger than the grid"))
})
