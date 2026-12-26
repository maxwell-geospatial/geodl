## Submission

This is an update from version 0.4.0, which was published on 2026-11-17.

I am submitting this update soon after the last release because version 0.4.0
contains bugs that silently produce incorrect results. Most importantly, image
chips were written with rows and columns swapped, and several curvature and
roughness calculations were incorrect.

In this version:

* Bugs that impacted results were fixed. These are listed in NEWS.md.
* Memory use was reduced for raster processing functions.
* The help pages were revised.
* Tests using 'testthat' were added. Tests that require the libtorch/Lantern
  runtime, which 'torch' downloads separately, are skipped when it is not
  available, and longer tests are skipped on CRAN. As in version 0.4.0, examples
  that create torch tensors are only run if `torch::torch_is_installed()` is TRUE.

## Use of \dontrun{}

The remaining `\dontrun{}` examples need user-supplied geospatial data
(image/mask rasters, chip directories), a trained model, or a CUDA GPU, so they
cannot run during checks. Their placeholder paths (e.g. "PATH TO CHIPS FOLDER")
show where users supply their own data.

## Test environments

* Windows 11, R 4.6.1

## R CMD check results

0 errors | 0 warnings | 0 notes

## Reverse dependencies

There are no reverse dependencies.
