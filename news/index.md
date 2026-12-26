# Changelog

## geodl 0.4.1

- The torch-based terrain functions now process large rasters in strips
  of rows, which greatly reduces memory use. The strip size can be set
  using the new `blockRows` argument.
  [`makeTRI()`](https://wvview.org/geodl/reference/makeTRI.md) also now
  uses much less memory for a given strip size. If `writeRaster = TRUE`,
  the returned SpatRaster now references the file written to disk as
  opposed to holding the values in memory.
- The torch-based terrain functions now accept DTMs stored as integers.
- [`predictSpatial()`](https://wvview.org/geodl/reference/predictSpatial.md)
  now reads, predicts, and writes one row of chips at a time as opposed
  to holding the full image and prediction in memory (or on the GPU).
  Results are unchanged. The returned SpatRaster now references the file
  written to disk, and `predOut` cannot be the same file as the input
  image. Integer images can now be used with `normalize = TRUE`.
- The help pages for the terrain functions now provide the formulas used
  to calculate each derivative. All help pages now have descriptive
  titles, and incorrect default values, argument descriptions, and names
  of returned objects have been corrected.

### Bug fixes that change results

- **Chip orientation**:
  [`makeChips()`](https://wvview.org/geodl/reference/makeChips.md) wrote
  chips with rows and columns swapped, and
  [`predictSpatial()`](https://wvview.org/geodl/reference/predictSpatial.md)
  passed swapped chips to the model. Both now use the same orientation
  as the input raster, which also matches
  [`defineDynamicSegDataSet()`](https://wvview.org/geodl/reference/defineDynamicSegDataSet.md)
  and
  [`saveDynamicChips()`](https://wvview.org/geodl/reference/saveDynamicChips.md).
  Chips created with earlier versions of
  [`makeChips()`](https://wvview.org/geodl/reference/makeChips.md)
  should be regenerated and models trained on them should be retrained
  before using
  [`predictSpatial()`](https://wvview.org/geodl/reference/predictSpatial.md).
- [`assessDL()`](https://wvview.org/geodl/reference/assessDL.md) no
  longer assigns class names to the wrong rows and columns of the
  confusion matrix when the names are not in alphabetical order.
  `cropFactorPred` is now applied to the predictions as opposed to the
  model input.
- [`callback_ema()`](https://wvview.org/geodl/reference/callback_ema.md)
  now maintains and applies the moving average. Previously, it had no
  effect.
- [`callback_freeze_stages()`](https://wvview.org/geodl/reference/callback_freeze_stages.md)
  now stops all updates to frozen parameters. Previously, they were
  still updated by optimizers that use momentum or weight decay.
- Added
  [`callback_edge_dist()`](https://wvview.org/geodl/reference/callback_edge_dist.md),
  which is required to use `useEdgeDist = TRUE` when training with luz.
  Previously, the distance weights were silently ignored. The unified
  focal loss now raises an error if `useEdgeDist = TRUE` and no
  distances are available.
- The unified focal loss no longer produces `NaN` gradients when a class
  probability reaches 1.
- [`makeDynamicChipsSF()`](https://wvview.org/geodl/reference/makeDynamicChipsSF.md):
  `extentCrop` now shrinks the extent, regardless of sign, and
  background locations now respect `backgroundDist`.
- [`makeCrv()`](https://wvview.org/geodl/reference/makeCrv.md) and
  [`defineTerrainSeg()`](https://wvview.org/geodl/reference/defineTerrainSeg.md)
  now use `cellSize` when calculating curvatures.
- [`makeCrv()`](https://wvview.org/geodl/reference/makeCrv.md) gains
  `mode = "tangential"`. Mean curvature now uses the standard
  definition, or the average of profile and tangential curvature.
  Previously, it was the average of profile and planform curvature.
- Profile curvature in
  [`makeCrv()`](https://wvview.org/geodl/reference/makeCrv.md) and
  [`defineTerrainSeg()`](https://wvview.org/geodl/reference/defineTerrainSeg.md)
  now uses the standard definition. Previously, it was divided by the
  cube of the slope gradient, which inflated values on gentle slopes.
- [`makeBoundaryDistance()`](https://wvview.org/geodl/reference/makeBoundaryDistance.md)
  now returns distances in pixels for small chips without a coordinate
  reference system, which were previously treated as longitude/latitude.
- [`predictSpatial()`](https://wvview.org/geodl/reference/predictSpatial.md)
  no longer leaves unpredicted cells when the image is only one chip
  wide or tall. Strides larger than `chpSize - 2*crop` are reduced, with
  a warning, to avoid gaps.
- The torch-based terrain functions and
  [`defineTerrainSeg()`](https://wvview.org/geodl/reference/defineTerrainSeg.md)
  now replicate edge cells as opposed to padding with zeros, which
  created artifacts along the raster border.
- [`makeTRI()`](https://wvview.org/geodl/reference/makeTRI.md) no longer
  treats the center cell as its own neighbor, which added a fraction of
  the elevation to every result. Missing cells now only impact cells
  within `roughRadius` as opposed to the surrounding square window.
- [`makeAspect()`](https://wvview.org/geodl/reference/makeAspect.md) now
  assigns neutral values to flat cells for `"northness"`, `"eastness"`,
  and `"sei"`
  0.  and `"trasp"` (0.5).
- Photometric augmentations no longer clamp normalized data to 0 to 1.
  Contrast augmentations now work for any number of bands. Hue and
  saturation are skipped, with a warning, if there are not three bands.
- Batch normalization statistics of frozen layers are no longer updated
  during training.
- [`defineUNet()`](https://wvview.org/geodl/reference/defineUNet.md) now
  uses residual connections when `btnBlock = "dws"` and `useRes = TRUE`,
  and the ASPP module now supports `actFunc = "gelu"`.

### Other bug fixes

- [`defineEfficientUNetB2()`](https://wvview.org/geodl/reference/defineEfficientUNetB2.md)
  works with current versions of torchvision and supports inputs that do
  not have three channels and `useASPP = TRUE`.
- `load_weights(encoderOnly = TRUE)` no longer fails.
- [`defineTerrainSeg()`](https://wvview.org/geodl/reference/defineTerrainSeg.md)
  no longer requires a GPU.
- [`assessRaster()`](https://wvview.org/geodl/reference/assessRaster.md)
  and [`assessDL()`](https://wvview.org/geodl/reference/assessDL.md)
  support classes that are missing from the predictions and/or reference
  data.
  [`assessRaster()`](https://wvview.org/geodl/reference/assessRaster.md)
  gains a `cCodes` argument, and its default `mappings` now work.
- [`makeDynamicChipsSF()`](https://wvview.org/geodl/reference/makeDynamicChipsSF.md)
  accepts formats with a geometry column that is not named “geometry”,
  such as GeoPackages.
- [`makeChips()`](https://wvview.org/geodl/reference/makeChips.md)
  accepts SpatRaster objects, as documented.
- [`defineUnifiedFocalLoss()`](https://wvview.org/geodl/reference/defineUnifiedFocalLoss.md)
  and
  [`defineUnifiedFocalLossDS()`](https://wvview.org/geodl/reference/defineUnifiedFocalLossDS.md)
  no longer fail if `classAvgDist = TRUE`.
- [`viewChips()`](https://wvview.org/geodl/reference/viewChips.md) no
  longer fails if `nSamps` is not equal to `cCnt * rCnt`.

## geodl 0.4.0

CRAN release: 2026-11-17

- [`defineUNet()`](https://wvview.org/geodl/reference/defineUNet.md) now
  subsumes the former `defineCBAMUNet()` and `defineConvNeXtUNet()`
  variants, which have been removed:
  - New `useCBAM` argument applies a Convolutional Block Attention
    Module (CBAM) to each encoder skip connection. When
    `useCBAM = TRUE`, `useSE` and `useAttn` are forced to FALSE.
  - New `encBlocks`, `decBlocks`, and `btnBlock` arguments let each
    encoder block, each decoder block, and the bottleneck independently
    use a standard double convolution block (`"double"`, the default), a
    depthwise-separable double convolution (`"dws"`), or a
    ConvNeXt-style block (`"convnext"`). `btnBlock` also accepts
    `"aspp"`.
  - `useASPP` is deprecated in favor of `btnBlock = "aspp"`.
- Added `dwsDoubleConv()`: a double convolution block whose second 3x3
  convolution is replaced with a depthwise separable convolution.
- Added `dwsDoubleConvR()`, the residual counterpart to
  `dwsDoubleConv()`. `useRes = TRUE` in
  [`defineUNet()`](https://wvview.org/geodl/reference/defineUNet.md) and
  [`defineDLab()`](https://wvview.org/geodl/reference/defineDLab.md) now
  also applies to `"dws"` encoder/decoder/bottleneck blocks (previously
  it only affected `"double"` blocks; `"convnext"` blocks remain always
  residual regardless of `useRes`).
- Added
  [`defineResNetUNet()`](https://wvview.org/geodl/reference/defineResNetUNet.md):
  a UNet with a torchvision ResNet encoder (ResNet-18, -34, -50, -101,
  or -152, selected via `backbone`), following the
  [`defineMobileUNet()`](https://wvview.org/geodl/reference/defineMobileUNet.md)
  design with optional ImageNet pre-training, stem-weight averaging for
  non-RGB inputs, attention gates, deep supervision, encoder freezing,
  and per-stage learning rates.
- Renamed `defineDeepLabV3Plus()` to
  [`defineDLab()`](https://wvview.org/geodl/reference/defineDLab.md)
  (the encoder is a plain max-pooled CNN rather than an atrous backbone,
  so the DeepLabv3+ name was misleading). It gains `encBlocks` and
  `decBlock` arguments for choosing `"double"` / `"dws"` / `"convnext"`
  blocks per encoder block and for the decoder block, plus an `expRatio`
  argument for the ConvNeXt blocks.
- [`defineUNet3p()`](https://wvview.org/geodl/reference/defineUNet3p.md):
  - The full-scale skip connections now upsample with bilinear
    interpolation instead of transpose convolutions, matching the
    original UNet3+ and reducing the parameter count.
  - New `skipProj` argument (`"conv3x3"`, the default, or `"conv1x1"`)
    selects the per-branch channel-unification convolution.
  - New `encBlocks` and `btnBlock` arguments choose `"double"` / `"dws"`
    / `"convnext"` blocks per encoder block and for the bottleneck
    (`btnBlock` also accepts `"aspp"`), plus an `expRatio` argument for
    the ConvNeXt blocks. `useASPP` is deprecated in favor of
    `btnBlock = "aspp"`.
  - New `useRes` argument adds residual connections to the
    `"double"`/`"dws"` encoder blocks, the `"double"`/`"dws"`/`"aspp"`
    bottleneck, and the four per-node decoder feature-aggregation blocks
    (`d1Blk`-`d4Blk`, using a parameter-free identity skip since their
    input and output channel counts always match). Note this changes the
    default `btnBlock = "aspp"` bottleneck from always-residual
    (`asppBlkR`) to residual only when `useRes = TRUE`, matching
    [`defineUNet()`](https://wvview.org/geodl/reference/defineUNet.md)/[`defineDLab()`](https://wvview.org/geodl/reference/defineDLab.md).
- `\donttest{}` examples for the `luz_metric_*()` functions are now
  skipped when the torch runtime (Lantern) is not installed. This fixes
  the CRAN donttest failure that led to the package being archived.
- Plotting functions
  ([`viewBatch()`](https://wvview.org/geodl/reference/viewBatch.md),
  [`viewBatchPreds()`](https://wvview.org/geodl/reference/viewBatchPreds.md),
  [`viewChips()`](https://wvview.org/geodl/reference/viewChips.md),
  [`viewDist()`](https://wvview.org/geodl/reference/viewDist.md)) now
  restore the user’s graphical parameters on exit.
- Informational output from callbacks and model constructors now uses
  [`message()`](https://rdrr.io/r/base/message.html) instead of
  [`cat()`](https://rdrr.io/r/base/cat.html), so it can be suppressed
  with [`suppressMessages()`](https://rdrr.io/r/base/message.html).
- Added return value documentation for the terrain functions
  ([`makeSlope()`](https://wvview.org/geodl/reference/makeSlope.md),
  [`makeAspect()`](https://wvview.org/geodl/reference/makeAspect.md),
  [`makeHillshade()`](https://wvview.org/geodl/reference/makeHillshade.md),
  [`makeTPI()`](https://wvview.org/geodl/reference/makeTPI.md),
  [`makeTRI()`](https://wvview.org/geodl/reference/makeTRI.md),
  [`makeCrv()`](https://wvview.org/geodl/reference/makeCrv.md)).

## geodl 0.3.3

- Updated torch-dependent examples so they are skipped when the torch
  runtime dependencies, including Lantern, are unavailable.
- Fixed example typo in
  [`defineUnifiedFocalLoss()`](https://wvview.org/geodl/reference/defineUnifiedFocalLoss.md)
  where `pred2` was used twice.

## geodl 0.3.0

CRAN release: 2025-11-12

- Support for three model architectures: UNet, UNet with MobileNetv2
  encoder, and UNet3+
- UNet with MobileNetv2 encoder is no longer limited to three input
  predictor variables
- Assessment and prediction functions now expect a nn_module object as
  opposed to a luz fitted object
- Dynamically generate chips during training process as opposed to
  saving them to disk beforehand (still experimental)
- Ignore outer rows and columns of cells when calculating loss or
  assessment metrics if desired
- Use R torch to calculate several different land surface parameters
  (LSPs) from a digital terrain model: slope, hillshade, aspect,
  northwardness, eastwardness, transformed solar radiation aspect index
  (TRASP), site exposure index (SEI), topographic position index (TPI),
  and surface curvatures (mean, profile, and planform)
- Calculate three-band terrain visualization raster grid from a DTM
  using torch or terra
- New specialized model for extracting geomorphic features from digital
  terrain models (DTMs)
- New function to count the number of trainable parameters in a model
- Fixed issue with chip generation pipeline that caused some chips with
  NA cells to be written
- Updated atrous spatial pyramid pooling (ASPP) module to align with the
  version used within DeepLabv3+

## geodl 0.2.0

CRAN release: 2024-08-20

- Initial CRAN submission.
