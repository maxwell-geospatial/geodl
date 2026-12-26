
<!-- README.md is generated from README.Rmd. Please edit that file -->

# geodl <img src="man/figures/logo.png" align="right" width="132" alt="geodl hex logo" />

<!-- badges: start -->

<!-- badges: end -->

geodl provides tools for geospatial semantic segmentation using
convolutional neural network-based deep learning, built on torch, luz,
and terra. Models can be trained using a CUDA-enabled GPU, and a Python
environment is not required.

The package includes tools to:

- **Prepare data**: make raster masks from vector data, save image chips
  to disk or generate them dynamically during training, and apply random
  augmentations.
- **Define models**: UNet, UNet3+, a DeepLabv3+-style model, and UNets
  with MobileNet-v2, ResNet, or EfficientNet-B2 encoders and optional
  ImageNet weights.
- **Train models**: a modified unified focal loss, assessment metrics,
  deep supervision, and callbacks for use with luz.
- **Predict and assess**: predict to full raster extents and calculate
  accuracy assessment metrics.
- **Characterize terrain**: calculate slope, aspect, hillshades,
  topographic position, topographic roughness, and curvature from
  digital terrain models using the CPU or GPU.

Full details are described in:

Maxwell, A.E., Farhadpour, S., Das, S. and Yang, Y., 2024. geodl: An R
package for geospatial deep learning semantic segmentation using torch
and terra. *PLoS One*, 19(12), p.e0315127.
[https://doi.org/10.1371/journal.pone.0315127](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0315127)

## Installation

You can install the released version of geodl from
[CRAN](https://CRAN.R-project.org/package=geodl) with:

``` r
install.packages("geodl")
```

You can install the development version of geodl from
[GitHub](https://github.com/maxwell-geospatial/geodl) with:

``` r
# install.packages("devtools")
devtools::install_github("maxwell-geospatial/geodl")
```

geodl uses torch, which requires additional libraries that are
downloaded separately. If you have not used torch before, install them
with:

``` r
torch::install_torch()
```

See the [torch installation
guide](https://torch.mlverse.org/docs/articles/installation) for
information about using a GPU.

## Example

This example shows the main steps for mapping two classes (background =
0 and positive = 1) using a three-band, 8-bit image. File paths should
be replaced with your own.

``` r
library(geodl)

# Make a raster mask from polygons, then make image chips
makeMasks(image = "image.tif", features = "features.shp", field = "code",
          outMask = "mask.tif", mode = "Mask")
makeChips(image = "image.tif", mask = "mask.tif", n_channels = 3, size = 256,
          stride_x = 256, stride_y = 256, outDir = "chips/")

# Define the dataset and dataloader; mskAdd = 1 changes the class codes to 1 and 2
chipsDF <- makeChipsDF(folder = "chips/")
trainDS <- defineSegDataSet(chipsDF, folder = "chips/", rescaleFactor = 255, mskAdd = 1)
trainDL <- torch::dataloader(trainDS, batch_size = 8, shuffle = TRUE)

# Train a UNet (use device = "cpu" if you do not have a GPU)
fitted <- defineUNet |>
  luz::setup(
    loss = defineUnifiedFocalLoss(nCls = 2, zeroStart = FALSE, device = "cuda"),
    optimizer = torch::optim_adamw,
    metrics = list(luz_metric_f1score(nCls = 2, zeroStart = FALSE))
  ) |>
  luz::set_hparams(inChn = 3, nCls = 2) |>
  luz::fit(trainDL, epochs = 10)

# Predict to the full image
pred <- predictSpatial(imgIn = "image.tif", model = fitted$model, predOut = "prediction.tif",
                       nCls = 2, chpSize = 256, stride_x = 128, stride_y = 128, crop = 32,
                       rescaleFactor = 255, useCUDA = TRUE)
```

In practice, separate training, validation, and testing data should be
used.

## Documentation

Full documentation, including a function reference, is available at the
[pkgdown website](https://wvview.org/geodl/index.html).

Chapters [22](https://www.wvview.org/gslr/c22geodlData.html),
[23](https://www.wvview.org/gslr/c23geodlModels.html),
[24](https://www.wvview.org/gslr/c24geodlBinary.html), and
[25](https://www.wvview.org/gslr/c25geodlMulticlass.html) of the free
and openly available online text [*Geospatial Supervised Learning using
R*](https://www.wvview.org/gslr/index.html) provide detailed workflows
and explanations.
