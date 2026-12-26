# Package index

## Terrain Derivatives

Compute land surface parameters (LSPs) from a digital terrain model and
build multi-band terrain visualizations, using either terra or torch.

- [`makeSlope()`](https://wvview.org/geodl/reference/makeSlope.md) :
  Calculate topographic slope using torch
- [`makeAspect()`](https://wvview.org/geodl/reference/makeAspect.md) :
  Calculate topographic aspect or a related metric using torch
- [`makeCrv()`](https://wvview.org/geodl/reference/makeCrv.md) :
  Calculate surface curvature using torch
- [`makeTPI()`](https://wvview.org/geodl/reference/makeTPI.md) :
  Calculate a topographic position index (TPI) using torch
- [`makeTRI()`](https://wvview.org/geodl/reference/makeTRI.md) :
  Calculate a topographic roughness index (TRI) using torch
- [`makeHillshade()`](https://wvview.org/geodl/reference/makeHillshade.md)
  : Calculate a hillshade using torch
- [`makeTerrainVisTerra()`](https://wvview.org/geodl/reference/makeTerrainVisTerra.md)
  : Make a three-band terrain stack using terra
- [`makeTerrainVisTorch()`](https://wvview.org/geodl/reference/makeTerrainVisTorch.md)
  : Make a three-band terrain stack using torch

## Chip Generation and Inspection

Generate masks and image/mask chips from larger rasters, list and
describe chips, and visually check chips prior to training.

- [`makeMasks()`](https://wvview.org/geodl/reference/makeMasks.md) :
  Make a raster mask from vector data
- [`makeChips()`](https://wvview.org/geodl/reference/makeChips.md) :
  Make image chips and masks
- [`makeChipsMultiClass()`](https://wvview.org/geodl/reference/makeChipsMultiClass.md)
  : Make multiclass image chips and masks (deprecated)
- [`makeChipsDF()`](https://wvview.org/geodl/reference/makeChipsDF.md) :
  Make a data frame of image chips and masks
- [`makeBoundaryDistance()`](https://wvview.org/geodl/reference/makeBoundaryDistance.md)
  : Make distance-to-class-boundary grids
- [`describeChips()`](https://wvview.org/geodl/reference/describeChips.md)
  : Summarize image chips and masks
- [`viewChips()`](https://wvview.org/geodl/reference/viewChips.md) :
  View image chips and masks
- [`addCoordNoise()`](https://wvview.org/geodl/reference/addCoordNoise.md)
  : Add random noise to point locations

## Dynamic Chip Generation

Generate chips on-the-fly from points and larger rasters during training
instead of writing chips to disk beforehand.

- [`makeDynamicChipsSF()`](https://wvview.org/geodl/reference/makeDynamicChipsSF.md)
  : Define chip locations for dynamic generation
- [`saveDynamicChips()`](https://wvview.org/geodl/reference/saveDynamicChips.md)
  : Save dynamically generated chips to disk
- [`checkDynamicChips()`](https://wvview.org/geodl/reference/checkDynamicChips.md)
  : Check chips defined for dynamic generation

## Datasets and DataLoaders

torch dataset subclasses for geospatial semantic segmentation and
functions for inspecting a mini-batch.

- [`defineSegDataSet()`](https://wvview.org/geodl/reference/defineSegDataSet.md)
  : Define a dataset using chips saved to disk
- [`defineDynamicSegDataSet()`](https://wvview.org/geodl/reference/defineDynamicSegDataSet.md)
  [`defineDynmamicSegDataSet()`](https://wvview.org/geodl/reference/defineDynamicSegDataSet.md)
  : Define a dataset using dynamically generated chips
- [`describeBatch()`](https://wvview.org/geodl/reference/describeBatch.md)
  : Summarize a mini-batch of chips and masks
- [`viewBatch()`](https://wvview.org/geodl/reference/viewBatch.md) :
  View a mini-batch of chips and masks
- [`viewBatchPreds()`](https://wvview.org/geodl/reference/viewBatchPreds.md)
  : View predictions for a mini-batch
- [`viewDist()`](https://wvview.org/geodl/reference/viewDist.md) : View
  boundary distances and edge weights

## Model Architectures

Configurable UNet-family semantic segmentation architectures as
torch::nn_module() subclasses.

- [`defineUNet()`](https://wvview.org/geodl/reference/defineUNet.md) :
  Define a UNet model
- [`defineUNet3p()`](https://wvview.org/geodl/reference/defineUNet3p.md)
  : Define a UNet3+ model
- [`defineMobileUNet()`](https://wvview.org/geodl/reference/defineMobileUNet.md)
  : Define a UNet model with a MobileNet-v2 encoder
- [`defineResNetUNet()`](https://wvview.org/geodl/reference/defineResNetUNet.md)
  : Define a UNet model with a ResNet encoder
- [`defineEfficientUNetB2()`](https://wvview.org/geodl/reference/defineEfficientUNetB2.md)
  : Define a UNet model with an EfficientNet-B2 encoder
- [`defineDLab()`](https://wvview.org/geodl/reference/defineDLab.md) :
  Define a DeepLabv3+-style model
- [`defineTerrainSeg()`](https://wvview.org/geodl/reference/defineTerrainSeg.md)
  : Define a terrain segmentation model
- [`countParams()`](https://wvview.org/geodl/reference/countParams.md) :
  Count model parameters

## Loss Functions

Unified focal loss and regression loss implementations for luz.

- [`defineUnifiedFocalLoss()`](https://wvview.org/geodl/reference/defineUnifiedFocalLoss.md)
  : Define a unified focal loss
- [`defineUnifiedFocalLossDS()`](https://wvview.org/geodl/reference/defineUnifiedFocalLossDS.md)
  : Define a unified focal loss for deep supervision
- [`defineRegressionLoss()`](https://wvview.org/geodl/reference/defineRegressionLoss.md)
  : Define a regression loss
- [`make_ds_weights()`](https://wvview.org/geodl/reference/make_ds_weights.md)
  : Make deep supervision loss weights

## Training Metrics

luz_metric() implementations for semantic segmentation.

- [`luz_metric_overall_accuracy()`](https://wvview.org/geodl/reference/luz_metric_overall_accuracy.md)
  : Overall accuracy metric for use with luz
- [`luz_metric_f1score()`](https://wvview.org/geodl/reference/luz_metric_f1score.md)
  : F1-score metric for use with luz
- [`luz_metric_recall()`](https://wvview.org/geodl/reference/luz_metric_recall.md)
  : Recall metric for use with luz
- [`luz_metric_precision()`](https://wvview.org/geodl/reference/luz_metric_precision.md)
  : Precision metric for use with luz

## Training Callbacks

luz_callback() implementations for staged training, EMA, and logging.

- [`callback_save_model_state_dict()`](https://wvview.org/geodl/reference/callback_save_model_state_dict.md)
  : Save the model state dictionary after each epoch
- [`callback_per_stage_optimizer()`](https://wvview.org/geodl/reference/callback_per_stage_optimizer.md)
  : Use per-stage learning rates
- [`callback_freeze_stages()`](https://wvview.org/geodl/reference/callback_freeze_stages.md)
  : Freeze model stages during training
- [`callback_unfreeze_stages()`](https://wvview.org/geodl/reference/callback_unfreeze_stages.md)
  : Unfreeze model stages during training
- [`callback_ema()`](https://wvview.org/geodl/reference/callback_ema.md)
  : Maintain an exponential moving average of model weights
- [`callback_ds_weight_decay()`](https://wvview.org/geodl/reference/callback_ds_weight_decay.md)
  : Decay deep supervision loss weights
- [`callback_reconfigure_loss()`](https://wvview.org/geodl/reference/callback_reconfigure_loss.md)
  : Reconfigure the unified focal loss during training
- [`callback_edge_dist()`](https://wvview.org/geodl/reference/callback_edge_dist.md)
  : Pass boundary distances to the loss
- [`callback_training_log()`](https://wvview.org/geodl/reference/callback_training_log.md)
  : Log learning rates and loss weights

## Reproducibility

Seed R and torch RNG streams for reproducible workflows.

- [`setSeed()`](https://wvview.org/geodl/reference/setSeed.md) : Set the
  random seed for R and torch

## Prediction and Accuracy Assessment

Generate spatial predictions from a trained model and assess accuracy
from rasters, dataloaders, or tabular reference/predicted values.

- [`predictSpatial()`](https://wvview.org/geodl/reference/predictSpatial.md)
  : Predict to spatial data
- [`assessDL()`](https://wvview.org/geodl/reference/assessDL.md) :
  Assess a model using a DataLoader
- [`assessRaster()`](https://wvview.org/geodl/reference/assessRaster.md)
  : Assess predictions using raster grids
- [`assessPnts()`](https://wvview.org/geodl/reference/assessPnts.md) :
  Assess predictions at point locations

## Training Diagnostics

- [`plotTrainingSchedule()`](https://wvview.org/geodl/reference/plotTrainingSchedule.md)
  : Plot learning rate and loss weight schedules
