# Count model parameters

Count the number of trainable and non-trainable parameters in a model.

## Usage

``` r
countParams(model, test_data)
```

## Arguments

- model:

  Instantiated model object as nn_module subclass as opposed to luz
  fitted object.

- test_data:

  Example tensor of the correct shape for the model being explored
  (mini-batch, channels, height, width). Must be on the same device as
  the model.

## Value

List object containing the total number of trainable
(`$total_trainable`) and non-trainable (`$total_non_trainable`)
parameters, a data frame of counts by layer (`$layer_params`), and the
shape of the input (`$input_size`) and output (`$output_size`) tensors.
Models that return a list of predictions (i.e., when using deep
supervision) are not supported.

## Details

Count the number of trainable and non-trainable (i.e., frozen)
parameters in an instantiated model subclassed from nn_module(). The
example data are passed through the model to determine the size of the
output.
