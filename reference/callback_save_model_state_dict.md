# Save the model state dictionary after each epoch

Save the model state dictionary to disk at the end of each epoch as a
.pt file. For use within luz training loop.

## Usage

``` r
callback_save_model_state_dict(save_dir = ".", prefix = "model_epoch")
```

## Arguments

- save_dir:

  Path to the directory in which to save state dictionary files. Default
  is ".", or the current working directory.

- prefix:

  Prefix for file name. Default is "model_epoch". The suffix is the
  epoch number.

## Value

No R object is returned. The state dictionary is saved to disk as a .pt
file.
