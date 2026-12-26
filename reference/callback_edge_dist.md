# Pass boundary distances to the loss

Pass distance-to-class-boundary grids to the unified focal loss during
luz training.

## Usage

``` r
callback_edge_dist(loss)
```

## Arguments

- loss:

  An instantiated `defineUnifiedFocalLoss` or `defineUnifiedFocalLossDS`
  object. Must be the same object passed as `loss` to
  [`luz::setup()`](https://mlverse.github.io/luz/reference/setup.html).

## Value

A luz callback object.

## Details

luz only provides the predictions and target to the loss function. When
`useEdgeDist = TRUE`, this callback is needed to make the `dist` element
of each batch available to `defineUnifiedFocalLoss` or
`defineUnifiedFocalLossDS`. It is applied to both training and
validation batches, so the training and validation datasets must both be
created using `defineSegDataSet` with `useEdgeDist = TRUE`.

## Examples

``` r
if (FALSE) { # \dontrun{
loss_fn <- defineUnifiedFocalLoss(nCls = 3, useEdgeDist = TRUE)

fitted <- model |>
  luz::setup(loss = loss_fn, optimizer = torch::optim_adamw) |>
  luz::fit(train_dl, epochs = 20, valid_data = val_dl,
            callbacks = list(callback_edge_dist(loss_fn)))
} # }
```
