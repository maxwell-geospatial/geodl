# Internal helper: collect parameters from one or more nn_module instances into a
# flat unnamed list of tensors, skipping NULL entries and modules with no params.
.collect_params <- function(...) {
  params <- list()
  for (mod in list(...)) {
    if (!is.null(mod)) {
      p <- unname(mod$parameters)
      if (length(p) > 0L) params <- c(params, p)
    }
  }
  params
}

#Squeeze and excitation module
seModule <- torch::nn_module(
  initialize = function(inChn, ratio = 8) {
    self$avg_pool <- torch::nn_adaptive_avg_pool2d(1)
    self$seMod <- torch::nn_sequential(
      torch::nn_linear(inChn, inChn %/% ratio, bias = FALSE),
      torch::nn_relu(inplace = TRUE),
      torch::nn_linear(inChn %/% ratio, inChn, bias = TRUE),
      torch::nn_sigmoid()
    )
  },

  forward = function(inputs) {
    b <- dim(inputs)[1]
    c1 <- dim(inputs)[2]
    x <- self$avg_pool(inputs)
    x <- x$view(c(b, -1))
    x <- self$seMod(x)
    x <- x$view(c(b, c1, 1, 1))
    x <- inputs * x
    return(x)
  }
)

#Conv block
simpleConvBlk <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        actFunc="relu",
                        negative_slope=0.01){

    self$conv3_3 <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      })
  },

  forward = function(x){
    x <- self$conv3_3(x)
    return(x)
  }
)


#Single 3x3 convolution block with a residual connection.
#Used for blocks (e.g. UNet3+'s per-node feature aggregation blocks) where
#inChn typically equals outChn; in that case the skip path is a parameter-free
#identity, and a 1x1 projection (via featReduce) is only added when the
#channel count changes.
simpleConvBlkR <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        actFunc="relu",
                        negative_slope=0.01){

    self$conv3_3 <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn)
    )

    self$skipPath <- if(inChn == outChn){
      torch::nn_identity()
    }else{
      featReduce(inChn=inChn,
                outChn=outChn,
                actFunc=actFunc,
                dobnAct=FALSE,
                negative_slope=negative_slope)
    }

    self$finalAct <- torch::nn_sequential(
    if(actFunc == "lrelu"){
      torch::nn_leaky_relu(inplace=TRUE,
                           negative_slope=negative_slope)
    }else if(actFunc == "swish"){
      torch::nn_silu(inplace=TRUE)
    }else if(actFunc == "gelu"){
      torch::nn_gelu()
    }else{
      torch::nn_relu(inplace=TRUE)
    })
  },

  forward = function(x){
    res <- self$conv3_3(x)
    skip <- self$skipPath(x)
    out <- res + skip
    return(self$finalAct(out))
  }
)



#Use 1x1 2D convolution to change the number of feature maps
featReduce <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        actFunc="relu",
                        dobnAct=TRUE,
                        negative_slope=0.01){

    self$dobnAct <- dobnAct

    self$conv1_1 <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(1,1),
                       stride=1,
                       padding=0)
      )

    if(dobnAct == TRUE){
      self$bnAct <- torch::nn_sequential(
        torch::nn_batch_norm2d(outChn),
        if(actFunc == "lrelu"){
          torch::nn_leaky_relu(inplace=TRUE,
                               negative_slope=negative_slope)
        }else if(actFunc == "swish"){
          torch::nn_silu(inplace=TRUE)
        }else if(actFunc == "gelu"){
          torch::nn_gelu()
        }else{
          torch::nn_relu(inplace=TRUE)
        }
      )
    }

},

  forward = function(x){
    xx <- self$conv1_1(x)

    if(self$dobnAct == TRUE){
     return(self$bnAct(xx))
    }else{
      return(xx)
    }
  }
)

#Use transpose convolution to upsample tensors in the decoder
upConvBlk <- torch::nn_module(
  initialize = function(inChn,
                         outChn,
                         actFunc="relu",
                         negative_slope=0.01){

    self$upConv <- torch::nn_sequential(
      torch::nn_conv_transpose2d(inChn,
                                 outChn,
                                 kernel_size=c(2,2),
                                 stride=2),
      torch::nn_batch_norm2d(outChn),
    if(actFunc == "lrelu"){
      torch::nn_leaky_relu(inplace=TRUE,
                           negative_slope=negative_slope)
    }else if(actFunc == "swish"){
      torch::nn_silu(inplace=TRUE)
    }else if(actFunc == "gelu"){
      torch::nn_gelu()
    }else{
      torch::nn_relu(inplace=TRUE)
    }
    )
  },

  forward = function(x){
    xx <- self$upConv(x)
    return(xx)
  }
)


#Used to created feature maps in the encoder and decoder
doubleConvBlk <- torch::nn_module(
  initialize = function(inChn,
                         outChn,
                         actFunc="relu",
                         negative_slope=0.01){

    self$dConv <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      }
      )
  },

  forward = function(x){
    xx <- self$dConv(x)
    return(xx)
  }
)


#Used to created feature maps in the encoder and decoder
#Includes residual connection
doubleConvBlkR <- torch::nn_module(
  initialize = function(inChn,
                         outChn,
                         actFunc="relu",
                         negative_slope=0.01){

    self$dConv <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn)
    )

    self$skipPath <- featReduce(inChn=inChn,
                                outChn=outChn,
                                actFunc=actFunc,
                                dobnAct=FALSE,
                                negative_slope = negative_slope)

    self$finalAct <- torch::nn_sequential(
    if(actFunc == "lrelu"){
      torch::nn_leaky_relu(inplace=TRUE,
                           negative_slope=negative_slope)
    }else if(actFunc == "swish"){
      torch::nn_silu(inplace=TRUE)
    }else if(actFunc == "gelu"){
      torch::nn_gelu()
    }else{
      torch::nn_relu(inplace=TRUE)
    })

  },

  forward = function(x){
    res <- self$dConv(x)
    skip <- self$skipPath(x)
    out = res + skip
    return(self$finalAct(out))
  }
)


#Used to create feature maps in the encoder and decoder.
#Same as doubleConvBlk, but the second 3x3 convolution is replaced with a
#depthwise separable convolution (depthwise 3x3 followed by a pointwise 1x1).
#The first convolution remains a standard 3x3 convolution.
dwsDoubleConv <- torch::nn_module(
  initialize = function(inChn,
                         outChn,
                         actFunc="relu",
                         negative_slope=0.01){

    self$dConv <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1,
                       groups=outChn),
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(1,1),
                       stride=1,
                       padding=0),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      }
      )
  },

  forward = function(x){
    xx <- self$dConv(x)
    return(xx)
  }
)


#Used to create feature maps in the encoder and decoder.
#Same as dwsDoubleConv, but with a residual connection (1x1 projection skip
#path added to the block output), mirroring doubleConvBlkR.
dwsDoubleConvR <- torch::nn_module(
  initialize = function(inChn,
                         outChn,
                         actFunc="relu",
                         negative_slope=0.01){

    self$dConv <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1,
                       groups=outChn),
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(1,1),
                       stride=1,
                       padding=0),
      torch::nn_batch_norm2d(outChn)
      )

    self$skipPath <- featReduce(inChn=inChn,
                                outChn=outChn,
                                actFunc=actFunc,
                                dobnAct=FALSE,
                                negative_slope = negative_slope)

    self$finalAct <- torch::nn_sequential(
    if(actFunc == "lrelu"){
      torch::nn_leaky_relu(inplace=TRUE,
                           negative_slope=negative_slope)
    }else if(actFunc == "swish"){
      torch::nn_silu(inplace=TRUE)
    }else if(actFunc == "gelu"){
      torch::nn_gelu()
    }else{
      torch::nn_relu(inplace=TRUE)
    })

  },

  forward = function(x){
    res <- self$dConv(x)
    skip <- self$skipPath(x)
    out = res + skip
    return(self$finalAct(out))
  }
)


# Internal LayerNorm wrapper for (N, C, H, W) tensors.
# Permutes to channels-last, normalises over the channel dim, permutes back.
# This matches the ConvNeXt paper's "channels_first" LayerNorm convention.
layerNorm2d <- torch::nn_module(
  initialize = function(numChn, eps = 1e-6) {
    self$norm <- torch::nn_layer_norm(numChn, eps = eps)
  },
  forward = function(x) {
    x <- x$permute(c(1L, 3L, 4L, 2L))   # (N,C,H,W) -> (N,H,W,C)
    x <- self$norm(x)
    x <- x$permute(c(1L, 4L, 2L, 3L))   # (N,H,W,C) -> (N,C,H,W)
    return(x)
  }
)

# Single ConvNeXt block at a fixed channel count.
# Depthwise 7x7 -> LayerNorm -> 1x1 expand -> GELU -> 1x1 project + residual.
convNeXtBlk <- torch::nn_module(
  initialize = function(numChn, expRatio = 4L) {
    hidChn       <- numChn * expRatio
    self$dwConv  <- torch::nn_conv2d(numChn, numChn,  kernel_size = 7L,
                                     padding = 3L, groups = numChn, bias = TRUE)
    self$norm    <- layerNorm2d(numChn)
    self$expand  <- torch::nn_conv2d(numChn, hidChn,  kernel_size = 1L, bias = TRUE)
    self$act     <- torch::nn_gelu()
    self$project <- torch::nn_conv2d(hidChn, numChn,  kernel_size = 1L, bias = TRUE)
  },
  forward = function(x) {
    res <- x
    x   <- self$dwConv(x)
    x   <- self$norm(x)
    x   <- self$expand(x)
    x   <- self$act(x)
    x   <- self$project(x)
    return(x + res)
  }
)

# Double ConvNeXt block: channel-adapting first block followed by a refining second block.
#
# Block 1 maps inChn -> outChn:
#   depthwise 7x7 at inChn -> LayerNorm -> 1x1 expand (outChn*expRatio) ->
#   GELU -> 1x1 project to outChn, with a 1x1 residual skip from inChn -> outChn.
#
# Block 2 refines at outChn -> outChn using a standard convNeXtBlk residual.
#
# GELU is used throughout as per the original ConvNeXt design; actFunc is not
# exposed since activation choice is intrinsic to the ConvNeXt formulation.
# expRatio controls the hidden-channel multiplier in the inverted-bottleneck
# MLP (default 4, matching the original paper).
doubleConvBlkCNX <- torch::nn_module(
  initialize = function(inChn, outChn, expRatio = 4L) {
    hidChn        <- outChn * expRatio

    # Block 1 — handles channel transition inChn -> outChn
    self$dw1      <- torch::nn_conv2d(inChn,  inChn,  kernel_size = 7L,
                                      padding = 3L, groups = inChn, bias = TRUE)
    self$norm1    <- layerNorm2d(inChn)
    self$expand1  <- torch::nn_conv2d(inChn,  hidChn, kernel_size = 1L, bias = TRUE)
    self$act1     <- torch::nn_gelu()
    self$project1 <- torch::nn_conv2d(hidChn, outChn, kernel_size = 1L, bias = TRUE)
    self$skip1    <- torch::nn_conv2d(inChn,  outChn, kernel_size = 1L, bias = FALSE)

    # Block 2 — refines at outChn -> outChn
    self$blk2     <- convNeXtBlk(outChn, expRatio = expRatio)
  },
  forward = function(x) {
    # Block 1
    res <- self$skip1(x)
    x   <- self$dw1(x)
    x   <- self$norm1(x)
    x   <- self$expand1(x)
    x   <- self$act1(x)
    x   <- self$project1(x)
    x   <- x + res

    # Block 2
    x <- self$blk2(x)

    return(x)
  }
)


#Upsample with blinear interpolation
upSamp <- torch::nn_module(
  initialize = function(scale_factor,
                        mode = "bilinear",
                        align_corners = FALSE) {
    self$scale_factor = scale_factor
    self$mode = mode
    self$align_corners = align_corners
  },

  forward = function(x) {
    x <- torch::nnf_interpolate(x,
                           scale_factor = self$scale_factor,
                           mode = self$mode,
                           align_corners = self$align_corners)
    return(x)
  }
)

#Define bottleneck component
interpUp <- torch::nn_module(
  classname = "interpUp",
  initialize = function(sFactor = 2){

    self$sFactor <- sFactor
  },

  forward = function(x){
    xUp <-  torch::nnf_interpolate(x, scale_factor = self$sFactor, mode = "bilinear", align_corners = TRUE)
    return(xUp)
  }
)

#Attention mechanism
attnBlk <- torch::nn_module(
  #Ahttps://github.com/LeeJunHyun/Image_Segmentation/blob/master/network.py
  #https://www.youtube.com/watch?v=KOF38xAvo8I
  initialize = function(xChn, gChn) {

    self$W_gate <- torch::nn_sequential(
      torch::nn_conv2d(gChn, xChn ,
                       kernel_size = c(1,1),
                       stride = 1,
                       padding = 0,
                       bias = TRUE),
      torch::nn_batch_norm2d(xChn)
    )

    self$W_x <- torch::nn_sequential(
      torch::nn_conv2d(xChn,
                       xChn,
                       kernel_size = c(1,1),
                       stride = 2,
                       padding = 0,
                       bias = TRUE),
      torch::nn_batch_norm2d(xChn)
    )

    self$psi <- torch::nn_sequential(
      torch::nn_conv2d(xChn,
                       1,
                       kernel_size = c(1,1),
                       stride = 1,
                       padding = 0,
                       bias = TRUE),
      torch::nn_batch_norm2d(1),
      torch::nn_sigmoid(),
      upSamp(scale_factor=2,
             mode="bilinear",
             align_corners = FALSE)
    )
  },

  forward = function(scIn, gateIn){
    g1 <- self$W_gate(gateIn)
    x1 <- self$W_x(scIn)
    psi <- torch::nnf_relu(g1 + x1, inplace=FALSE)
    psi <- self$psi(psi)
    out <- scIn * psi
    return(out)
  }
)

#Channel attention component of CBAM
#Pools spatially with avg-pool and max-pool, passes both through a shared MLP, then gates the input channel-wise
cBAMChannelAttn <- torch::nn_module(
  initialize = function(inChn, ratio = 8) {
    self$avg_pool <- torch::nn_adaptive_avg_pool2d(1)
    self$max_pool <- torch::nn_adaptive_max_pool2d(1)
    self$mlp <- torch::nn_sequential(
      torch::nn_linear(inChn, inChn %/% ratio, bias = FALSE),
      torch::nn_relu(inplace = TRUE),
      torch::nn_linear(inChn %/% ratio, inChn, bias = FALSE)
    )
    self$sigmoid <- torch::nn_sigmoid()
  },
  forward = function(x) {
    b  <- dim(x)[1]
    c1 <- dim(x)[2]
    avg   <- self$avg_pool(x)$view(c(b, c1))
    mx    <- self$max_pool(x)$view(c(b, c1))
    scale <- self$sigmoid(self$mlp(avg) + self$mlp(mx))$view(c(b, c1, 1L, 1L))
    return(x * scale)
  }
)

#Spatial attention component of CBAM
#Pools channel-wise with avg and max, concatenates, applies a conv+sigmoid, then gates the input spatially
cBAMSpatialAttn <- torch::nn_module(
  initialize = function(kernelSize = 7) {
    padding <- kernelSize %/% 2L
    self$conv <- torch::nn_sequential(
      torch::nn_conv2d(2L, 1L,
                       kernel_size = c(kernelSize, kernelSize),
                       stride      = 1L,
                       padding     = padding,
                       bias        = FALSE),
      torch::nn_batch_norm2d(1L),
      torch::nn_sigmoid()
    )
  },
  forward = function(x) {
    avg_map <- torch::torch_mean(x, dim = 2L, keepdim = TRUE)
    max_map <- torch::torch_amax(x, dim = 2L, keepdim = TRUE)
    cat_map <- torch::torch_cat(list(avg_map, max_map), dim = 2L)
    return(x * self$conv(cat_map))
  }
)

#Full CBAM block: channel attention followed by spatial attention
cbamBlk <- torch::nn_module(
  initialize = function(inChn, ratio = 8, kernelSize = 7) {
    self$chanAttn <- cBAMChannelAttn(inChn = inChn, ratio = ratio)
    self$spatAttn <- cBAMSpatialAttn(kernelSize = kernelSize)
  },
  forward = function(x) {
    x <- self$chanAttn(x)
    x <- self$spatAttn(x)
    return(x)
  }
)

#Classification head
classifierBlk <- torch::nn_module(
  initialize = function(inChn, nCls){
    self$classifier <- torch::nn_conv2d(inChn,
                                     nCls,
                                     kernel_size=c(1,1),
                                     stride=1,
                                     padding=0)
  },

  forward = function(x){
    xx <- self$classifier(x)

    return(xx)
  }
)

#Define bottleneck component
bottleneck <- torch::nn_module(
  initialize = function(inChn,
                         outChn = 256,
                         actFunc = "relu",
                         negative_slope = 0.01){

      self$btnk <- doubleConvBlk(inChn=inChn,
                                 outChn=outChn,
                                 actFunc=actFunc,
                                 negative_slope=negative_slope)
  },

  forward = function(x){
    xb <- self$btnk(x)
    return(xb)
  }
)

#Define bottleneck component
#includes residual connections
bottleneckR <- torch::nn_module(
  initialize = function(inChn,
                         outChn = 256,
                         actFunc = "relu",
                         negative_slope = 0.01){

    self$btnk <- doubleConvBlkR(inChn=inChn,
                               outChn=outChn,
                               actFunc=actFunc,
                               negative_slope=negative_slope)
  },

  forward = function(x){
    x <- self$btnk(x)
    return(x)
  }
)

#Atrous Spatial Pyramid Pooling (ASPP) for use in bottleneck
asppComp <- torch::nn_module(
  classname = "AsppComp",
  initialize = function(inChn,
                        outChn,
                        kernel_size,
                        stride,
                        padding,
                        dilation,
                        actFunc       = "relu",
                        negative_slope = 0.01) {

    self$aspp <- torch::nn_sequential(
      torch::nn_conv2d(
        in_channels = inChn,
        out_channels = outChn,
        kernel_size  = kernel_size,
        stride       = stride,
        padding      = padding,
        dilation     = dilation
      ),
      torch::nn_batch_norm2d(outChn),
      if (actFunc == "lrelu") {
        torch::nn_leaky_relu(inplace = TRUE,
                             negative_slope = negative_slope)
      } else if (actFunc == "swish") {
        torch::nn_silu(inplace = TRUE)
      } else if (actFunc == "gelu") {
        torch::nn_gelu()
      } else {
        torch::nn_relu(inplace = TRUE)
      }
    )
  },

  forward = function(x) {
    self$aspp(x)
  }
)

#Global average pooling
global_avg_pool2d <- torch::nn_module(
  classname = "GlobalAvgPool2d",
  initialize = function() {
    # No parameters needed
  },
  forward = function(x) {
    # x shape: (N, C, H, W)
    out <- torch::nnf_adaptive_avg_pool2d(x, output_size = c(1, 1))
    hw  <- dim(x)[3]
    # out shape: (N, C, 1, 1)
    out = torch::nnf_interpolate(out, size=c(hw,hw), mode="bilinear", align_corners=FALSE)
    return(out)
  }
)

#Combine ASPP components to create ASPP module
asppBlk <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        dilChn=c(256,256,256,256),
                        dilRates=c(6,12,18),
                        actFunc="relu",
                        negative_slope=0.01){

    self$a1 <- featReduce(inChn=inChn,
                          outChn=dilChn[1],
                          actFunc=actFunc,
                          negative_slope=negative_slope)

    self$a2 <-asppComp(inChn=inChn,
                       outChn=dilChn[2],
                       kernel_size=c(3,3),
                       stride=1,
                       padding = dilRates[1],
                       dilation = dilRates[1],
                       actFunc=actFunc,
                       negative_slope=negative_slope)

    self$a3 <-asppComp(inChn=inChn,
                       outChn=dilChn[3],
                       kernel_size=c(3,3),
                       stride=1,
                       padding = dilRates[2],
                       dilation = dilRates[2],
                       actFunc=actFunc,
                       negative_slope=negative_slope)

    self$a4 <-asppComp(inChn=inChn,
                       outChn=dilChn[4],
                       kernel_size=c(3,3),
                       stride=1,
                       padding = dilRates[3],
                       dilation = dilRates[3],
                       actFunc=actFunc,
                       negative_slope=negative_slope)

    self$a5 <-global_avg_pool2d()

    self$conv1_1 <- featReduce(dilChn[1]+dilChn[2]+dilChn[3]+dilChn[4]+inChn,
                               outChn=outChn,
                               actFunc=actFunc,
                               dobnAct=TRUE,
                               negative_slope=negative_slope)
  },

  forward = function(x){
    x1 <- self$a1(x)
    x2 <- self$a2(x)
    x3 <- self$a3(x)
    x4 <- self$a4(x)
    x5 <- self$a5(x)
    xx <- torch::torch_cat(list(x1,x2,x3,x4,x5), dim=2)
    xx <- self$conv1_1(xx)

    return(xx)

  }
)


#Combine ASPP components to create ASPP module
asppBlkR <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        dilChn=c(256,256,256,256),
                        dilRates=c(6,12,18),
                        actFunc="relu",
                        negative_slope=0.01){

    self$a1 <- featReduce(inChn=inChn,
                          outChn=dilChn[1],
                          actFunc=actFunc,
                          negative_slope=negative_slope)

    self$a2 <-asppComp(inChn=inChn,
                       outChn=dilChn[2],
                       kernel_size=c(3,3),
                       stride=1,
                       padding = dilRates[1],
                       dilation = dilRates[1],
                       actFunc=actFunc,
                       negative_slope=negative_slope)

    self$a3 <-asppComp(inChn=inChn,
                       outChn=dilChn[3],
                       kernel_size=c(3,3),
                       stride=1,
                       padding = dilRates[2],
                       dilation = dilRates[2],
                       actFunc=actFunc,
                       negative_slope=negative_slope)

    self$a4 <-asppComp(inChn=inChn,
                       outChn=dilChn[4],
                       kernel_size=c(3,3),
                       stride=1,
                       padding = dilRates[3],
                       dilation = dilRates[3],
                       actFunc=actFunc,
                       negative_slope=negative_slope)

    self$a5 <- global_avg_pool2d()

    self$conv1_1 <- featReduce(dilChn[1]+dilChn[2]+dilChn[3]+dilChn[4]+inChn,
                               outChn=outChn,
                               actFunc=actFunc,
                               negative_slope=negative_slope)

    self$skipPath <- featReduce(inChn=inChn,
                                outChn=outChn,
                                actFunc=actFunc,
                                dobnAct=FALSE,
                                negative_slope = negative_slope)

    self$finalAct <- torch::nn_sequential(
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      })


  },

  forward = function(x){
    x1 <- self$a1(x)
    x2 <- self$a2(x)
    x3 <- self$a3(x)
    x4 <- self$a4(x)
    x5 <- self$a5(x)
    xx <- torch::torch_cat(list(x1,x2,x3,x4,x5), dim=2)
    xx <- self$conv1_1(xx)

    xSC <- self$skipPath(x)

    xx <- xx+xSC

    return(self$finalAct(xx))
  }
)

# Block with 4 convolutions
quadConvBlkR <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        actFunc="relu",
                        doRes = FALSE,
                        negative_slope=0.01){

    self$inChn <- inChn
    self$outChn <- outChn
    self$actFunc <- actFunc
    self$doRes <- doRes
    self$negative_slope <- negative_slope

    self$qConv <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      },
      torch::nn_conv2d(outChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=1,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      }
    )

    if(self$doRes == TRUE){
      self$skipPath <- featReduce(inChn=inChn,
                                  outChn=outChn,
                                  actFunc=actFunc,
                                  dobnAct=FALSE,
                                  negative_slope = negative_slope)

      self$finalAct <- torch::nn_sequential(
        if(actFunc == "lrelu"){
          torch::nn_leaky_relu(inplace=TRUE,
                               negative_slope=negative_slope)
        }else if(actFunc == "swish"){
          torch::nn_silu(inplace=TRUE)
        }else if(actFunc == "gelu"){
          torch::nn_gelu()
        }else{
          torch::nn_relu(inplace=TRUE)
        })
    }

  },

  forward = function(x){

    if(self$doRes == TRUE){
      res <- self$qConv(x)
      skip <- self$skipPath(x)
      out <- res + skip
      return(self$finalAct(out))
    }else{
      x <- self$qConv(x)
      return(self$finalAct(x))
    }
  }
)


upSampConv <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        scale_factor,
                        mode = "bilinear",
                        align_corners = FALSE,
                        actFunc="relu",
                        negative_slope=0.01) {
    self$scale_factor = scale_factor
    self$mode = mode
    self$align_corners = align_corners
    self$actFunc = actFunc
    self$negative_slope = negative_slope

    self$Conv1_1 <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(1,1),
                       stride=1,
                       padding=0),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      })
  },

  forward = function(x) {
    x <- torch::nnf_interpolate(x,
                                scale_factor = self$scale_factor,
                                mode = self$mode,
                                align_corners = self$align_corners)
    x <- self$Conv1_1(x)
    return(x)
  }
)


dwnSampConv <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        strd,
                        actFunc="relu",
                        negative_slope=0.01) {
    self$inChn = inChn
    self$outChn = outChn
    self$strd = strd
    self$actFunc = actFunc
    self$negative_slope = negative_slope

    self$strideConv <- torch::nn_sequential(
      torch::nn_conv2d(inChn,
                       outChn,
                       kernel_size=c(3,3),
                       stride=strd,
                       padding=1),
      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      })
  },

  forward = function(x) {
    x <- self$strideConv(x)
    return(x)
  }
)

#Use transpose convolution to upsample tensors in the decoder
upConvBlkDWS <- torch::nn_module(
  initialize = function(inChn,
                        outChn,
                        actFunc="relu",
                        negative_slope=0.01){

    self$upConv <- torch::nn_sequential(
      torch::nn_conv_transpose2d(inChn,
                                 outChn,
                                 kernel_size=c(2,2),
                                 groups=inChn,
                                 stride=2),

      self$pointwise <- torch::nn_conv2d(
        in_channels = outChn,
        out_channels = outChn,
        kernel_size = 1,
        bias = TRUE
      ),

      torch::nn_batch_norm2d(outChn),
      if(actFunc == "lrelu"){
        torch::nn_leaky_relu(inplace=TRUE,
                             negative_slope=negative_slope)
      }else if(actFunc == "swish"){
        torch::nn_silu(inplace=TRUE)
      }else if(actFunc == "gelu"){
        torch::nn_gelu()
      }else{
        torch::nn_relu(inplace=TRUE)
      }
    )
  },

  forward = function(x){
    xx <- self$upConv(x)
    return(xx)
  }
)

dwsSEMS <- torch::nn_module(
  "DepthwiseSeparableSEMS",

  initialize = function(inFMs,
                        outFMs,
                        kPerFM=1,
                        rRatio=8,
                        negative_slope=0.01) {

    self$inFMs <- inFMs
    self$outFMs <- outFMs
    self$kPerFM <- kPerFM
    self$rRatio <- rRatio
    self$negative_slope <- negative_slope


    self$cnn1 <- torch::nn_conv2d(
      in_channels = inFMs,
      out_channels = outFMs,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      bias = TRUE
    )

    self$dws3 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      groups = outFMs,
      bias = TRUE
    )

    self$dws5 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 5,
      stride = 1,
      padding = 2,
      groups = outFMs,
      bias = TRUE
    )

    self$dws7 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 7,
      stride = 1,
      padding = 3,
      groups = outFMs,
      bias = TRUE
    )

    self$dws9 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 9,
      stride = 1,
      padding = 4,
      groups = outFMs,
      bias = TRUE
    )

    self$dwsD2 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 2,
      dilation=2,
      groups = outFMs,
      bias = TRUE
    )

    self$dwsD3 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 3,
      dilation=3,
      groups = outFMs,
      bias = TRUE
    )

    self$dwsD4 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 5,
      stride = 1,
      padding = 4,
      dilation=2,
      groups = outFMs,
      bias = TRUE
    )

    self$pointwise <- torch::nn_conv2d(
      in_channels = outFMs * kPerFM * 7,
      out_channels = outFMs,
      kernel_size = 1,
      bias = TRUE
    )

    self$batchnorm <- torch::nn_batch_norm2d(num_features = outFMs)

    self$activation <- torch::nn_leaky_relu(negative_slope = negative_slope,
                                            inplace = TRUE)

    # Squeeze-and-Excitation Module
    self$se_pool <- torch::nn_adaptive_avg_pool2d(output_size = 1)

    self$se_fc1 <- torch::nn_linear(outFMs, outFMs %/% rRatio, bias = FALSE)
    self$se_relu <- torch::nn_relu(inplace = TRUE)

    self$se_fc2 <- torch::nn_linear(outFMs %/% rRatio, outFMs, bias = FALSE)
    self$se_sigmoid <- torch::nn_sigmoid()
  },

  forward = function(x) {
    x <- self$cnn1(x)
    xDWS3 <- self$dws3(x)
    xDWS5 <- self$dws5(x)
    xDWS7 <- self$dws7(x)
    xDWS9 <- self$dws9(x)
    xDWSD2 <- self$dwsD2(x)
    xDWSD3 <- self$dwsD3(x)
    xDWSD4 <- self$dwsD4(x)

    x <- torch_cat(list(xDWS3,
                        xDWS5,
                        xDWS7,
                        xDWS9,
                        xDWSD2,
                        xDWSD3,
                        xDWSD4),
                   dim = 2)

    x <- self$pointwise(x)
    x <- self$batchnorm(x)
    x <- self$activation(x)

    # Squeeze-and-Excitation
    se <- self$se_pool(x)$view(c(x$size(1), -1))  # Global Avg Pool
    se <- self$se_fc1(se)
    se <- self$se_relu(se)
    se <- self$se_fc2(se)
    se <- self$se_sigmoid(se)$view(c(x$size(1), x$size(2), 1, 1))  # Reshape for channel-wise scaling

    x <- x * se  # Scale input feature maps
    return(x)
  }
)


dwsMS <- torch::nn_module(
  "DepthwiseSeparableMS",

  initialize = function(inFMs,
                        outFMs,
                        kPerFM=1,
                        negative_slope=0.01) {

    self$inFMs <- inFMs
    self$outFMs <- outFMs
    self$kPerFM <- kPerFM
    self$negative_slope <- negative_slope


    self$cnn1 <- torch::nn_conv2d(
      in_channels = inFMs,
      out_channels = outFMs,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      bias = TRUE
    )

    self$dws3 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      groups = outFMs,
      bias = TRUE
    )

    self$dws5 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 5,
      stride = 1,
      padding = 2,
      groups = outFMs,
      bias = TRUE
    )

    self$dws7 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 7,
      stride = 1,
      padding = 3,
      groups = outFMs,
      bias = TRUE
    )

    self$dws9 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 9,
      stride = 1,
      padding = 4,
      groups = outFMs,
      bias = TRUE
    )

    self$dwsD2 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 2,
      dilation=2,
      groups = outFMs,
      bias = TRUE
    )

    self$dwsD3 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 3,
      dilation=3,
      groups = outFMs,
      bias = TRUE
    )

    self$dwsD4 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 5,
      stride = 1,
      padding = 4,
      dilation=2,
      groups = outFMs,
      bias = TRUE
    )

    self$pointwise <- torch::nn_conv2d(
      in_channels = outFMs * kPerFM * 7,
      out_channels = outFMs,
      kernel_size = 1,
      bias = TRUE
    )

    self$batchnorm <- torch::nn_batch_norm2d(num_features = outFMs)

    self$activation <- torch::nn_leaky_relu(negative_slope = negative_slope,
                                            inplace = TRUE)
  },

  forward = function(x) {
    x <- self$cnn1(x)
    xDWS3 <- self$dws3(x)
    xDWS5 <- self$dws5(x)
    xDWS7 <- self$dws7(x)
    xDWS9 <- self$dws9(x)
    xDWSD2 <- self$dwsD2(x)
    xDWSD3 <- self$dwsD3(x)
    xDWSD4 <- self$dwsD4(x)

    x <- torch_cat(list(xDWS3,
                        xDWS5,
                        xDWS7,
                        xDWS9,
                        xDWSD2,
                        xDWSD3,
                        xDWSD4),
                   dim = 2)

    x <- self$pointwise(x)
    x <- self$batchnorm(x)
    x <- self$activation(x)

    return(x)
  }
)



dwsSE <- torch::nn_module(
  "DepthwiseSeparableSE",

  initialize = function(inFMs,
                        outFMs,
                        kPerFM=1,
                        rRatio=8,
                        negative_slope=0.01) {

    self$inFMs <- inFMs
    self$outFMs <- outFMs
    self$kPerFM <- kPerFM
    self$rRatio <- rRatio
    self$negative_slope <- negative_slope

    self$cnn1 <- torch::nn_conv2d(
      in_channels = inFMs,
      out_channels = outFMs,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      bias = TRUE
    )

    self$dws3 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      groups = outFMs,
      bias = TRUE
    )


    self$pointwise <- torch::nn_conv2d(
      in_channels = outFMs * kPerFM,
      out_channels = outFMs,
      kernel_size = 1,
      bias = TRUE
    )

    self$batchnorm <- torch::nn_batch_norm2d(num_features = outFMs)

    self$activation <- torch::nn_leaky_relu(negative_slope = negative_slope,
                                            inplace = TRUE)

    # Squeeze-and-Excitation Module
    self$se_pool <- torch::nn_adaptive_avg_pool2d(output_size = 1)

    self$se_fc1 <- torch::nn_linear(outFMs, outFMs %/% rRatio, bias = FALSE)
    self$se_relu <- torch::nn_relu(inplace = TRUE)

    self$se_fc2 <- torch::nn_linear(outFMs %/% rRatio, outFMs, bias = FALSE)
    self$se_sigmoid <- torch::nn_sigmoid()
  },

  forward = function(x) {
    x <- self$cnn1(x)
    x <- self$batchnorm(x)
    x <- self$activation(x)
    x <- self$dws3(x)
    x <- self$pointwise(x)
    x <- self$batchnorm(x)
    x <- self$activation(x)

    # Squeeze-and-Excitation
    se <- self$se_pool(x)$view(c(x$size(1), -1))  # Global Avg Pool
    se <- self$se_fc1(se)
    se <- self$se_relu(se)
    se <- self$se_fc2(se)
    se <- self$se_sigmoid(se)$view(c(x$size(1), x$size(2), 1, 1))  # Reshape for channel-wise scaling

    x <- x * se  # Scale input feature maps
    return(x)
  }
)


dws <- torch::nn_module(
  "DepthwiseSeparable",

  initialize = function(inFMs,
                        outFMs,
                        kPerFM=1,
                        negative_slope=0.01) {

    self$inFMs <- inFMs
    self$outFMs <- outFMs
    self$kPerFM <- kPerFM
    self$negative_slope <- negative_slope

    self$cnn1 <- torch::nn_conv2d(
      in_channels = inFMs,
      out_channels = outFMs,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      bias = TRUE
    )

    self$dws3 <- torch::nn_conv2d(
      in_channels = outFMs,
      out_channels = outFMs * kPerFM,
      kernel_size = 3,
      stride = 1,
      padding = 1,
      groups = outFMs,
      bias = TRUE
    )


    self$pointwise <- torch::nn_conv2d(
      in_channels = outFMs * kPerFM,
      out_channels = outFMs,
      kernel_size = 1,
      bias = TRUE
    )

    self$batchnorm <- torch::nn_batch_norm2d(num_features = outFMs)

    self$activation <- torch::nn_leaky_relu(negative_slope = negative_slope,
                                            inplace = TRUE)
  },

  forward = function(x) {
    x <- self$cnn1(x)
    x <- self$batchnorm(x)
    x <- self$activation(x)
    x <- self$dws3(x)
    x <- self$pointwise(x)
    x <- self$batchnorm(x)
    x <- self$activation(x)

    return(x)
  }
)




#' Define a UNet model
#'
#' Define a UNet architecture for geospatial semantic segmentation.
#'
#' Define a UNet architecture with 4 blocks in the encoder, a bottleneck
#' block, and 4 blocks in the decoder. UNet can accept a variable number of input
#' channels, and the user can define the number of feature maps produced in each
#' encoder and decoder block and the bottleneck.
#'
#' Each encoder block, each decoder block, and the bottleneck can independently
#' use one of several block implementations via \code{encBlocks}, \code{decBlocks},
#' and \code{btnBlock}:
#' \itemize{
#'   \item \code{"double"} - the standard double 3x3 convolution block (default
#'         everywhere). Becomes a residual double convolution block when
#'         \code{useRes = TRUE}.
#'   \item \code{"dws"} - a double convolution block whose second 3x3 convolution
#'         is replaced with a depthwise separable convolution (\code{dwsDoubleConv}).
#'         Becomes a residual variant (\code{dwsDoubleConvR}) when \code{useRes = TRUE}.
#'   \item \code{"convnext"} - a ConvNeXt-style block (depthwise 7x7, LayerNorm,
#'         1x1 inverted-bottleneck expansion, GELU, 1x1 projection, residual;
#'         \code{doubleConvBlkCNX}). Always residual and always GELU, so
#'         \code{useRes} and \code{actFunc} do not affect these blocks.
#'   \item \code{"aspp"} - (\code{btnBlock} only) a modified atrous spatial
#'         pyramid pooling module for multi-scale context.
#' }
#'
#' Users can also choose to (1) replace all ReLU activation functions with leaky
#' ReLU, swish, or GELU in the non-ConvNeXt blocks, (2) implement attention gates
#' along the skip connections (\code{useAttn}), (3) implement squeeze-and-excitation
#' modules within the encoder (\code{useSE}), (4) apply Convolutional Block
#' Attention Modules (CBAM) to the skip connections (\code{useCBAM}), (5) add
#' residual connections within the "double" blocks and ASPP bottleneck
#' (\code{useRes}), and/or (6) implement deep supervision using predictions
#' generated at each stage in the decoder (\code{useDS}). Because CBAM already
#' performs both channel and spatial recalibration, setting \code{useCBAM = TRUE}
#' forces \code{useSE} and \code{useAttn} to FALSE.
#'
#' The model instance has the following methods:
#' \itemize{
#'   \item \code{load_weights(path, encoderOnly = FALSE, freezeEncoder = FALSE)} loads a saved state dictionary (e.g.,
#'         a file written by \code{\link{callback_save_model_state_dict}}) into the full model or only the encoder.
#'   \item \code{freeze_encoder(freeze = TRUE)} freezes or unfreezes the encoder.
#'   \item \code{get_param_groups(stageLRs)} returns optimizer parameter groups with a learning rate for each stage.
#' }
#'
#' @param inChn Number of channels, bands, or predictor variables in the input
#' image or raster data. Default is 3.
#' @param nCls Number of classes being differentiated. For a binary classification,
#' this can be either 1 or 2. If 2, the problem is treated as a multiclass problem,
#' and a multiclass loss metric should be used. Default is 3.
#' @param actFunc Defines activation function to use throughout the network for the
#' non-ConvNeXt blocks. "relu" = rectified linear unit (ReLU); "lrelu" = leaky ReLU;
#' "swish" = swish; "gelu" = GELU. Default is "relu".
#' @param encBlocks Block implementation for the four encoder blocks. Either a
#' single value applied to all four blocks or a length-4 character vector, with
#' entries "double", "dws", or "convnext". Default is "double".
#' @param btnBlock Block implementation for the bottleneck: "double", "dws",
#' "convnext", or "aspp". Default is "double".
#' @param decBlocks Block implementation for the four decoder blocks. Either a
#' single value applied to all four blocks or a length-4 character vector, with
#' entries "double", "dws", or "convnext". Default is "double".
#' @param useAttn TRUE or FALSE. Whether to add attention gates along the skip connections.
#' Default is FALSE or no attention gates are added. Ignored (forced FALSE) when
#' \code{useCBAM = TRUE}.
#' @param useSE TRUE or FALSE. Whether or not to include squeeze and excitation modules in
#' the encoder. Default is FALSE or no squeeze and excitation modules are used. Ignored
#' (forced FALSE) when \code{useCBAM = TRUE}.
#' @param useCBAM TRUE or FALSE. Whether to apply a Convolutional Block Attention
#' Module (CBAM) to each encoder skip connection before it is concatenated with the
#' upsampled decoder features. When TRUE, \code{useSE} and \code{useAttn} are forced
#' to FALSE. Default is FALSE.
#' @param useRes TRUE or FALSE. Whether to include residual connections in the "double"
#' and "dws" encoder, decoder, and bottleneck blocks and in the ASPP bottleneck. Has no
#' effect on "convnext" blocks (always residual). Default is FALSE or no residual
#' connections are included.
#' @param useASPP Deprecated. Use \code{btnBlock = "aspp"} instead. If TRUE and
#' \code{btnBlock} is left at its default, the bottleneck is set to "aspp". Default is FALSE.
#' @param useDS TRUE or FALSE. Whether or not to use deep supervision. If TRUE, four predictions are
#' made, one at each decoder block resolution, and the predictions are returned as a list object
#' containing the 4 predictions. If FALSE, only the final prediction at the original resolution is
#' returned. Default is FALSE or deep supervision is not implemented.
#' @param enChn Vector of 4 integers defining the number of output
#' feature maps for each of the four encoder blocks. Default is 16, 32, 64, and 128.
#' @param dcChn Vector of 4 integers defining the number of output feature
#' maps for each of the 4 decoder blocks. Default is 128, 64, 32, and 16.
#' @param btnChn Number of output feature maps from the bottleneck block. Default
#' is 256.
#' @param dilRates Vector of 3 values specifying the dilation rates used in the ASPP module.
#' Default is 6, 12, and 18.
#' @param dilChn Vector of 4 values specifying the number of channels to produce at each dilation
#' rate within the ASPP module. Default is 256 for each dilation rate.
#' @param negative_slope If actFunc = "lrelu", specifies the negative slope term
#' to use. Default is 0.01.
#' @param seRatio Ratio to use in the squeeze and excitation modules. The default is 8.
#' @param cbamRatio Channel reduction ratio used in the CBAM channel attention MLP.
#' Default is 8.
#' @param cbamKernelSize Kernel size for the CBAM spatial attention convolution. Must
#' be odd. Default is 7.
#' @param expRatio Inverted-bottleneck expansion ratio for "convnext" blocks. Default is 4.
#' @param stageLRs Optional numeric vector of length 9 specifying a base learning
#' rate for each stage of the network: encoder stages e1, e2, e3, e4 (each paired
#' with its squeeze-and-excitation or CBAM module when enabled), the bottleneck,
#' and decoder stages d1, d2, d3, d4 (in that order). When provided, call
#' \code{model$get_param_groups()} to obtain a list of optimizer parameter
#' groups with per-stage learning rates. Default is NULL (single learning rate).
#' @return UNet model instance as torch nn_module.
#' @export
defineUNet <- torch::nn_module(
  "UNet",
  initialize  = function(inChn = 3,
                          nCls = 3,
                          actFunc = "relu",
                          encBlocks = "double",
                          btnBlock = "double",
                          decBlocks = "double",
                          useAttn = FALSE,
                          useSE = FALSE,
                          useCBAM = FALSE,
                          useRes = FALSE,
                          useASPP = FALSE,
                          useDS = FALSE,
                          enChn = c(16,32,64,128),
                          dcChn = c(128,64,32,16),
                          btnChn = 256,
                          dilRates=c(6,12,18),
                          dilChn=c(256,256,256,256),
                          negative_slope = 0.01,
                          seRatio=8,
                          cbamRatio=8,
                          cbamKernelSize=7,
                          expRatio=4,
                          stageLRs = NULL){

    # ---- normalise block-type selectors ----
    validBlk <- c("double", "dws", "convnext")
    normBlocks <- function(spec, nm){
      spec <- as.character(spec)
      if(length(spec) == 1L) spec <- rep(spec, 4L)
      if(length(spec) != 4L){
        stop("defineUNet: '", nm, "' must be length 1 or 4.")
      }
      bad <- setdiff(spec, validBlk)
      if(length(bad) > 0L){
        stop("defineUNet: invalid '", nm, "' value(s): ", paste(bad, collapse=", "),
             ". Valid values are 'double', 'dws', 'convnext'.")
      }
      spec
    }
    encBlocks <- normBlocks(encBlocks, "encBlocks")
    decBlocks <- normBlocks(decBlocks, "decBlocks")
    btnBlock  <- match.arg(btnBlock, c("double", "dws", "convnext", "aspp"))

    # ---- deprecated useASPP shim ----
    if(isTRUE(useASPP)){
      warning("defineUNet: 'useASPP' is deprecated; use btnBlock = \"aspp\" instead.")
      if(identical(btnBlock, "double")) btnBlock <- "aspp"
    }

    # ---- CBAM supersedes SE / attention gates ----
    if(isTRUE(useCBAM)){
      if(isTRUE(useSE) || isTRUE(useAttn)){
        warning("defineUNet: useCBAM = TRUE; ignoring useSE and useAttn (forced to FALSE).")
      }
      useSE   <- FALSE
      useAttn <- FALSE
    }

    self$inChn = inChn
    self$nCls = nCls
    self$actFunc = actFunc
    self$encBlocks = encBlocks
    self$btnBlock = btnBlock
    self$decBlocks = decBlocks
    self$useAttn = useAttn
    self$useSE = useSE
    self$useCBAM = useCBAM
    self$useRes = useRes
    self$useASPP = identical(btnBlock, "aspp")
    self$useDS = useDS
    self$enChn = enChn
    self$dcChn = dcChn
    self$btnChn = btnChn
    self$dilRates = dilRates
    self$dilChn = dilChn
    self$negative_slope = negative_slope
    self$seRatio = seRatio
    self$cbamRatio = cbamRatio
    self$cbamKernelSize = cbamKernelSize
    self$expRatio = expRatio
    self$stageLRs = stageLRs

    # ---- block builder ----
    makeBlk <- function(kind, inC, outC){
      if(kind == "dws" & useRes == TRUE){
        geodl:::dwsDoubleConvR(inChn=inC,
                               outChn=outC,
                               actFunc=actFunc,
                               negative_slope=negative_slope)
      }else if(kind == "dws"){
        geodl:::dwsDoubleConv(inChn=inC,
                              outChn=outC,
                              actFunc=actFunc,
                              negative_slope=negative_slope)
      }else if(kind == "convnext"){
        geodl:::doubleConvBlkCNX(inChn=inC,
                                 outChn=outC,
                                 expRatio=expRatio)
      }else if(useRes == TRUE){
        geodl:::doubleConvBlkR(inChn=inC,
                               outChn=outC,
                               actFunc=actFunc,
                               negative_slope=negative_slope)
      }else{
        geodl:::doubleConvBlk(inChn=inC,
                              outChn=outC,
                              actFunc=actFunc,
                              negative_slope=negative_slope)
      }
    }

    # ---- encoder ----
    self$e1 <- makeBlk(encBlocks[1], inChn,    enChn[1])
    self$e2 <- makeBlk(encBlocks[2], enChn[1], enChn[2])
    self$e3 <- makeBlk(encBlocks[3], enChn[2], enChn[3])
    self$e4 <- makeBlk(encBlocks[4], enChn[3], enChn[4])

    # ---- decoder up-convolutions ----
    self$dUp1 <- geodl:::upConvBlk(inChn=btnChn,
                           outChn=btnChn)
    self$dUp2 <- geodl:::upConvBlk(inChn=dcChn[1],
                           outChn=dcChn[1])
    self$dUp3 <- geodl:::upConvBlk(inChn=dcChn[2],
                           outChn=dcChn[2])
    self$dUp4 <- geodl:::upConvBlk(inChn=dcChn[3],
                           outChn=dcChn[3])

    # ---- decoder convolution blocks ----
    self$d1 <- makeBlk(decBlocks[1], btnChn  + enChn[4], dcChn[1])
    self$d2 <- makeBlk(decBlocks[2], dcChn[1] + enChn[3], dcChn[2])
    self$d3 <- makeBlk(decBlocks[3], dcChn[2] + enChn[2], dcChn[3])
    self$d4 <- makeBlk(decBlocks[4], dcChn[3] + enChn[1], dcChn[4])

    # ---- bottleneck ----
    if(btnBlock == "aspp" & useRes == FALSE){
      self$btn <- geodl:::asppBlk(inChn=enChn[4],
                          outChn=btnChn,
                          dilChn=dilChn,
                          dilRates=dilRates,
                          actFunc=actFunc,
                          negative_slope=negative_slope)
    }else if(btnBlock == "aspp" & useRes == TRUE){
      self$btn <- geodl:::asppBlkR(inChn=enChn[4],
                           outChn=btnChn,
                           dilChn=dilChn,
                           dilRates=dilRates,
                           actFunc=actFunc,
                           negative_slope=negative_slope)
    }else if(btnBlock == "dws" & useRes == TRUE){
      self$btn <- geodl:::dwsDoubleConvR(inChn=enChn[4],
                                         outChn=btnChn,
                                         actFunc=actFunc,
                                         negative_slope=negative_slope)
    }else if(btnBlock == "dws"){
      self$btn <- geodl:::dwsDoubleConv(inChn=enChn[4],
                                        outChn=btnChn,
                                        actFunc=actFunc,
                                        negative_slope=negative_slope)
    }else if(btnBlock == "convnext"){
      self$btn <- geodl:::doubleConvBlkCNX(inChn=enChn[4],
                                           outChn=btnChn,
                                           expRatio=expRatio)
    }else if(useRes == FALSE){
      self$btn <- geodl:::bottleneck(inChn=enChn[4],
                             outChn=btnChn,
                             actFunc=actFunc,
                             negative_slope=negative_slope)
    }else{
      self$btn <- geodl:::bottleneckR(inChn=enChn[4],
                              outChn=btnChn,
                              actFunc=actFunc,
                              negative_slope=negative_slope)
    }

    if(useSE == TRUE){
      self$se1 <- geodl:::seModule(inChn=enChn[1],
                           ratio=seRatio)
      self$se2 <- geodl:::seModule(inChn=enChn[2],
                           ratio=seRatio)
      self$se3 <- geodl:::seModule(inChn=enChn[3],
                           ratio=seRatio)
      self$se4 <- geodl:::seModule(inChn=enChn[4],
                           ratio=seRatio)
    }

    if(useCBAM == TRUE){
      self$cbam1 <- geodl:::cbamBlk(inChn=enChn[1],
                             ratio=cbamRatio,
                             kernelSize=cbamKernelSize)
      self$cbam2 <- geodl:::cbamBlk(inChn=enChn[2],
                             ratio=cbamRatio,
                             kernelSize=cbamKernelSize)
      self$cbam3 <- geodl:::cbamBlk(inChn=enChn[3],
                             ratio=cbamRatio,
                             kernelSize=cbamKernelSize)
      self$cbam4 <- geodl:::cbamBlk(inChn=enChn[4],
                             ratio=cbamRatio,
                             kernelSize=cbamKernelSize)
    }

    if(useAttn == TRUE){
      self$ag1 <- geodl:::attnBlk(enChn[1], dcChn[3])
      self$ag2 <- geodl:::attnBlk(enChn[2], dcChn[2])
      self$ag3 <- geodl:::attnBlk(enChn[3], dcChn[1])
      self$ag4 <- geodl:::attnBlk(enChn[4], btnChn)
    }

    self$c4 <- geodl:::classifierBlk(inChn=dcChn[4],
                             nCls=nCls)

    if(useDS == TRUE){
      self$upSamp2 <- torch::nn_upsample(scale_factor=2,
                                        mode="bilinear",
                                        align_corners=TRUE)
      self$upSamp4 <- torch::nn_upsample(scale_factor=4,
                                        mode="bilinear",
                                        align_corners=TRUE)
      self$upSamp8 <- torch::nn_upsample(scale_factor=8,
                                        mode="bilinear",
                                        align_corners=TRUE)
      self$c3 <- geodl:::classifierBlk(inChn=dcChn[3],
                               nCls=nCls)
      self$c2 <- geodl:::classifierBlk(inChn=dcChn[2],
                               nCls=nCls)
      self$c1 <- geodl:::classifierBlk(inChn=dcChn[1],
                               nCls=nCls)
    }

  },

  forward = function(x){

    e1x <- self$e1(x)
    if(self$useSE == TRUE){
      e1x <- self$se1(e1x)
    }

    e1xMP <- torch::nnf_max_pool2d(e1x,
                                   kernel_size=c(2,2),
                                   stride=2,
                                   padding=0)

    e2x <- self$e2(e1xMP)
    if(self$useSE == TRUE){
      e2x <- self$se2(e2x)
    }

    e2xMP <- torch::nnf_max_pool2d(e2x,
                                   kernel_size=c(2,2),
                                   stride=2,
                                   padding=0)

    e3x <- self$e3(e2xMP)
    if(self$useSE == TRUE){
      e3x <- self$se3(e3x)
    }

    e3xMP <- torch::nnf_max_pool2d(e3x,
                                   kernel_size=c(2,2),
                                   stride=2,
                                   padding=0)

    e4x <- self$e4(e3xMP)
    if(self$useSE == TRUE){
      e4x <- self$se4(e4x)
    }

    e4xMP <- torch::nnf_max_pool2d(e4x,
                                   kernel_size=c(2,2),
                                   stride=2,
                                   padding=0)

    btnx <- self$btn(e4xMP)

    if(self$useCBAM == TRUE){
      e1x <- self$cbam1(e1x)
      e2x <- self$cbam2(e2x)
      e3x <- self$cbam3(e3x)
      e4x <- self$cbam4(e4x)
    }

    if(self$useAttn == TRUE){
      e4x <- self$ag4(e4x, btnx)
    }
    d1Upx <- self$dUp1(btnx)
    d1Cat <- torch::torch_cat(list(d1Upx, e4x), dim=2)
    d1x <- self$d1(d1Cat)

    if(self$useAttn == TRUE){
      e3x <- self$ag3(e3x, d1x)
    }
    d2Upx <- self$dUp2(d1x)
    d2Cat <- torch::torch_cat(list(d2Upx, e3x), dim=2)
    d2x <- self$d2(d2Cat)

    if(self$useAttn == TRUE){
      e2x <- self$ag2(e2x, d2x)
    }
    d3Upx <- self$dUp3(d2x)
    d3Cat <- torch::torch_cat(list(d3Upx, e2x), dim=2)
    d3x <- self$d3(d3Cat)

    if(self$useAttn == TRUE){
      e1x <- self$ag1(e1x, d3x)
    }
    d4Upx <- self$dUp4(d3x)
    d4Cat <- torch::torch_cat(list(d4Upx, e1x), dim=2)
    d4x <- self$d4(d4Cat)

    c4x <- self$c4(d4x)

    if(self$useDS == TRUE){
      d3xUp <- self$upSamp2(d3x)
      d2xUp <- self$upSamp4(d2x)
      d1xUp <- self$upSamp8(d1x)
      c3x <- self$c3(d3xUp)
      c2x <- self$c2(d2xUp)
      c1x <- self$c1(d1xUp)
      return(list(c4x, c3x, c2x, c1x))
    }else{
      return(c4x)
    }
  },

  # Keep the batch normalization statistics of frozen layers fixed
  train = function(mode = TRUE) {
    out <- super$train(mode)
    if (isTRUE(mode)) .evalFrozenBN(self)
    invisible(out)
  },

  get_param_groups = function(stageLRs = self$stageLRs) {
    if (is.null(stageLRs)) {
      return(list(list(params = unname(self$parameters))))
    }
    if (length(stageLRs) != 9L) {
      stop("stageLRs must be a numeric vector of length 9 for defineUNet: ",
           "encoder stages e1, e2, e3, e4, bottleneck, decoder stages d1, d2, d3, d4")
    }
    list(
      list(params = .collect_params(self$e1,
                                    if (self$useSE) self$se1,
                                    if (self$useCBAM) self$cbam1),              lr = stageLRs[1]),
      list(params = .collect_params(self$e2,
                                    if (self$useSE) self$se2,
                                    if (self$useCBAM) self$cbam2),              lr = stageLRs[2]),
      list(params = .collect_params(self$e3,
                                    if (self$useSE) self$se3,
                                    if (self$useCBAM) self$cbam3),              lr = stageLRs[3]),
      list(params = .collect_params(self$e4,
                                    if (self$useSE) self$se4,
                                    if (self$useCBAM) self$cbam4),              lr = stageLRs[4]),
      list(params = .collect_params(self$btn),                                     lr = stageLRs[5]),
      list(params = .collect_params(self$dUp1, self$d1,
                                    if (self$useAttn) self$ag4),                  lr = stageLRs[6]),
      list(params = .collect_params(self$dUp2, self$d2,
                                    if (self$useAttn) self$ag3),                  lr = stageLRs[7]),
      list(params = .collect_params(self$dUp3, self$d3,
                                    if (self$useAttn) self$ag2),                  lr = stageLRs[8]),
      list(params = .collect_params(self$dUp4, self$d4,
                                    if (self$useAttn) self$ag1, self$c4,
                                    if (self$useDS) self$c1,
                                    if (self$useDS) self$c2,
                                    if (self$useDS) self$c3),                     lr = stageLRs[9])
    )
  },

  load_weights = function(path, encoderOnly = FALSE, freezeEncoder = FALSE) {
    state <- torch::torch_load(path)
    if (encoderOnly) {
      pfx <- c("e1.", "e2.", "e3.", "e4.")
      if (self$useSE) pfx <- c(pfx, "se1.", "se2.", "se3.", "se4.")
      if (self$useCBAM) pfx <- c(pfx, "cbam1.", "cbam2.", "cbam3.", "cbam4.")
      .loadPartialState(self, state, pfx)
    } else {
      self$load_state_dict(state)
    }
    if (freezeEncoder) self$freeze_encoder(TRUE)
    invisible(self)
  },

  freeze_encoder = function(freeze = TRUE) {
    mods <- list(self$e1, self$e2, self$e3, self$e4)
    if (self$useSE) mods <- c(mods, list(self$se1, self$se2, self$se3, self$se4))
    if (self$useCBAM) mods <- c(mods, list(self$cbam1, self$cbam2, self$cbam3, self$cbam4))
    for (mod in mods) for (p in mod$parameters) p$requires_grad_(!freeze)
    invisible(self)
  }
)



#' Define a UNet model with a MobileNet-v2 encoder
#'
#' Define a UNet architecture for geospatial semantic segmentation with a MobileNet-v2 backbone.
#'
#' Define a UNet architecture with a MobileNet-v2 backbone or encoder. This UNet implementation was
#' inspired by a blog post by Sigrid Keydana available
#' [here](https://blogs.rstudio.com/ai/posts/2021-10-29-segmentation-torch-android/). This architecture
#' has 6 blocks in the encoder (including the bottleneck) and 5 blocks in the decoder. The user is able to implement
#' deep supervision (useDS = TRUE) and attention gates along the skip connections (useAttn = TRUE). If ImageNet weights
#' are used and the number of predictor variables is not three, the ImageNet weights in the first layer of the encoder are
#' averaged. If three channels or predictor variables are provided, the user can choose to use the original ImageNet
#' weights or average them.
#'
#' The model instance has the following methods:
#' \itemize{
#'   \item \code{load_weights(path, encoderOnly = FALSE, freezeEncoder = FALSE)} loads a saved state dictionary (e.g.,
#'         a file written by \code{\link{callback_save_model_state_dict}}) into the full model or only the encoder.
#'   \item \code{freeze_encoder(freeze = TRUE)} freezes or unfreezes the encoder.
#'   \item \code{get_param_groups(stageLRs)} returns optimizer parameter groups with a learning rate for each stage.
#' }
#'
#' @param inChn Number of input channels or predictor variables. Default is 3.
#' @param nCls Number of classes being differentiated. For a binary classification,
#' this can be either 1 or 2. If 2, the problem is treated as a multiclass problem,
#' and a multiclass loss metric should be used. Default is 3.
#' @param pretrainedEncoder TRUE or FALSE. Whether or not to initialize using pre-trained
#' ImageNet weights for the MobileNet-v2 encoder. Default is TRUE.
#' @param freezeEncoder TRUE or FALSE. Whether or not to freeze the encoder during training.
#' The default is TRUE. If TRUE, only the decoder component is trained.
#' @param avgImNetWeights TRUE or FALSE. If three predictor variables are provided
#' and ImageNet weights are used, whether to average the weights in the first layer (TRUE) or use the
#' original weights (FALSE). If the number of predictor variables is not three, the weights are always
#' averaged regardless of this argument. Default is FALSE.
#' @param actFunc Defines activation function to use throughout the network (note
#' that MobileNet-v2 layers are not impacted). "relu" = rectified linear unit (ReLU);
#' "lrelu" = leaky ReLU; "swish" = swish; "gelu" = GELU. Default is "relu".
#' @param useAttn TRUE or FALSE. Whether to add attention gates along the skip connections.
#' Default is FALSE or no attention gates are added.
#' @param useDS TRUE or FALSE. Whether or not to use deep supervision. If TRUE, four
#' predictions are made, one at each of the four largest decoder block resolutions, and
#' the predictions are returned as a list object containing the 4 predictions. If FALSE,
#' only the final prediction at the original resolution is returned. Default is FALSE
#' or deep supervision is not implemented.
#' @param dcChn Vector of 5 integers defining the number of output feature
#' maps for each of the 5 decoder blocks. Default is 256, 128, 64, 32, and 16.
#' @param negative_slope If actFunc = "lrelu", specifies the negative slope term
#' to use. Default is 0.01.
#' @param stageLRs Optional numeric vector of length 11 specifying a base learning
#' rate for each stage: encoder stages e1, e2, e3, e4, e5, the bottleneck, and
#' decoder stages d1, d2, d3, d4, d5 (in that order). Call
#' \code{model$get_param_groups()} to obtain optimizer parameter groups with
#' per-stage learning rates. Default is NULL (single learning rate).
#' @return MobileUNet model instance as torch nn_module.
#' @export
defineMobileUNet <- torch::nn_module(
  "MobileUNet",

  initialize = function(inChn = 3,
                        nCls = 3,
                        pretrainedEncoder = TRUE,
                        freezeEncoder = TRUE,
                        avgImNetWeights = FALSE,
                        actFunc = "relu",
                        useAttn = FALSE,
                        useDS = FALSE,
                        dcChn = c(256,128,64,32,16),
                        negative_slope = 0.01,
                        stageLRs = NULL){

    # Store settings
    self$inChn             <- inChn
    self$nCls              <- nCls
    self$pretrainedEncoder <- pretrainedEncoder
    self$freezeEncoder     <- freezeEncoder
    self$avgImNetWeights   <- avgImNetWeights
    self$actFunc           <- actFunc
    self$useAttn           <- useAttn
    self$useDS             <- useDS
    self$dcChn             <- dcChn
    self$negative_slope    <- negative_slope
    self$stageLRs          <- stageLRs

    self$base_model <- torchvision::model_mobilenet_v2(
      pretrained = self$pretrainedEncoder
    )

    n_feats    <- length(self$base_model$features)
    orig_feats <- vector("list", n_feats)
    for (i in seq_len(n_feats)) {
      orig_feats[[i]] <- self$base_model$features[[i]]
    }

    first_block <- orig_feats[[1]]
    old_conv    <- first_block[[1]]
    orig_in     <- old_conv$in_channels

    if (self$avgImNetWeights || self$inChn != orig_in) {
      old_w      <- old_conv$weight
      mean_w     <- old_w$mean(dim = 2, keepdim = TRUE)
      out_ch     <- old_w$size(1)
      k_h        <- old_w$size(3)
      k_w        <- old_w$size(4)
      new_in     <- self$inChn
      new_w      <- mean_w$expand(c(out_ch, new_in, k_h, k_w))

      new_conv <- torch::nn_conv2d(
        in_channels  = new_in,
        out_channels = out_ch,
        kernel_size  = c(k_h, k_w),
        stride       = old_conv$stride,
        padding      = old_conv$padding,
        bias         = !is.null(old_conv$bias)
      )
      new_conv$weight <- torch::nn_parameter(new_w$detach()$clone())

      orig_bn    <- first_block[[2]]
      orig_relu6 <- first_block[[3]]

      first_block_new <- torch::nn_sequential(new_conv, orig_bn, orig_relu6)
      all_blocks      <- c(list(first_block_new), orig_feats[-1])
      self$base_model$features <- do.call(torch::nn_sequential, all_blocks)

      message("First conv rebuilt: weight size is now ",
              paste(self$base_model$features[[1]][[1]]$weight$size(), collapse = " "))
    }

    # 5) Optionally freeze encoder
    if (self$freezeEncoder) {
      for (p in self$base_model$parameters) {
        p$requires_grad_(FALSE)
      }
    }

    self$stages <- torch::nn_module_list(list(
      torch::nn_identity(),
      self$base_model$features[1:2],
      self$base_model$features[3:4],
      self$base_model$features[5:7],
      self$base_model$features[8:14],
      self$base_model$features[15:18]
    ))
    self$e1  <- torch::nn_sequential(self$stages[[1]])
    self$e2  <- torch::nn_sequential(self$stages[[2]])
    self$e3  <- torch::nn_sequential(self$stages[[3]])
    self$e4  <- torch::nn_sequential(self$stages[[4]])
    self$e5  <- torch::nn_sequential(self$stages[[5]])
    self$btn <- torch::nn_sequential(self$stages[[6]])

    self$dUp1 <- geodl:::upConvBlk(inChn = 320,       outChn = 320)
    self$dUp2 <- geodl:::upConvBlk(inChn = dcChn[1],   outChn = dcChn[1])
    self$dUp3 <- geodl:::upConvBlk(inChn = dcChn[2],   outChn = dcChn[2])
    self$dUp4 <- geodl:::upConvBlk(inChn = dcChn[3],   outChn = dcChn[3])
    self$dUp5 <- geodl:::upConvBlk(inChn = dcChn[4],   outChn = dcChn[4])

    skip1_ch <- self$inChn

    self$d1 <- geodl:::doubleConvBlk(320 + 96,  dcChn[1], actFunc, negative_slope)
    self$d2 <- geodl:::doubleConvBlk(dcChn[1] + 32, dcChn[2], actFunc, negative_slope)
    self$d3 <- geodl:::doubleConvBlk(dcChn[2] + 24, dcChn[3], actFunc, negative_slope)
    self$d4 <- geodl:::doubleConvBlk(dcChn[3] + 16, dcChn[4], actFunc, negative_slope)
    self$d5 <- geodl:::doubleConvBlk(dcChn[4] + skip1_ch, dcChn[5], actFunc, negative_slope)

    if (useAttn) {
      self$ag1 <- geodl:::attnBlk(skip1_ch,    dcChn[4])
      self$ag2 <- geodl:::attnBlk(16,           dcChn[3])
      self$ag3 <- geodl:::attnBlk(24,           dcChn[2])
      self$ag4 <- geodl:::attnBlk(32,           dcChn[1])
      self$ag5 <- geodl:::attnBlk(96,          320)
    }

    self$c4 <- geodl:::classifierBlk(dcChn[5], nCls)
    if (useDS) {
      self$upSamp2 <- torch::nn_upsample(scale_factor=2, mode="bilinear", align_corners=TRUE)
      self$upSamp4 <- torch::nn_upsample(scale_factor=4, mode="bilinear", align_corners=TRUE)
      self$upSamp8 <- torch::nn_upsample(scale_factor=8, mode="bilinear", align_corners=TRUE)
      self$c3 <- geodl:::classifierBlk(dcChn[4], nCls)
      self$c2 <- geodl:::classifierBlk(dcChn[3], nCls)
      self$c1 <- geodl:::classifierBlk(dcChn[2], nCls)
    }
  },

  forward = function(x) {
    e1x  <- self$e1(x);   e2x  <- self$e2(e1x)
    e3x  <- self$e3(e2x); e4x  <- self$e4(e3x)
    e5x  <- self$e5(e4x); btnx <- self$btn(e5x)
    if (self$useAttn) e5x <- self$ag5(e5x, btnx)

    d1Upx <- self$dUp1(btnx)
    d1Cat <- torch::torch_cat(list(d1Upx, e5x), dim=2); d1x <- self$d1(d1Cat)

    if (self$useAttn) e4x <- self$ag4(e4x, d1x)
    d2Upx <- self$dUp2(d1x)
    d2Cat <- torch::torch_cat(list(d2Upx, e4x), dim=2); d2x <- self$d2(d2Cat)

    if (self$useAttn) e3x <- self$ag3(e3x, d2x)
    d3Upx <- self$dUp3(d2x)
    d3Cat <- torch::torch_cat(list(d3Upx, e3x), dim=2); d3x <- self$d3(d3Cat)

    if (self$useAttn) e2x <- self$ag2(e2x, d3x)
    d4Upx <- self$dUp4(d3x)
    d4Cat <- torch::torch_cat(list(d4Upx, e2x), dim=2); d4x <- self$d4(d4Cat)

    if (self$useAttn) e1x <- self$ag1(e1x, d4x)
    d5Upx <- self$dUp5(d4x)
    d5Cat <- torch::torch_cat(list(d5Upx, e1x), dim=2); d5x <- self$d5(d5Cat)

    c4x <- self$c4(d5x)
    if (self$useDS) {
      u2 <- self$upSamp2(d4x); u4 <- self$upSamp4(d3x); u8 <- self$upSamp8(d2x)
      c3x <- self$c3(u2); c2x <- self$c2(u4); c1x <- self$c1(u8)
      return(list(pred1=c4x, pred2=c3x, pred4=c2x, pred8=c1x))
    } else {
      return(c4x)
    }
  },

  # Keep the batch normalization statistics of frozen layers fixed
  train = function(mode = TRUE) {
    out <- super$train(mode)
    if (isTRUE(mode)) .evalFrozenBN(self)
    invisible(out)
  },

  get_param_groups = function(stageLRs = self$stageLRs) {
    if (is.null(stageLRs)) {
      return(list(list(params = unname(self$parameters))))
    }
    if (length(stageLRs) != 11L) {
      stop("stageLRs must be a numeric vector of length 11 for defineMobileUNet: ",
           "encoder stages e1-e5, bottleneck, decoder stages d1-d5")
    }
    list(
      list(params = .collect_params(self$e1),  lr = stageLRs[1]),
      list(params = .collect_params(self$e2),  lr = stageLRs[2]),
      list(params = .collect_params(self$e3),  lr = stageLRs[3]),
      list(params = .collect_params(self$e4),  lr = stageLRs[4]),
      list(params = .collect_params(self$e5),  lr = stageLRs[5]),
      list(params = .collect_params(self$btn), lr = stageLRs[6]),
      list(params = .collect_params(self$dUp1, self$d1,
                                    if (self$useAttn) self$ag5),                  lr = stageLRs[7]),
      list(params = .collect_params(self$dUp2, self$d2,
                                    if (self$useAttn) self$ag4),                  lr = stageLRs[8]),
      list(params = .collect_params(self$dUp3, self$d3,
                                    if (self$useAttn) self$ag3),                  lr = stageLRs[9]),
      list(params = .collect_params(self$dUp4, self$d4,
                                    if (self$useAttn) self$ag2),                  lr = stageLRs[10]),
      list(params = .collect_params(self$dUp5, self$d5,
                                    if (self$useAttn) self$ag1, self$c4,
                                    if (self$useDS) self$c1,
                                    if (self$useDS) self$c2,
                                    if (self$useDS) self$c3),                     lr = stageLRs[11])
    )
  },

  load_weights = function(path, encoderOnly = FALSE, freezeEncoder = FALSE) {
    state <- torch::torch_load(path)
    if (encoderOnly) {
      pfx  <- c("e1.", "e2.", "e3.", "e4.", "e5.")
      .loadPartialState(self, state, pfx)
    } else {
      self$load_state_dict(state)
    }
    if (freezeEncoder) self$freeze_encoder(TRUE)
    invisible(self)
  },

  freeze_encoder = function(freeze = TRUE) {
    for (mod in list(self$e1, self$e2, self$e3, self$e4, self$e5))
      for (p in mod$parameters) if (p$is_leaf) p$requires_grad_(!freeze)
    invisible(self)
  }
)




#' Define a UNet model with a ResNet encoder
#'
#' Define a UNet architecture for geospatial semantic segmentation with a ResNet backbone.
#'
#' Define a UNet architecture with a torchvision ResNet encoder (ResNet-18, -34,
#' -50, -101, or -152), following the same design as \code{\link{defineMobileUNet}}:
#' 5 encoder stages (the shallowest is an identity pass-through of the input image,
#' so the final decoder block skips from the raw input), a bottleneck, and 5
#' decoder blocks with transpose-convolution upsampling. Optional attention gates
#' along the skip connections (\code{useAttn}) and deep supervision (\code{useDS})
#' are available.
#'
#' The encoder is tapped as: stem (\code{conv1 + bn1 + relu}, stride 2),
#' \code{maxpool + layer1} (stride 4), \code{layer2} (stride 8), \code{layer3}
#' (stride 16), and \code{layer4} as the bottleneck (stride 32). Channel counts
#' are taken from the chosen backbone (64/64/128/256/512 for ResNet-18/34;
#' 64/256/512/1024/2048 for ResNet-50/101/152).
#'
#' If ImageNet weights are used and the number of input channels differs from 3,
#' or if \code{avgImNetWeights = TRUE}, the stem convolution weights are averaged
#' over the input-channel dimension and expanded to \code{inChn} channels.
#'
#' The model instance has the following methods:
#' \itemize{
#'   \item \code{load_weights(path, encoderOnly = FALSE, freezeEncoder = FALSE)} loads a saved state dictionary (e.g.,
#'         a file written by \code{\link{callback_save_model_state_dict}}) into the full model or only the encoder.
#'   \item \code{freeze_encoder(freeze = TRUE)} freezes or unfreezes the encoder.
#'   \item \code{get_param_groups(stageLRs)} returns optimizer parameter groups with a learning rate for each stage.
#' }
#'
#' @param inChn Number of input channels or predictor variables. Default is 3.
#' @param nCls Number of classes being differentiated. For a binary classification,
#' this can be either 1 or 2. If 2, the problem is treated as a multiclass problem,
#' and a multiclass loss metric should be used. Default is 3.
#' @param backbone ResNet variant to use as the encoder: "resnet18", "resnet34",
#' "resnet50", "resnet101", or "resnet152". Default is "resnet34".
#' @param pretrainedEncoder TRUE or FALSE. Whether to initialize the encoder with
#' pre-trained ImageNet weights. Default is TRUE.
#' @param freezeEncoder TRUE or FALSE. Whether to freeze the encoder during
#' training. If TRUE, only the decoder is trained. Default is FALSE.
#' @param avgImNetWeights TRUE or FALSE. If three predictor variables are provided
#' and ImageNet weights are used, whether to average the stem weights rather than
#' use the originals. If the input has a number of channels other than 3, the stem
#' weights are always averaged regardless of this argument. Default is FALSE.
#' @param actFunc Activation function used in the decoder (the ResNet encoder
#' layers are not affected; they use ReLU internally). "relu" = rectified linear
#' unit (ReLU); "lrelu" = leaky ReLU; "swish" = swish; "gelu" = GELU. Default is "relu".
#' @param useAttn TRUE or FALSE. Whether to add attention gates along the skip
#' connections. Default is FALSE.
#' @param useDS TRUE or FALSE. Whether to use deep supervision. If TRUE, four
#' predictions are made, one at each of the four largest decoder block resolutions,
#' and the predictions are returned as a list object. If FALSE, only the final
#' prediction at the original resolution is returned. Default is FALSE.
#' @param dcChn Vector of 5 integers defining the number of output feature maps for
#' each of the 5 decoder blocks. Default is 256, 128, 64, 32, and 16.
#' @param negative_slope If actFunc = "lrelu", specifies the negative slope term to
#' use. Default is 0.01.
#' @param stageLRs Optional numeric vector of length 11 specifying a base learning
#' rate for each stage: encoder stages e1, e2, e3, e4, e5, the bottleneck, and
#' decoder stages d1, d2, d3, d4, d5 (in that order). Call
#' \code{model$get_param_groups()} to obtain optimizer parameter groups with
#' per-stage learning rates. Default is NULL (single learning rate).
#' @return ResNetUNet model instance as torch nn_module.
#' @export
defineResNetUNet <- torch::nn_module(
  "ResNetUNet",

  initialize = function(inChn             = 3,
                        nCls              = 3,
                        backbone          = "resnet34",
                        pretrainedEncoder = TRUE,
                        freezeEncoder     = FALSE,
                        avgImNetWeights   = FALSE,
                        actFunc           = "relu",
                        useAttn           = FALSE,
                        useDS             = FALSE,
                        dcChn             = c(256, 128, 64, 32, 16),
                        negative_slope    = 0.01,
                        stageLRs          = NULL) {

    backbone <- match.arg(backbone,
                          c("resnet34", "resnet18", "resnet50", "resnet101", "resnet152"))

    # Store settings
    self$inChn             <- inChn
    self$nCls              <- nCls
    self$backbone          <- backbone
    self$pretrainedEncoder <- pretrainedEncoder
    self$freezeEncoder     <- freezeEncoder
    self$avgImNetWeights   <- avgImNetWeights
    self$actFunc           <- actFunc
    self$useAttn           <- useAttn
    self$useDS             <- useDS
    self$dcChn             <- dcChn
    self$negative_slope    <- negative_slope
    self$stageLRs          <- stageLRs

    # --------------------------------------------------
    # ResNet backbone
    # --------------------------------------------------
    self$base_model <- switch(
      backbone,
      resnet18  = torchvision::model_resnet18(pretrained = pretrainedEncoder),
      resnet34  = torchvision::model_resnet34(pretrained = pretrainedEncoder),
      resnet50  = torchvision::model_resnet50(pretrained = pretrainedEncoder),
      resnet101 = torchvision::model_resnet101(pretrained = pretrainedEncoder),
      resnet152 = torchvision::model_resnet152(pretrained = pretrainedEncoder)
    )

    # Drop the unused classification head to keep it out of the state dict
    self$base_model$avgpool <- torch::nn_identity()
    self$base_model$fc      <- torch::nn_identity()

    expansion <- if (backbone %in% c("resnet18", "resnet34")) 1L else 4L
    stemChn   <- self$base_model$conv1$out_channels          # 64
    e3Chn     <- 64L  * expansion                            # layer1 output
    e4Chn     <- 128L * expansion                            # layer2 output
    e5Chn     <- 256L * expansion                            # layer3 output
    btnChn    <- 512L * expansion                            # layer4 output
    self$encChn <- c(inChn, stemChn, e3Chn, e4Chn, e5Chn, btnChn)

    # --------------------------------------------------
    # Handle input channels / ImageNet weight averaging on the stem conv
    # --------------------------------------------------
    orig_conv <- self$base_model$conv1
    orig_in   <- orig_conv$in_channels

    if (avgImNetWeights || inChn != orig_in) {
      old_w  <- orig_conv$weight
      mean_w <- old_w$mean(dim = 2L, keepdim = TRUE)
      out_ch <- old_w$size(1L)
      k_h    <- old_w$size(3L)
      k_w    <- old_w$size(4L)
      new_w  <- mean_w$expand(c(out_ch, inChn, k_h, k_w))

      new_conv <- torch::nn_conv2d(
        in_channels  = inChn,
        out_channels = out_ch,
        kernel_size  = c(k_h, k_w),
        stride       = orig_conv$stride,
        padding      = orig_conv$padding,
        bias         = !is.null(orig_conv$bias)
      )
      new_conv$weight <- torch::nn_parameter(new_w$detach()$clone())
      self$base_model$conv1 <- new_conv

      message("Stem conv rebuilt: weight size is now ",
              paste(self$base_model$conv1$weight$size(), collapse = " "))
    }

    # --------------------------------------------------
    # Optionally freeze encoder
    # --------------------------------------------------
    if (freezeEncoder) {
      for (p in self$base_model$parameters) p$requires_grad_(FALSE)
    }

    # --------------------------------------------------
    # Encoder stages (e1 = identity / input, e5 = layer3 /16, btn = layer4 /32)
    # --------------------------------------------------
    self$e1  <- torch::nn_identity()
    self$e2  <- torch::nn_sequential(self$base_model$conv1,
                                     self$base_model$bn1,
                                     self$base_model$relu)
    self$e3  <- torch::nn_sequential(self$base_model$maxpool,
                                     self$base_model$layer1)
    self$e4  <- torch::nn_sequential(self$base_model$layer2)
    self$e5  <- torch::nn_sequential(self$base_model$layer3)
    self$btn <- torch::nn_sequential(self$base_model$layer4)

    # --------------------------------------------------
    # Decoder up-conv blocks
    # --------------------------------------------------
    self$dUp1 <- geodl:::upConvBlk(btnChn,   btnChn)
    self$dUp2 <- geodl:::upConvBlk(dcChn[1], dcChn[1])
    self$dUp3 <- geodl:::upConvBlk(dcChn[2], dcChn[2])
    self$dUp4 <- geodl:::upConvBlk(dcChn[3], dcChn[3])
    self$dUp5 <- geodl:::upConvBlk(dcChn[4], dcChn[4])

    # --------------------------------------------------
    # Decoder conv blocks. d5 skips from the original input x (H x W, inChn ch).
    # --------------------------------------------------
    self$d1 <- geodl:::doubleConvBlk(btnChn   + e5Chn,   dcChn[1], actFunc, negative_slope)
    self$d2 <- geodl:::doubleConvBlk(dcChn[1] + e4Chn,   dcChn[2], actFunc, negative_slope)
    self$d3 <- geodl:::doubleConvBlk(dcChn[2] + e3Chn,   dcChn[3], actFunc, negative_slope)
    self$d4 <- geodl:::doubleConvBlk(dcChn[3] + stemChn, dcChn[4], actFunc, negative_slope)
    self$d5 <- geodl:::doubleConvBlk(dcChn[4] + inChn,   dcChn[5], actFunc, negative_slope)

    # --------------------------------------------------
    # Optional attention gates (one per skip connection)
    # --------------------------------------------------
    if (useAttn) {
      self$ag5 <- geodl:::attnBlk(e5Chn,   btnChn)    # e5x (H/16) gated by btnx (H/32)
      self$ag4 <- geodl:::attnBlk(e4Chn,   dcChn[1])  # e4x (H/8)  gated by d1x  (H/16)
      self$ag3 <- geodl:::attnBlk(e3Chn,   dcChn[2])  # e3x (H/4)  gated by d2x  (H/8)
      self$ag2 <- geodl:::attnBlk(stemChn, dcChn[3])  # e2x (H/2)  gated by d3x  (H/4)
      self$ag1 <- geodl:::attnBlk(inChn,   dcChn[4])  # x   (H)    gated by d4x  (H/2)
    }

    # --------------------------------------------------
    # Classifier and optional deep-supervision heads
    # --------------------------------------------------
    self$c4 <- geodl:::classifierBlk(dcChn[5], nCls)

    if (useDS) {
      self$upSamp2 <- torch::nn_upsample(scale_factor = 2, mode = "bilinear", align_corners = TRUE)
      self$upSamp4 <- torch::nn_upsample(scale_factor = 4, mode = "bilinear", align_corners = TRUE)
      self$upSamp8 <- torch::nn_upsample(scale_factor = 8, mode = "bilinear", align_corners = TRUE)
      self$c3 <- geodl:::classifierBlk(dcChn[4], nCls)
      self$c2 <- geodl:::classifierBlk(dcChn[3], nCls)
      self$c1 <- geodl:::classifierBlk(dcChn[2], nCls)
    }
  },

  forward = function(x) {

    e1x  <- self$e1(x)
    e2x  <- self$e2(e1x)
    e3x  <- self$e3(e2x)
    e4x  <- self$e4(e3x)
    e5x  <- self$e5(e4x)
    btnx <- self$btn(e5x)

    if (self$useAttn) e5x <- self$ag5(e5x, btnx)
    d1x <- self$d1(torch::torch_cat(list(self$dUp1(btnx), e5x), dim = 2))

    if (self$useAttn) e4x <- self$ag4(e4x, d1x)
    d2x <- self$d2(torch::torch_cat(list(self$dUp2(d1x), e4x), dim = 2))

    if (self$useAttn) e3x <- self$ag3(e3x, d2x)
    d3x <- self$d3(torch::torch_cat(list(self$dUp3(d2x), e3x), dim = 2))

    if (self$useAttn) e2x <- self$ag2(e2x, d3x)
    d4x <- self$d4(torch::torch_cat(list(self$dUp4(d3x), e2x), dim = 2))

    if (self$useAttn) x <- self$ag1(x, d4x)
    d5x <- self$d5(torch::torch_cat(list(self$dUp5(d4x), x), dim = 2))

    c4x <- self$c4(d5x)

    if (self$useDS) {
      u2 <- self$upSamp2(d4x); u4 <- self$upSamp4(d3x); u8 <- self$upSamp8(d2x)
      c3x <- self$c3(u2); c2x <- self$c2(u4); c1x <- self$c1(u8)
      return(list(pred1 = c4x, pred2 = c3x, pred4 = c2x, pred8 = c1x))
    } else {
      return(c4x)
    }
  },

  # Keep the batch normalization statistics of frozen layers fixed
  train = function(mode = TRUE) {
    out <- super$train(mode)
    if (isTRUE(mode)) .evalFrozenBN(self)
    invisible(out)
  },

  get_param_groups = function(stageLRs = self$stageLRs) {
    if (is.null(stageLRs)) {
      return(list(list(params = unname(self$parameters))))
    }
    if (length(stageLRs) != 11L) {
      stop("stageLRs must be a numeric vector of length 11 for defineResNetUNet: ",
           "encoder stages e1-e5, bottleneck, decoder stages d1-d5")
    }
    list(
      list(params = .collect_params(self$e1),  lr = stageLRs[1]),
      list(params = .collect_params(self$e2),  lr = stageLRs[2]),
      list(params = .collect_params(self$e3),  lr = stageLRs[3]),
      list(params = .collect_params(self$e4),  lr = stageLRs[4]),
      list(params = .collect_params(self$e5),  lr = stageLRs[5]),
      list(params = .collect_params(self$btn), lr = stageLRs[6]),
      list(params = .collect_params(self$dUp1, self$d1,
                                    if (self$useAttn) self$ag5),             lr = stageLRs[7]),
      list(params = .collect_params(self$dUp2, self$d2,
                                    if (self$useAttn) self$ag4),             lr = stageLRs[8]),
      list(params = .collect_params(self$dUp3, self$d3,
                                    if (self$useAttn) self$ag3),             lr = stageLRs[9]),
      list(params = .collect_params(self$dUp4, self$d4,
                                    if (self$useAttn) self$ag2),             lr = stageLRs[10]),
      list(params = .collect_params(self$dUp5, self$d5,
                                    if (self$useAttn) self$ag1,
                                    self$c4,
                                    if (self$useDS) self$c1,
                                    if (self$useDS) self$c2,
                                    if (self$useDS) self$c3),                lr = stageLRs[11])
    )
  },

  load_weights = function(path, encoderOnly = FALSE, freezeEncoder = FALSE) {
    state <- torch::torch_load(path)
    if (encoderOnly) {
      pfx  <- c("e1.", "e2.", "e3.", "e4.", "e5.")
      .loadPartialState(self, state, pfx)
    } else {
      self$load_state_dict(state)
    }
    if (freezeEncoder) self$freeze_encoder(TRUE)
    invisible(self)
  },

  freeze_encoder = function(freeze = TRUE) {
    for (mod in list(self$e1, self$e2, self$e3, self$e4, self$e5))
      for (p in mod$parameters) if (p$is_leaf) p$requires_grad_(!freeze)
    invisible(self)
  }
)




#' Define a UNet3+ model
#'
#' Define a UNet3+ architecture for geospatial semantic segmentation.
#'
#' Define a UNet3+-like architecture with full-scale skip connections. The user can
#' specify the number of output feature maps from each encoder block, the per-branch
#' channel count used in the full-scale skip connections (\code{outChn}), and the
#' bottleneck. Deep supervision can also be implemented. A variable number of input
#' predictor variables and output classes can be defined.
#'
#' As in the original UNet3+, downsampling within the full-scale skip connections
#' uses non-overlapping max pooling and upsampling uses bilinear interpolation
#' (there are no transpose convolutions). Each resampled branch is passed through a
#' channel-unification convolution before the branches are concatenated;
#' \code{skipProj} selects a 3x3 convolution ("conv3x3", the original UNet3+
#' design) or a lighter 1x1 convolution ("conv1x1"). The per-node feature
#' aggregation block that follows each concatenation is always a 3x3 convolution.
#'
#' Each of the four encoder blocks and the bottleneck can independently use one of
#' three block implementations via \code{encBlocks} and \code{btnBlock}, matching
#' \code{\link{defineUNet}}:
#' \itemize{
#'   \item \code{"double"} - the standard double 3x3 convolution block (default).
#'         Becomes a residual double convolution block when \code{useRes = TRUE}.
#'   \item \code{"dws"} - a double convolution block whose second 3x3 convolution
#'         is replaced with a depthwise separable convolution (\code{dwsDoubleConv}).
#'         Becomes a residual variant (\code{dwsDoubleConvR}) when \code{useRes = TRUE}.
#'   \item \code{"convnext"} - a ConvNeXt-style block (\code{doubleConvBlkCNX});
#'         always residual and always GELU, so \code{useRes} and \code{actFunc} do
#'         not affect these blocks.
#' }
#' \code{btnBlock} additionally accepts \code{"aspp"} for an atrous spatial pyramid
#' pooling bottleneck, which also respects \code{useRes} (\code{asppBlk} vs.
#' \code{asppBlkR}). The four per-node feature-aggregation blocks (\code{d1Blk}
#' through \code{d4Blk}) likewise become residual when \code{useRes = TRUE}; since
#' their input and output channel counts are always equal, the residual skip there
#' is a parameter-free identity.
#'
#' The model instance has the following methods:
#' \itemize{
#'   \item \code{load_weights(path, encoderOnly = FALSE, freezeEncoder = FALSE)} loads a saved state dictionary (e.g.,
#'         a file written by \code{\link{callback_save_model_state_dict}}) into the full model or only the encoder.
#'   \item \code{freeze_encoder(freeze = TRUE)} freezes or unfreezes the encoder.
#'   \item \code{get_param_groups(stageLRs)} returns optimizer parameter groups with a learning rate for each stage.
#' }
#'
#' The architecture was inspired by:
#'
#' Huang, H., Lin, L., Tong, R., Hu, H., Zhang, Q., Iwamoto, Y., Han, X., Chen, Y.W. and Wu, J., 2020, May.
#' Unet 3+: A full-scale connected unet for medical image segmentation. In ICASSP 2020-2020 IEEE international
#' conference on acoustics, speech and signal processing (ICASSP) (pp. 1055-1059). IEEE.
#'
#' @param inChn Number of channels, bands, or predictor variables in the input
#' image or raster data. Default is 3.
#' @param nCls Number of classes being differentiated. For a binary classification,
#' this can be either 1 or 2. If 2, the problem is treated as a multiclass problem,
#' and a multiclass loss metric should be used. Default is 2.
#' @param actFunc Activation function to use throughout the non-ConvNeXt blocks.
#' "relu" = ReLU; "lrelu" = leaky ReLU; "swish" = SiLU/Swish; "gelu" = GELU.
#' Default is "lrelu".
#' @param encBlocks Block implementation for the four encoder blocks. Either a
#' single value applied to all four blocks or a length-4 character vector, with
#' entries "double", "dws", or "convnext". Default is "double".
#' @param btnBlock Block implementation for the bottleneck: "double", "dws",
#' "convnext", or "aspp". Default is "double".
#' @param skipProj Channel-unification convolution used on each branch of the
#' full-scale skip connections: "conv3x3" (original UNet3+) or "conv1x1" (lighter).
#' Default is "conv3x3".
#' @param useRes TRUE or FALSE. Whether to include residual connections in the
#' "double" and "dws" encoder blocks, the "double"/"dws"/"aspp" bottleneck, and the
#' four per-node decoder feature-aggregation blocks (\code{d1Blk}-\code{d4Blk}). Has
#' no effect on "convnext" blocks (always residual). Default is FALSE.
#' @param enChn Vector of 4 integers defining the number of output feature maps for
#' each of the four encoder blocks. Default is 16, 32, 64, and 128.
#' @param outChn Number of channels each skip-connection branch is projected to
#' before concatenation. Each decoder node therefore operates on 5 * outChn
#' channels. Default is 64.
#' @param btnChn Number of output feature maps from the bottleneck block. Default is 256.
#' @param useASPP Deprecated. Use \code{btnBlock = "aspp"} instead. If TRUE and
#' \code{btnBlock} is left at its default, the bottleneck is set to "aspp". Default is FALSE.
#' @param dilRates Vector of 3 values specifying the dilation rates used in the ASPP module.
#' Default is 6, 12, and 18.
#' @param dilChn Vector of 4 values specifying the number of channels to produce at each dilation
#' rate within the ASPP module. Default is 256 for each dilation rate.
#' @param negative_slope Specifies the negative slope term for leaky ReLU activation. Default is 0.01.
#' @param expRatio Inverted-bottleneck expansion ratio for "convnext" blocks. Default is 4.
#' @param useDS TRUE or FALSE. Whether or not to use deep supervision. If TRUE, four predictions are
#' made, one at each decoder block resolution, and the predictions are returned as a list object
#' containing the 4 predictions. If FALSE, only the final prediction at the original resolution is
#' returned. Default is FALSE or deep supervision is not implemented.
#' @param stageLRs Optional numeric vector of length 9 specifying a base learning
#' rate for each stage: encoder stages encoder1, encoder2, encoder3, encoder4
#' (including their cross-scale projections), the bottleneck (including its
#' decoder projections), and decoder stages d1, d2, d3, d4 (in that order).
#' Call \code{model$get_param_groups()} to obtain optimizer parameter groups.
#' Default is NULL (single learning rate).
#' @return UNet3+ model instance as torch nn_module.
#' @export
defineUNet3p <- torch::nn_module(
  classname = "UNet3p",

  # Define the constructor
  initialize = function(inChn=3,
                        nCls=2,
                        actFunc="lrelu",
                        encBlocks = "double",
                        btnBlock = "double",
                        skipProj = "conv3x3",
                        useRes = FALSE,
                        enChn = c(16,32,64,128),
                        outChn = 64,
                        btnChn = 256,
                        useASPP = FALSE,
                        dilRates=c(6,12,18),
                        dilChn=c(256,256,256,256),
                        negative_slope=0.01,
                        expRatio = 4,
                        useDS = FALSE,
                        stageLRs = NULL){

    # ---- normalise block-type / projection selectors ----
    validBlk <- c("double", "dws", "convnext")
    normBlocks <- function(spec, nm, n){
      spec <- as.character(spec)
      if(length(spec) == 1L) spec <- rep(spec, n)
      if(length(spec) != n){
        stop("defineUNet3p: '", nm, "' must be length 1 or ", n, ".")
      }
      bad <- setdiff(spec, validBlk)
      if(length(bad) > 0L){
        stop("defineUNet3p: invalid '", nm, "' value(s): ", paste(bad, collapse=", "),
             ". Valid values are 'double', 'dws', 'convnext'.")
      }
      spec
    }
    encBlocks <- normBlocks(encBlocks, "encBlocks", 4L)
    btnBlock  <- match.arg(btnBlock, c("double", "dws", "convnext", "aspp"))
    skipProj  <- match.arg(skipProj, c("conv3x3", "conv1x1"))

    # deprecated useASPP shim
    if(isTRUE(useASPP)){
      warning("defineUNet3p: 'useASPP' is deprecated; use btnBlock = \"aspp\" instead.")
      if(identical(btnBlock, "double")) btnBlock <- "aspp"
    }

    self$inChn <- inChn
    self$nCls <- nCls
    self$actFunc <- actFunc
    self$encBlocks <- encBlocks
    self$btnBlock <- btnBlock
    self$skipProj <- skipProj
    self$useRes <- useRes
    self$enChn <- enChn
    self$outChn <- outChn
    self$btnChn <- btnChn
    self$negative_slope <- negative_slope
    self$expRatio <- expRatio
    self$useDS <- useDS
    self$useASPP <- identical(btnBlock, "aspp")
    self$dilRates <- dilRates
    self$dilChn <- dilChn
    self$stageLRs <- stageLRs

    # ---- encoder / bottleneck block builder ----
    makeBlk <- function(kind, inC, outC){
      if(kind == "dws" & useRes == TRUE){
        dwsDoubleConvR(inChn=inC, outChn=outC, actFunc=actFunc, negative_slope=negative_slope)
      }else if(kind == "dws"){
        dwsDoubleConv(inChn=inC, outChn=outC, actFunc=actFunc, negative_slope=negative_slope)
      }else if(kind == "convnext"){
        doubleConvBlkCNX(inChn=inC, outChn=outC, expRatio=expRatio)
      }else if(useRes == TRUE){
        doubleConvBlkR(inChn=inC, outChn=outC, actFunc=actFunc, negative_slope=negative_slope)
      }else{
        doubleConvBlk(inChn=inC, outChn=outC, actFunc=actFunc, negative_slope=negative_slope)
      }
    }

    # ---- per-scale channel-unification projection for the full-scale skip connections ----
    # "conv3x3" matches the original UNet3+; "conv1x1" is a lighter variant.
    mkProj <- function(inC, outC){
      if(skipProj == "conv1x1"){
        featReduce(inChn=inC, outChn=outC, actFunc=actFunc, dobnAct=TRUE, negative_slope=negative_slope)
      }else{
        simpleConvBlk(inChn=inC, outChn=outC, actFunc=actFunc, negative_slope=negative_slope)
      }
    }

    self$maxP2 <- torch::nn_max_pool2d(kernel_size=2, stride=2)

    self$up2 <- torch::nn_upsample(scale_factor=2,  mode="bilinear", align_corners=TRUE)
    self$up4 <- torch::nn_upsample(scale_factor=4,  mode="bilinear", align_corners=TRUE)
    self$up8 <- torch::nn_upsample(scale_factor=8,  mode="bilinear", align_corners=TRUE)

    # Encoder blocks
    self$encoder1 <- makeBlk(encBlocks[1], inChn,    enChn[1])
    self$encoder2 <- makeBlk(encBlocks[2], enChn[1], enChn[2])
    self$encoder3 <- makeBlk(encBlocks[3], enChn[2], enChn[3])
    self$encoder4 <- makeBlk(encBlocks[4], enChn[3], enChn[4])

    # Encoder -> each decoder level projections (downsample with non-overlapping max pooling)
    self$e1d4 <- mkProj(enChn[1], outChn)
    self$e1d3 <- torch::nn_sequential(torch::nn_max_pool2d(kernel_size=2, stride=2), mkProj(enChn[1], outChn))
    self$e1d2 <- torch::nn_sequential(torch::nn_max_pool2d(kernel_size=4, stride=4), mkProj(enChn[1], outChn))
    self$e1d1 <- torch::nn_sequential(torch::nn_max_pool2d(kernel_size=8, stride=8), mkProj(enChn[1], outChn))

    self$e2d3 <- mkProj(enChn[2], outChn)
    self$e2d2 <- torch::nn_sequential(torch::nn_max_pool2d(kernel_size=2, stride=2), mkProj(enChn[2], outChn))
    self$e2d1 <- torch::nn_sequential(torch::nn_max_pool2d(kernel_size=4, stride=4), mkProj(enChn[2], outChn))

    self$e3d2 <- mkProj(enChn[3], outChn)
    self$e3d1 <- torch::nn_sequential(torch::nn_max_pool2d(kernel_size=2, stride=2), mkProj(enChn[3], outChn))

    self$e4d1 <- mkProj(enChn[4], outChn)

    # Bottleneck
    if(btnBlock == "aspp" & useRes == TRUE){
      self$btn <- geodl:::asppBlkR(inChn=enChn[4], outChn=btnChn, dilChn=dilChn,
                                   dilRates=dilRates, actFunc=actFunc, negative_slope=negative_slope)
    }else if(btnBlock == "aspp"){
      self$btn <- geodl:::asppBlk(inChn=enChn[4], outChn=btnChn, dilChn=dilChn,
                                  dilRates=dilRates, actFunc=actFunc, negative_slope=negative_slope)
    }else{
      self$btn <- makeBlk(btnBlock, enChn[4], btnChn)
    }

    # Bottleneck -> each decoder level (bilinear upsample to match resolution, then project)
    self$bd1 <- torch::nn_sequential(interpUp(sFactor=2),  mkProj(btnChn, outChn))
    self$bd2 <- torch::nn_sequential(interpUp(sFactor=4),  mkProj(btnChn, outChn))
    self$bd3 <- torch::nn_sequential(interpUp(sFactor=8),  mkProj(btnChn, outChn))
    self$bd4 <- torch::nn_sequential(interpUp(sFactor=16), mkProj(btnChn, outChn))

    # Decoder -> higher decoder level projections (bilinear upsample as needed, then project)
    self$d1d2 <- torch::nn_sequential(interpUp(sFactor=2), mkProj(5*outChn, outChn))
    self$d1d3 <- torch::nn_sequential(interpUp(sFactor=4), mkProj(5*outChn, outChn))
    self$d1d4 <- torch::nn_sequential(interpUp(sFactor=8), mkProj(5*outChn, outChn))
    self$d2d3 <- torch::nn_sequential(interpUp(sFactor=2), mkProj(5*outChn, outChn))
    self$d2d4 <- torch::nn_sequential(interpUp(sFactor=4), mkProj(5*outChn, outChn))
    self$d3d4 <- torch::nn_sequential(interpUp(sFactor=2), mkProj(5*outChn, outChn))

    # Independent processing block for each decoder node (separate learned weights per scale).
    # Always a single 3x3 conv: this is the UNet3+ feature-aggregation step, not a channel
    # projection. inChn == outChn (5*outChn) here, so the residual variant's skip path is a
    # parameter-free identity when useRes = TRUE.
    dNodeBlk <- if(useRes == TRUE) simpleConvBlkR else simpleConvBlk
    self$d1Blk <- dNodeBlk(5*outChn, 5*outChn, actFunc=actFunc, negative_slope=negative_slope)
    self$d2Blk <- dNodeBlk(5*outChn, 5*outChn, actFunc=actFunc, negative_slope=negative_slope)
    self$d3Blk <- dNodeBlk(5*outChn, 5*outChn, actFunc=actFunc, negative_slope=negative_slope)
    self$d4Blk <- dNodeBlk(5*outChn, 5*outChn, actFunc=actFunc, negative_slope=negative_slope)

    self$ch <- classifierBlk(5*outChn, nCls=nCls)

  },

  # Define the forward pass
  forward = function(x) {

    # Encoder
    x     <- self$encoder1(x)
    xe1d4 <- self$e1d4(x)
    xe1d3 <- self$e1d3(x)
    xe1d2 <- self$e1d2(x)
    xe1d1 <- self$e1d1(x)
    x <- self$maxP2(x)

    x     <- self$encoder2(x)
    xe2d3 <- self$e2d3(x)
    xe2d2 <- self$e2d2(x)
    xe2d1 <- self$e2d1(x)
    x <- self$maxP2(x)

    x     <- self$encoder3(x)
    xe3d2 <- self$e3d2(x)
    xe3d1 <- self$e3d1(x)
    x <- self$maxP2(x)

    x     <- self$encoder4(x)
    xe4d1 <- self$e4d1(x)
    x <- self$maxP2(x)

    # Bottleneck
    x    <- self$btn(x)
    xbd2 <- self$bd2(x)
    xbd3 <- self$bd3(x)
    xbd4 <- self$bd4(x)
    x    <- self$bd1(x)

    # Decoder d1 (1/8 resolution): bottleneck + all encoder scales downsampled
    d1In  <- torch::torch_cat(list(x, xe1d1, xe2d1, xe3d1, xe4d1), dim=2)
    d1Out <- self$d1Blk(d1In)
    xd1d2 <- self$d1d2(d1Out)
    xd1d3 <- self$d1d3(d1Out)
    xd1d4 <- self$d1d4(d1Out)

    # Decoder d2 (1/4 resolution): d1 upsampled + encoder scales + bottleneck
    d2In  <- torch::torch_cat(list(xd1d2, xe1d2, xe2d2, xe3d2, xbd2), dim=2)
    d2Out <- self$d2Blk(d2In)
    xd2d3 <- self$d2d3(d2Out)
    xd2d4 <- self$d2d4(d2Out)

    # Decoder d3 (1/2 resolution): d2 + d1 + encoder scales + bottleneck
    d3In  <- torch::torch_cat(list(xd2d3, xe1d3, xe2d3, xd1d3, xbd3), dim=2)
    d3Out <- self$d3Blk(d3In)
    xd3d4 <- self$d3d4(d3Out)

    # Decoder d4 (full resolution): d3 + d2 + d1 + encoder scale 1 + bottleneck
    d4In  <- torch::torch_cat(list(xd3d4, xe1d4, xd2d4, xd1d4, xbd4), dim=2)
    d4Out <- self$d4Blk(d4In)

    # Classifier head
    c4x <- self$ch(d4Out)

    if(self$useDS == TRUE){
      c3x <- self$ch(self$up2(d3Out))
      c2x <- self$ch(self$up4(d2Out))
      c1x <- self$ch(self$up8(d1Out))
      return(list(pred1=c4x, pred2=c3x, pred4=c2x, pred8=c1x))
    }else{
      return(c4x)
    }
  },

  # Keep the batch normalization statistics of frozen layers fixed
  train = function(mode = TRUE) {
    out <- super$train(mode)
    if (isTRUE(mode)) .evalFrozenBN(self)
    invisible(out)
  },

  get_param_groups = function(stageLRs = self$stageLRs) {
    if (is.null(stageLRs)) {
      return(list(list(params = unname(self$parameters))))
    }
    if (length(stageLRs) != 9L) {
      stop("stageLRs must be a numeric vector of length 9 for defineUNet3p: ",
           "encoder stages encoder1-encoder4, bottleneck, decoder stages d1-d4")
    }
    list(
      list(params = .collect_params(self$encoder1, self$e1d4, self$e1d3,
                                    self$e1d2, self$e1d1),                        lr = stageLRs[1]),
      list(params = .collect_params(self$encoder2, self$e2d3, self$e2d2,
                                    self$e2d1),                                   lr = stageLRs[2]),
      list(params = .collect_params(self$encoder3, self$e3d2, self$e3d1),         lr = stageLRs[3]),
      list(params = .collect_params(self$encoder4, self$e4d1),                    lr = stageLRs[4]),
      list(params = .collect_params(self$btn, self$bd1, self$bd2, self$bd3,
                                    self$bd4),                                    lr = stageLRs[5]),
      list(params = .collect_params(self$d1Blk, self$d1d2, self$d1d3,
                                    self$d1d4),                                   lr = stageLRs[6]),
      list(params = .collect_params(self$d2Blk, self$d2d3, self$d2d4),           lr = stageLRs[7]),
      list(params = .collect_params(self$d3Blk, self$d3d4),                      lr = stageLRs[8]),
      list(params = .collect_params(self$d4Blk, self$ch),                        lr = stageLRs[9])
    )
  },

  load_weights = function(path, encoderOnly = FALSE, freezeEncoder = FALSE) {
    state <- torch::torch_load(path)
    if (encoderOnly) {
      pfx  <- c("encoder1.", "encoder2.", "encoder3.", "encoder4.",
                "e1d4.", "e1d3.", "e1d2.", "e1d1.",
                "e2d3.", "e2d2.", "e2d1.",
                "e3d2.", "e3d1.", "e4d1.")
      .loadPartialState(self, state, pfx)
    } else {
      self$load_state_dict(state)
    }
    if (freezeEncoder) self$freeze_encoder(TRUE)
    invisible(self)
  },

  freeze_encoder = function(freeze = TRUE) {
    mods <- list(self$encoder1, self$encoder2, self$encoder3, self$encoder4,
                 self$e1d4, self$e1d3, self$e1d2, self$e1d1,
                 self$e2d3, self$e2d2, self$e2d1,
                 self$e3d2, self$e3d1, self$e4d1)
    for (mod in mods) for (p in mod$parameters) p$requires_grad_(!freeze)
    invisible(self)
  }
)





#' Define a UNet model with an EfficientNet-B2 encoder
#'
#' Define a UNet architecture for geospatial semantic segmentation with an EfficientNet-B2 backbone.
#'
#' Define a UNet architecture with an EfficientNet-B2 backbone or encoder. The architecture
#' has 5 encoder blocks (e1-e5), a bottleneck, and 5 decoder blocks (d1-d5). The final decoder
#' block (d5) uses the original input image as its skip connection, matching the design of
#' \code{defineMobileUNet}. The user can load ImageNet weights, apply averaged ImageNet weights
#' when the input channel count differs from 3, replace the bottleneck with an ASPP module,
#' add attention gates along the skip connections, freeze the encoder, and enable deep
#' supervision.
#'
#' The model instance has the following methods:
#' \itemize{
#'   \item \code{load_weights(path, encoderOnly = FALSE, freezeEncoder = FALSE)} loads a saved state dictionary (e.g.,
#'         a file written by \code{\link{callback_save_model_state_dict}}) into the full model or only the encoder.
#'   \item \code{freeze_encoder(freeze = TRUE)} freezes or unfreezes the encoder.
#'   \item \code{get_param_groups(stageLRs)} returns optimizer parameter groups with a learning rate for each stage.
#' }
#'
#' @param inChn Number of input channels or predictor variables. Default is 3.
#' @param nCls Number of classes being differentiated. For a binary classification,
#' this can be either 1 or 2. If 2, the problem is treated as a multiclass problem,
#' and a multiclass loss metric should be used. Default is 3.
#' @param pretrainedEncoder TRUE or FALSE. Whether or not to initialize using pre-trained
#' ImageNet weights for the EfficientNet-B2 encoder. Default is TRUE.
#' @param freezeEncoder TRUE or FALSE. Whether or not to freeze the encoder during training.
#' The default is FALSE. If TRUE, only the decoder component is trained.
#' @param avgImNetWeights TRUE or FALSE. If three predictor variables are provided and
#' ImageNet weights are used, whether to average the stem weights (TRUE) or use the original weights (FALSE).
#' If the input has more or fewer than 3 channels, the stem weights are always averaged
#' regardless of this argument. Default is FALSE.
#' @param actFunc Defines the activation function used in the decoder and bottleneck (note
#' that EfficientNet-B2 encoder layers are not impacted; they use SiLU internally). "relu" =
#' rectified linear unit (ReLU); "lrelu" = leaky ReLU; "swish" = SiLU/swish; "gelu" = GELU.
#' Default is "relu".
#' @param useAttn TRUE or FALSE. Whether to add attention gates along the skip connections.
#' Default is FALSE.
#' @param useASPP TRUE or FALSE. Whether to replace the sequential bottleneck (EfficientNet-B2
#' stages 6-8) with an Atrous Spatial Pyramid Pooling (ASPP) module. If TRUE, the ASPP output
#' channel count is set by \code{btnChn}. Default is FALSE.
#' @param useDS TRUE or FALSE. Whether or not to use deep supervision. If TRUE, four
#' predictions are made, one at each of the four largest decoder block resolutions, and
#' the predictions are returned as a list object containing the 4 predictions. If FALSE,
#' only the final prediction at the original resolution is returned. Default is FALSE.
#' @param dcChn Vector of 5 integers defining the number of output feature maps for each
#' of the 5 decoder blocks. Default is 256, 128, 64, 32, and 16.
#' @param btnChn Number of output channels from the ASPP bottleneck when \code{useASPP = TRUE}.
#' Ignored when \code{useASPP = FALSE} (the sequential bottleneck always outputs 352 channels).
#' Default is 256.
#' @param dilRates Vector of 3 dilation rates for the ASPP module. Default is 6, 12, and 18.
#' @param dilChn Vector of 4 channel counts for each ASPP branch. Default is 256 for each.
#' @param negative_slope If \code{actFunc = "lrelu"}, specifies the negative slope term.
#' Default is 0.01.
#' @param stageLRs Optional numeric vector of length 11 specifying a base learning rate for
#' each stage: encoder stages e1, e2, e3, e4, e5, the bottleneck, and decoder stages d1, d2,
#' d3, d4, d5 (in that order). Call \code{model$get_param_groups()} to obtain optimizer
#' parameter groups with per-stage learning rates. Default is NULL (single learning rate).
#' @return EfficientUNetB2 model instance as torch nn_module.
#' @export
defineEfficientUNetB2 <- torch::nn_module(
  "EfficientUNetB2",

  initialize = function(inChn             = 3,
                        nCls              = 3,
                        pretrainedEncoder = TRUE,
                        freezeEncoder     = FALSE,
                        avgImNetWeights   = FALSE,
                        actFunc           = "relu",
                        useAttn           = FALSE,
                        useASPP           = FALSE,
                        useDS             = FALSE,
                        dcChn             = c(256, 128, 64, 32, 16),
                        btnChn            = 256,
                        dilRates          = c(6, 12, 18),
                        dilChn            = c(256, 256, 256, 256),
                        negative_slope    = 0.01,
                        stageLRs          = NULL) {

    # Store settings
    self$inChn             <- inChn
    self$nCls              <- nCls
    self$pretrainedEncoder <- pretrainedEncoder
    self$freezeEncoder     <- freezeEncoder
    self$avgImNetWeights   <- avgImNetWeights
    self$actFunc           <- actFunc
    self$useAttn           <- useAttn
    self$useASPP           <- useASPP
    self$useDS             <- useDS
    self$dcChn             <- dcChn
    self$btnChn            <- btnChn
    self$stageLRs          <- stageLRs

    # --------------------------------------------------
    # EfficientNet-B2 backbone
    # --------------------------------------------------
    self$base_model <- torchvision::model_efficientnet_b2(
      pretrained = pretrainedEncoder
    )

    # --------------------------------------------------
    # Handle input channels / ImageNet weight averaging
    # --------------------------------------------------
    orig_conv <- self$base_model$features[[1]][[1]]
    orig_in   <- orig_conv$in_channels

    if (avgImNetWeights || inChn != orig_in) {
      old_w  <- orig_conv$weight
      mean_w <- old_w$mean(dim = 2L, keepdim = TRUE)
      out_ch <- old_w$size(1L)
      k_h    <- old_w$size(3L)
      k_w    <- old_w$size(4L)
      new_w  <- mean_w$expand(c(out_ch, inChn, k_h, k_w))

      new_conv <- torch::nn_conv2d(
        in_channels  = inChn,
        out_channels = out_ch,
        kernel_size  = c(k_h, k_w),
        stride       = orig_conv$stride,
        padding      = orig_conv$padding,
        bias         = !is.null(orig_conv$bias)
      )
      new_conv$weight <- torch::nn_parameter(new_w$detach()$clone())

      orig_bn  <- self$base_model$features[[1]][[2]]
      orig_act <- self$base_model$features[[1]][[3]]
      # Assigning to a single element of an nn_sequential has no effect, so rebuild it
      n_feats  <- length(self$base_model$features)
      features <- lapply(seq_len(n_feats), function(i) self$base_model$features[[i]])
      features[[1]] <- torch::nn_sequential(new_conv, orig_bn, orig_act)
      self$base_model$features <- do.call(torch::nn_sequential, features)

      message("First conv rebuilt: weight size is now ",
              paste(self$base_model$features[[1]][[1]]$weight$size(), collapse = " "))
    }

    # --------------------------------------------------
    # Optionally freeze encoder
    # --------------------------------------------------
    if (freezeEncoder) {
      for (p in self$base_model$parameters) p$requires_grad_(FALSE)
    }

    # --------------------------------------------------
    # Encoder blocks  (e1 = stem /2, e5 = deepest stage /16)
    # --------------------------------------------------
    self$e1  <- torch::nn_sequential(self$base_model$features[[1]])
    self$e2  <- torch::nn_sequential(self$base_model$features[[2]])
    self$e3  <- torch::nn_sequential(self$base_model$features[[3]])
    self$e4  <- torch::nn_sequential(self$base_model$features[[4]])
    self$e5  <- torch::nn_sequential(self$base_model$features[[5]])

    # Encoder output widths for EfficientNet-B2 stages 1-5
    self$encChn <- c(32L, 16L, 24L, 48L, 88L)

    # --------------------------------------------------
    # Bottleneck: sequential stages 6-8 or ASPP
    # --------------------------------------------------
    # When useASPP = FALSE the sequential btn always outputs 352 ch (EfficientNet-B2 stage 8).
    btn_out_chn <- if (useASPP) btnChn else 352L

    if (useASPP) {
      # Pool to H/32, the resolution at which the decoder expects the bottleneck
      self$btn <- torch::nn_sequential(
        torch::nn_max_pool2d(kernel_size = 2, stride = 2),
        geodl:::asppBlkR(
          inChn          = self$encChn[5],
          outChn         = btnChn,
          dilChn         = dilChn,
          dilRates       = dilRates,
          actFunc        = actFunc,
          negative_slope = negative_slope
        )
      )
    } else {
      self$btn <- torch::nn_sequential(self$base_model$features[6:8])
    }

    # --------------------------------------------------
    # Decoder up-conv blocks
    # --------------------------------------------------
    self$dUp1 <- geodl:::upConvBlk(btn_out_chn, btn_out_chn)
    self$dUp2 <- geodl:::upConvBlk(dcChn[1],    dcChn[1])
    self$dUp3 <- geodl:::upConvBlk(dcChn[2],    dcChn[2])
    self$dUp4 <- geodl:::upConvBlk(dcChn[3],    dcChn[3])
    self$dUp5 <- geodl:::upConvBlk(dcChn[4],    dcChn[4])

    # Decoder conv blocks.
    # d5 skips from the original input x (H x W, inChn channels), not from e1x (H/2).
    # This mirrors defineMobileUNet's identity e1 stage and avoids a spatial mismatch.
    self$d1 <- geodl:::doubleConvBlk(btn_out_chn      + self$encChn[5], dcChn[1], actFunc, negative_slope)
    self$d2 <- geodl:::doubleConvBlk(dcChn[1]         + self$encChn[4], dcChn[2], actFunc, negative_slope)
    self$d3 <- geodl:::doubleConvBlk(dcChn[2]         + self$encChn[3], dcChn[3], actFunc, negative_slope)
    self$d4 <- geodl:::doubleConvBlk(dcChn[3]         + self$encChn[2], dcChn[4], actFunc, negative_slope)
    self$d5 <- geodl:::doubleConvBlk(dcChn[4]         + inChn,          dcChn[5], actFunc, negative_slope)

    # --------------------------------------------------
    # Optional attention gates (one per skip connection)
    # --------------------------------------------------
    if (useAttn) {
      self$ag5 <- geodl:::attnBlk(self$encChn[5], btn_out_chn)  # e5x (H/16) gated by btnx (H/32)
      self$ag4 <- geodl:::attnBlk(self$encChn[4], dcChn[1])     # e4x (H/8)  gated by d1x  (H/16)
      self$ag3 <- geodl:::attnBlk(self$encChn[3], dcChn[2])     # e3x (H/4)  gated by d2x  (H/8)
      self$ag2 <- geodl:::attnBlk(self$encChn[2], dcChn[3])     # e2x (H/2)  gated by d3x  (H/4)
      self$ag1 <- geodl:::attnBlk(inChn,          dcChn[4])     # x   (H)    gated by d4x  (H/2)
    }

    # --------------------------------------------------
    # Classifier and optional deep-supervision heads
    # --------------------------------------------------
    self$c4 <- geodl:::classifierBlk(dcChn[5], nCls)

    if (useDS) {
      self$upSamp2 <- torch::nn_upsample(scale_factor = 2, mode = "bilinear", align_corners = TRUE)
      self$upSamp4 <- torch::nn_upsample(scale_factor = 4, mode = "bilinear", align_corners = TRUE)
      self$upSamp8 <- torch::nn_upsample(scale_factor = 8, mode = "bilinear", align_corners = TRUE)
      self$c3 <- geodl:::classifierBlk(dcChn[4], nCls)
      self$c2 <- geodl:::classifierBlk(dcChn[3], nCls)
      self$c1 <- geodl:::classifierBlk(dcChn[2], nCls)
    }
  },

  forward = function(x) {

    e1x  <- self$e1(x)
    e2x  <- self$e2(e1x)
    e3x  <- self$e3(e2x)
    e4x  <- self$e4(e3x)
    e5x  <- self$e5(e4x)
    btnx <- self$btn(e5x)

    if (self$useAttn) e5x <- self$ag5(e5x, btnx)
    d1x <- self$d1(torch::torch_cat(list(self$dUp1(btnx), e5x), dim = 2))

    if (self$useAttn) e4x <- self$ag4(e4x, d1x)
    d2x <- self$d2(torch::torch_cat(list(self$dUp2(d1x), e4x), dim = 2))

    if (self$useAttn) e3x <- self$ag3(e3x, d2x)
    d3x <- self$d3(torch::torch_cat(list(self$dUp3(d2x), e3x), dim = 2))

    if (self$useAttn) e2x <- self$ag2(e2x, d3x)
    d4x <- self$d4(torch::torch_cat(list(self$dUp4(d3x), e2x), dim = 2))

    if (self$useAttn) x <- self$ag1(x, d4x)
    d5x <- self$d5(torch::torch_cat(list(self$dUp5(d4x), x), dim = 2))

    c4x <- self$c4(d5x)

    if (self$useDS) {
      u2 <- self$upSamp2(d4x); u4 <- self$upSamp4(d3x); u8 <- self$upSamp8(d2x)
      c3x <- self$c3(u2); c2x <- self$c2(u4); c1x <- self$c1(u8)
      return(list(pred1=c4x, pred2=c3x, pred4=c2x, pred8=c1x))
    } else {
      return(c4x)
    }
  },

  # Keep the batch normalization statistics of frozen layers fixed
  train = function(mode = TRUE) {
    out <- super$train(mode)
    if (isTRUE(mode)) .evalFrozenBN(self)
    invisible(out)
  },

  get_param_groups = function(stageLRs = self$stageLRs) {
    if (is.null(stageLRs)) {
      return(list(list(params = unname(self$parameters))))
    }
    if (length(stageLRs) != 11L) {
      stop("stageLRs must be a numeric vector of length 11 for defineEfficientUNetB2: ",
           "encoder stages e1-e5, bottleneck, decoder stages d1-d5")
    }
    list(
      list(params = .collect_params(self$e1),  lr = stageLRs[1]),
      list(params = .collect_params(self$e2),  lr = stageLRs[2]),
      list(params = .collect_params(self$e3),  lr = stageLRs[3]),
      list(params = .collect_params(self$e4),  lr = stageLRs[4]),
      list(params = .collect_params(self$e5),  lr = stageLRs[5]),
      list(params = .collect_params(self$btn), lr = stageLRs[6]),
      list(params = .collect_params(self$dUp1, self$d1,
                                    if (self$useAttn) self$ag5),             lr = stageLRs[7]),
      list(params = .collect_params(self$dUp2, self$d2,
                                    if (self$useAttn) self$ag4),             lr = stageLRs[8]),
      list(params = .collect_params(self$dUp3, self$d3,
                                    if (self$useAttn) self$ag3),             lr = stageLRs[9]),
      list(params = .collect_params(self$dUp4, self$d4,
                                    if (self$useAttn) self$ag2),             lr = stageLRs[10]),
      list(params = .collect_params(self$dUp5, self$d5,
                                    if (self$useAttn) self$ag1,
                                    self$c4,
                                    if (self$useDS) self$c1,
                                    if (self$useDS) self$c2,
                                    if (self$useDS) self$c3),                lr = stageLRs[11])
    )
  },

  load_weights = function(path, encoderOnly = FALSE, freezeEncoder = FALSE) {
    state <- torch::torch_load(path)
    if (encoderOnly) {
      pfx  <- c("e1.", "e2.", "e3.", "e4.", "e5.")
      .loadPartialState(self, state, pfx)
    } else {
      self$load_state_dict(state)
    }
    if (freezeEncoder) self$freeze_encoder(TRUE)
    invisible(self)
  },

  freeze_encoder = function(freeze = TRUE) {
    for (mod in list(self$e1, self$e2, self$e3, self$e4, self$e5))
      for (p in mod$parameters) if (p$is_leaf) p$requires_grad_(!freeze)
    invisible(self)
  }
)



#' Define a DeepLabv3+-style model
#'
#' Define a DeepLabv3+-style encoder-ASPP-decoder architecture for geospatial
#' semantic segmentation.
#'
#' Define an architecture with a custom 4-block encoder, an atrous spatial pyramid
#' pooling (ASPP) module, and a lightweight decoder that fuses high-level ASPP
#' features with low-level encoder features. The decoder uses a single skip
#' connection from the third encoder block (stride 4) and upsamples the ASPP
#' output (stride 16) 4x before fusion, then upsamples 4x again to reach the
#' original resolution. This is only loosely based on DeepLabv3+: the encoder is a
#' plain convolutional network downsampled with max pooling rather than an atrous
#' backbone, so the name is deliberately generic.
#'
#' Each of the four encoder blocks and the single decoder block can independently
#' use one of three block implementations via \code{encBlocks} and \code{decBlock}:
#' \itemize{
#'   \item \code{"double"} - the standard double 3x3 convolution block (default).
#'         Becomes a residual double convolution block when \code{useRes = TRUE}.
#'   \item \code{"dws"} - a double convolution block whose second 3x3 convolution
#'         is replaced with a depthwise separable convolution (\code{dwsDoubleConv}).
#'         Becomes a residual variant (\code{dwsDoubleConvR}) when \code{useRes = TRUE}.
#'   \item \code{"convnext"} - a ConvNeXt-style block (\code{doubleConvBlkCNX});
#'         always residual and always GELU, so \code{useRes} and \code{actFunc} do
#'         not affect these blocks.
#' }
#'
#' The overall encoder-ASPP-decoder structure is inspired by:
#'
#' Chen, L.C., Zhu, Y., Papandreou, G., Schroff, F. and Adam, H., 2018.
#' Encoder-decoder with atrous separable convolution for semantic image
#' segmentation. In Proceedings of the European Conference on Computer Vision
#' (ECCV) (pp. 801-818).
#'
#' @param inChn Number of channels, bands, or predictor variables in the input
#' image or raster data. Default is 3.
#' @param nCls Number of classes being differentiated. For a binary classification,
#' this can be either 1 or 2. If 2, the problem is treated as a multiclass problem,
#' and a multiclass loss metric should be used. Default is 3.
#' @param actFunc Defines activation function to use throughout the network for the
#' non-ConvNeXt blocks. "relu" = rectified linear unit (ReLU); "lrelu" = leaky ReLU;
#' "swish" = swish; "gelu" = GELU. Default is "relu".
#' @param encBlocks Block implementation for the four encoder blocks. Either a
#' single value applied to all four blocks or a length-4 character vector, with
#' entries "double", "dws", or "convnext". Default is "double".
#' @param decBlock Block implementation for the decoder fusion block: "double",
#' "dws", or "convnext". Default is "double".
#' @param useRes TRUE or FALSE. Whether to include residual connections in the
#' "double" and "dws" encoder and decoder blocks. Has no effect on "convnext"
#' blocks (always residual). Default is FALSE.
#' @param enChn Vector of 4 integers defining the number of output feature maps for
#' each of the four encoder blocks. Default is 16, 32, 64, and 128.
#' @param btnChn Number of output feature maps from the ASPP module. Default is 256.
#' @param lowLevelChn Number of channels to project the low-level encoder features
#' (from the third encoder block at stride 4) to before fusing with the upsampled
#' ASPP output. Default is 48.
#' @param dcChn Number of output feature maps from the decoder convolution block.
#' Default is 256.
#' @param dilRates Vector of 3 values specifying the dilation rates used in the ASPP
#' module. Default is 6, 12, and 18.
#' @param dilChn Vector of 4 values specifying the number of channels to produce at
#' each dilation rate within the ASPP module. Default is 256 for each.
#' @param negative_slope If actFunc = "lrelu", specifies the negative slope term.
#' Default is 0.01.
#' @param expRatio Inverted-bottleneck expansion ratio for "convnext" blocks. Default is 4.
#' @return DLab model instance as torch nn_module.
#' @export
defineDLab <- torch::nn_module(
  "DLab",

  initialize = function(inChn          = 3,
                        nCls           = 3,
                        actFunc        = "relu",
                        encBlocks      = "double",
                        decBlock       = "double",
                        useRes         = FALSE,
                        enChn          = c(16, 32, 64, 128),
                        btnChn         = 256,
                        lowLevelChn    = 48,
                        dcChn          = 256,
                        dilRates       = c(6, 12, 18),
                        dilChn         = c(256, 256, 256, 256),
                        negative_slope = 0.01,
                        expRatio       = 4) {

    # ---- normalise block-type selectors ----
    validBlk <- c("double", "dws", "convnext")
    normBlocks <- function(spec, nm, n){
      spec <- as.character(spec)
      if(length(spec) == 1L) spec <- rep(spec, n)
      if(length(spec) != n){
        stop("defineDLab: '", nm, "' must be length 1 or ", n, ".")
      }
      bad <- setdiff(spec, validBlk)
      if(length(bad) > 0L){
        stop("defineDLab: invalid '", nm, "' value(s): ", paste(bad, collapse=", "),
             ". Valid values are 'double', 'dws', 'convnext'.")
      }
      spec
    }
    encBlocks <- normBlocks(encBlocks, "encBlocks", 4L)
    decBlock  <- normBlocks(decBlock,  "decBlock",  1L)

    self$actFunc        <- actFunc
    self$useRes         <- useRes
    self$inChn          <- inChn
    self$nCls           <- nCls
    self$encBlocks      <- encBlocks
    self$decBlock       <- decBlock
    self$enChn          <- enChn
    self$btnChn         <- btnChn
    self$lowLevelChn    <- lowLevelChn
    self$dcChn          <- dcChn
    self$dilRates       <- dilRates
    self$dilChn         <- dilChn
    self$negative_slope <- negative_slope
    self$expRatio       <- expRatio

    # ---- block builder ----
    makeBlk <- function(kind, inC, outC){
      if(kind == "dws" & useRes == TRUE){
        geodl:::dwsDoubleConvR(inChn = inC, outChn = outC,
                               actFunc = actFunc, negative_slope = negative_slope)
      }else if(kind == "dws"){
        geodl:::dwsDoubleConv(inChn = inC, outChn = outC,
                              actFunc = actFunc, negative_slope = negative_slope)
      }else if(kind == "convnext"){
        geodl:::doubleConvBlkCNX(inChn = inC, outChn = outC, expRatio = expRatio)
      }else if(useRes == TRUE){
        geodl:::doubleConvBlkR(inChn = inC, outChn = outC,
                               actFunc = actFunc, negative_slope = negative_slope)
      }else{
        geodl:::doubleConvBlk(inChn = inC, outChn = outC,
                              actFunc = actFunc, negative_slope = negative_slope)
      }
    }

    # Encoder: 4 blocks each followed by 2x max-pool downsampling (total stride 16)
    self$e1  <- makeBlk(encBlocks[1], inChn,    enChn[1])
    self$e2  <- makeBlk(encBlocks[2], enChn[1], enChn[2])
    self$e3  <- makeBlk(encBlocks[3], enChn[2], enChn[3])
    self$e4  <- makeBlk(encBlocks[4], enChn[3], enChn[4])

    # Decoder fusion block
    self$dec <- makeBlk(decBlock[1], btnChn + lowLevelChn, dcChn)

    # ASPP bottleneck at stride 16
    self$aspp <- geodl:::asppBlk(inChn    = enChn[4],
                                  outChn  = btnChn,
                                  dilChn  = dilChn,
                                  dilRates = dilRates,
                                  actFunc  = actFunc,
                                  negative_slope = negative_slope)

    # 1x1 projection of low-level features (e3 at stride 4) to lowLevelChn channels
    self$lowLevelProj <- geodl:::featReduce(inChn   = enChn[3],
                                             outChn = lowLevelChn,
                                             actFunc = actFunc,
                                             dobnAct = TRUE,
                                             negative_slope = negative_slope)

    # Classification head
    self$cls <- geodl:::classifierBlk(inChn = dcChn,
                                       nCls  = nCls)
  },

  # Keep the batch normalization statistics of frozen layers fixed
  train = function(mode = TRUE) {
    out <- super$train(mode)
    if (isTRUE(mode)) .evalFrozenBN(self)
    invisible(out)
  },

  forward = function(x) {

    # Encoder path
    e1x   <- self$e1(x)
    e1xMP <- torch::nnf_max_pool2d(e1x, kernel_size = c(2,2), stride = 2, padding = 0)

    e2x   <- self$e2(e1xMP)
    e2xMP <- torch::nnf_max_pool2d(e2x, kernel_size = c(2,2), stride = 2, padding = 0)

    e3x   <- self$e3(e2xMP)                                                         # stride 4 (low-level)
    e3xMP <- torch::nnf_max_pool2d(e3x, kernel_size = c(2,2), stride = 2, padding = 0)

    e4x   <- self$e4(e3xMP)
    e4xMP <- torch::nnf_max_pool2d(e4x, kernel_size = c(2,2), stride = 2, padding = 0)

    # ASPP at stride 16
    asppOut <- self$aspp(e4xMP)

    # Upsample ASPP output 4x: stride 16 -> stride 4
    asppUp <- torch::nnf_interpolate(asppOut,
                                     scale_factor  = 4,
                                     mode          = "bilinear",
                                     align_corners = TRUE)

    # Project low-level features and fuse with upsampled ASPP output
    lowLevel <- self$lowLevelProj(e3x)
    fused    <- torch::torch_cat(list(asppUp, lowLevel), dim = 2)

    # Decoder convolutions
    decOut <- self$dec(fused)

    # Upsample 4x: stride 4 -> original resolution
    out <- torch::nnf_interpolate(decOut,
                                   scale_factor  = 4,
                                   mode          = "bilinear",
                                   align_corners = TRUE)

    # Classification
    out <- self$cls(out)

    return(out)
  }
)
