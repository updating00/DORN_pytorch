# DORN
### Update
The entire codebase has been updated, and some layers and loss functions have been reimplemented to make it running fast and using less memory. This respository only contains the core code of DORN model. The whole code will be saved in [SupervisedDepthPrediction](https://github.com/dontLoveBugs/SupervisedDepthPrediction).


### Introduction
This is a PyTorch implementation of [Deep Ordinal Regression Network for Monocular Depth Estimation](http://arxiv.org/abs/1806.02446). 

### Depth Offset / Ordinal Design
- The `DepthPredModel` stacks a ResNet-101 backbone (dilated, three convs in the stem) with a scene-understanding head: a full-image encoder branch plus four atrous branches (rates controlled by `pyramid`). Their outputs are concatenated and projected to `2 * ord_num` channels, giving two logits per depth interval that answer “is depth > threshold k?” This binary layout is the depth-offset (ordinal) representation.
- The `OrdinalRegressionLayer` groups every two channels into one interval, applies softmax, and counts how many intervals have probability > 0.5 to form the ordinal label. `gamma` and `beta` then map the label back to metric depth via SID or uniform discretization; the midpoint of each bin is used as the offset depth estimate.
- Reasonable design choices: keep ample context (full-image pooling + ASPP) so offsets respect global geometry; pick `ord_num` to match dataset range (e.g., ~80–90 bins for KITTI 80 m, fewer for indoor); set `kernel_size`/`pyramid` to cover at least the coarsest spatial stride; and retain dropout in the head to stabilize the many binary classifiers.

### Pretrained Model
The resnet backbone of DORN, which has three conv in first conv layer, is different from original resnet. The pretrained model of the resnet backbone can download from [MIT imagenet pretrained resnet101](http://sceneparsing.csail.mit.edu/model/pretrained_resnet/resnet101-imagenet.pth).

### Datasets

#### NYU Depth V2
Not Implemented.
 
#### KITTI
According to [the pull request](https://github.com/dontLoveBugs/DORN_pytorch/pull/19), we should move away from eigen split and switch to [kiiti depth benchmark](http://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_completion). More details, please see [SupervisedDepthPrediction](https://github.com/dontLoveBugs/SupervisedDepthPrediction).
