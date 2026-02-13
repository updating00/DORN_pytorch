# DORN
### Update
The entire codebase has been updated, and some layers and loss functions have been reimplemented to make it running fast and using less memory. This respository only contains the core code of DORN model. The whole code will be saved in [SupervisedDepthPrediction](https://github.com/dontLoveBugs/SupervisedDepthPrediction).


### Introduction
This is a PyTorch implementation of [Deep Ordinal Regression Network for Monocular Depth Estimation](http://arxiv.org/abs/1806.02446). 

### Yaw Angle Prediction Extension (偏航角预测扩展)
**NEW**: This repository now includes an adaptation of DORN for **yaw angle prediction**. Unlike depth estimation, yaw angles are cyclic (wrapping around at ±π), requiring special handling in the ordinal regression framework.

**Key Features**:
- Cyclic-aware ordinal regression for yaw angles
- Uniform circular discretization instead of SID
- Angle normalization for handling wrap-around
- Same backbone and architecture as DORN

**Quick Start**:
```python
from dorn.models.yaw_dorn import YawPredModel
import torch
import numpy as np

# Create model for yaw prediction
model = YawPredModel(
    ord_num=90,           # 90 angle bins (4° precision)
    min_angle=-np.pi,     # -180°
    max_angle=np.pi,      # +180°
    input_size=(385, 513),
    pretrained=True
)

# Training
model.train()
image = torch.randn(4, 3, 385, 513)
target_yaw = torch.randn(4, 385, 513) * np.pi
loss = model(image, target_yaw)

# Inference
model.eval()
predicted_yaw = model.predict_yaw(image)
```

For detailed documentation, see [YAW_DESIGN.md](YAW_DESIGN.md) (中英文文档).

**Example**: Run `python example_yaw_prediction.py` to see demos.

### Pretrained Model
The resnet backbone of DORN, which has three conv in first conv layer, is different from original resnet. The pretrained model of the resnet backbone can download from [MIT imagenet pretrained resnet101](http://sceneparsing.csail.mit.edu/model/pretrained_resnet/resnet101-imagenet.pth).

### Datasets

#### NYU Depth V2
Not Implemented.
 
#### KITTI
According to [the pull request](https://github.com/dontLoveBugs/DORN_pytorch/pull/19), we should move away from eigen split and switch to [kiiti depth benchmark](http://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_completion). More details, please see [SupervisedDepthPrediction](https://github.com/dontLoveBugs/SupervisedDepthPrediction).

