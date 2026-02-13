# DORN for Yaw Angle Prediction (偏航角预测)

## 概述 (Overview)

本文档说明如何将DORN（深度序数回归网络）算法从深度估计适配到偏航角（yaw angle）预测。

This document explains how to adapt the DORN (Deep Ordinal Regression Network) algorithm from depth estimation to yaw angle prediction.

## 问题分析 (Problem Analysis)

### 深度与偏航角的差异 (Depth vs. Yaw Differences)

| 特性 (Property) | 深度 (Depth) | 偏航角 (Yaw) |
|----------------|--------------|--------------|
| 取值范围 (Range) | [0, β] (例如 0-80m) | [-π, π] 或 [0, 2π] |
| 单调性 (Monotonicity) | 单调递增 (Monotonic) | 循环 (Cyclic) |
| 边界行为 (Boundary) | 有明确的最小/最大值 | 循环：-π ≡ π |
| 离散化 (Discretization) | SID或线性 (SID or Linear) | 均匀圆周分割 (Uniform circular) |

## 设计方案 (Design Solution)

### 1. 循环离散化 (Cyclic Discretization)

对于偏航角，我们采用**均匀圆周离散化**：

For yaw angles, we use **uniform circular discretization**:

```python
# 将角度范围 [-π, π] 均匀分成 ord_num 个区间
# Divide the angle range [-π, π] uniformly into ord_num bins
bin_width = 2π / ord_num
bin_i = min_angle + (i + 0.5) * bin_width  # i = 0, 1, ..., ord_num-1
```

**优势 (Advantages)**:
- 保持角度的循环性质 (Preserves cyclic nature of angles)
- 所有方向均匀离散化 (Uniform discretization across all directions)
- 边界处理自然 (Natural boundary handling)

### 2. 角度归一化 (Angle Normalization)

处理循环边界需要归一化：

Handle cyclic boundaries with normalization:

```python
def normalize_angle(angle):
    """将角度归一化到 [-π, π) 范围"""
    normalized = (angle + π) % (2π) - π
    return normalized
```

**用途 (Usage)**:
- 训练时归一化目标角度 (Normalize target angles during training)
- 预测时确保输出在有效范围内 (Ensure output is in valid range during prediction)

### 3. 序数回归损失 (Ordinal Regression Loss)

适配循环性质的序数回归：

Ordinal regression adapted for cyclic nature:

```python
# 创建序数标签 (Create ordinal labels)
label = (angle - min_angle) / angle_range * ord_num
label = clamp(label, 0, ord_num - 1)

# 二元编码：每个bin预测角度是否大于该bin的阈值
# Binary encoding: each bin predicts if angle > bin threshold
ord_c0[mask > label] = 0  # P(angle > threshold)
ord_c1 = 1 - ord_c0        # P(angle <= threshold)
```

### 4. 从标签到角度 (Label to Angle Conversion)

预测时将序数标签转换回角度：

Convert ordinal labels back to angles during prediction:

```python
# 计算bin中心角度
# Compute bin center angle
yaw = min_angle + (label + 0.5) * (angle_range / ord_num)
```

## 使用示例 (Usage Example)

### 基本使用 (Basic Usage)

```python
import torch
import numpy as np
from dorn.models.yaw_dorn import YawPredModel

# 创建模型 (Create model)
model = YawPredModel(
    ord_num=90,           # 90个角度区间 (90 angle bins)
    min_angle=-np.pi,     # 最小角度：-π
    max_angle=np.pi,      # 最大角度：π
    input_size=(385, 513),
    pretrained=True
)

# 训练 (Training)
model.train()
image = torch.randn(4, 3, 385, 513)  # Batch of 4 images
target_yaw = torch.randn(4, 385, 513) * np.pi  # Target yaw angles
loss = model(image, target_yaw)
loss.backward()

# 推理 (Inference)
model.eval()
with torch.no_grad():
    output = model(image)
    predicted_yaw = output["target"][0]  # Shape: (4, 385, 513)
    probabilities = output["prob"][0]     # Shape: (4, 90, 385, 513)
    
# 或使用便捷方法 (Or use convenience method)
yaw = model.predict_yaw(image)
```

### 高级配置 (Advanced Configuration)

```python
# 使用度数而非弧度 (Use degrees instead of radians)
model_deg = YawPredModel(
    ord_num=180,          # 更多区间以获得更高精度 (More bins for higher precision)
    min_angle=-180,
    max_angle=180,
    input_size=(385, 513)
)

# 处理不同角度范围 (Handle different angle ranges)
# 例如：[0, 2π]
model_0_2pi = YawPredModel(
    ord_num=90,
    min_angle=0,
    max_angle=2 * np.pi
)
```

## 关键设计决策 (Key Design Decisions)

### 1. 为什么使用均匀离散化？(Why Uniform Discretization?)

**深度 (Depth)**: 使用SID（Spacing Increasing Discretization）因为：
- 近处需要更高精度 (Higher precision needed for nearby objects)
- 远处精度要求较低 (Lower precision sufficient for distant objects)

**偏航角 (Yaw)**: 使用均匀离散化因为：
- 所有方向同等重要 (All directions equally important)
- 循环性质要求对称处理 (Cyclic nature requires symmetric treatment)
- 避免在某些方向上的偏差 (Avoid bias in certain directions)

### 2. 如何处理边界？(How to Handle Boundaries?)

深度有明确边界（0和β），但偏航角的-π和π是同一方向：

Depth has clear boundaries (0 and β), but yaw's -π and π are the same direction:

```python
# 示例：处理接近边界的角度
# Example: Handle angles near boundaries
angle1 = -3.14  # 接近 -π (Near -π)
angle2 = 3.14   # 接近 π (Near π)
# 这两个角度实际上很接近！(These angles are actually close!)
difference = normalize_angle(angle1 - angle2)  # ≈ 0.003, not 6.28!
```

### 3. 序数回归还是分类？(Ordinal Regression vs. Classification?)

**为什么选择序数回归 (Why Ordinal Regression)**:

优势 (Advantages):
- 保留角度的顺序信息 (Preserves ordinal information)
- 更好的泛化能力 (Better generalization)
- 相邻bin之间的平滑过渡 (Smooth transitions between adjacent bins)

对比纯分类 (vs. Pure Classification):
- 分类将每个bin视为独立类别 (Classification treats each bin independently)
- 序数回归知道相邻bin更相似 (Ordinal regression knows adjacent bins are similar)

## 性能考虑 (Performance Considerations)

### 区间数量选择 (Choosing Number of Bins)

| ord_num | 精度 (Precision) | 内存 (Memory) | 速度 (Speed) |
|---------|-----------------|--------------|-------------|
| 36      | ±5°            | 低 (Low)     | 快 (Fast)   |
| 90      | ±2°            | 中 (Medium)  | 中 (Medium) |
| 180     | ±1°            | 高 (High)    | 慢 (Slow)   |

**推荐 (Recommendation)**: 
- 粗略估计：36-60 bins (Rough estimation: 36-60 bins)
- 精确预测：90-180 bins (Precise prediction: 90-180 bins)

## 与原始DORN的比较 (Comparison with Original DORN)

| 组件 (Component) | 原始DORN (Original DORN) | Yaw DORN |
|-----------------|-------------------------|----------|
| Backbone | ✓ 相同 (Same) | ✓ 相同 (Same) |
| Scene Understanding | ✓ 相同 (Same) | ✓ 相同 (Same) |
| Ordinal Regression Layer | ✓ 相同 (Same) | ✓ 相同 (Same) |
| Discretization | SID/Linear | **Uniform Circular** |
| Loss Function | Standard Ordinal | **Cyclic-aware Ordinal** |
| Angle Normalization | N/A | **Added** |
| Label-to-Value | Exponential/Linear | **Circular** |

## 潜在改进 (Potential Improvements)

### 1. 加权损失 (Weighted Loss)

某些方向可能更重要：

Some directions might be more important:

```python
# 为前向方向赋予更高权重
# Give higher weight to forward directions
weight = 1.0 + 0.5 * torch.cos(gt_angle)  # Forward: weight=1.5, Backward: weight=0.5
loss = weighted_loss(prob, gt, weight)
```

### 2. 多尺度预测 (Multi-scale Prediction)

结合不同分辨率的预测：

Combine predictions at different resolutions:

```python
# 粗尺度快速定位，细尺度精确预测
# Coarse scale for fast localization, fine scale for precision
coarse_yaw = model_coarse(image)  # 36 bins
fine_yaw = model_fine(image, coarse_yaw)  # 180 bins
```

### 3. 不确定性估计 (Uncertainty Estimation)

利用概率分布估计预测不确定性：

Use probability distribution to estimate prediction uncertainty:

```python
# 计算熵作为不确定性度量
# Compute entropy as uncertainty measure
entropy = -torch.sum(prob * torch.log(prob + 1e-8), dim=1)
uncertainty = entropy  # 高熵 = 高不确定性 (High entropy = high uncertainty)
```

## 参考文献 (References)

1. Fu, H., et al. (2018). "Deep Ordinal Regression Network for Monocular Depth Estimation." CVPR 2018.
2. Original DORN implementation: https://github.com/dontLoveBugs/DORN_pytorch

## 文件结构 (File Structure)

```
dorn/
├── models/
│   ├── dorn.py           # 原始深度估计模型 (Original depth estimation)
│   └── yaw_dorn.py       # 偏航角预测模型 (Yaw angle prediction) [新增]
├── modules/
│   ├── backbones/
│   ├── encoders/
│   ├── decoders/
│   └── losses/
│       └── ordinal_regression_loss.py  # 原始损失 (Original loss)
└── YAW_DESIGN.md         # 本文档 (This document)
```

## 贡献 (Contributing)

欢迎提出改进建议和问题！

Welcome to suggest improvements and raise issues!
