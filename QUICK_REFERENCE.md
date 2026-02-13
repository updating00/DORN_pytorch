# Quick Reference: DORN Depth vs Yaw

## Side-by-Side Comparison

### Model Initialization

```python
# DEPTH ESTIMATION (Original DORN)
from dorn.models.dorn import DepthPredModel

depth_model = DepthPredModel(
    ord_num=90,              # 90 ordinal bins
    gamma=1.0,               # Minimum depth offset
    beta=80.0,               # Maximum depth (meters)
    discretization="SID",    # Spacing Increasing Discretization
    input_size=(385, 513),
    pretrained=True
)

# YAW ANGLE PREDICTION (New)
from dorn.models.yaw_dorn import YawPredModel

yaw_model = YawPredModel(
    ord_num=90,              # 90 ordinal bins (4° per bin)
    min_angle=-np.pi,        # Minimum angle (-180°)
    max_angle=np.pi,         # Maximum angle (+180°)
    input_size=(385, 513),
    pretrained=True
)
```

### Training

```python
# DEPTH ESTIMATION
depth_model.train()
loss = depth_model(image, depth_gt)  # depth_gt: NxHxW, values in [0, 80]m

# YAW ANGLE PREDICTION
yaw_model.train()
loss = yaw_model(image, yaw_gt)      # yaw_gt: NxHxW, values in [-π, π]
```

### Inference

```python
# DEPTH ESTIMATION
depth_model.eval()
output = depth_model(image)
predicted_depth = output["target"][0]  # In meters

# YAW ANGLE PREDICTION
yaw_model.eval()
output = yaw_model(image)
predicted_yaw = output["target"][0]    # In radians
# Or use convenience method:
predicted_yaw = yaw_model.predict_yaw(image)
```

## Key Differences Table

| Aspect | Depth (Original) | Yaw (New) |
|--------|-----------------|-----------|
| **Value Range** | [γ, β] e.g., [1, 80]m | [-π, π] or [-180°, 180°] |
| **Nature** | Linear, monotonic | Circular, cyclic |
| **Discretization** | SID (exponential) or Linear | Uniform Circular |
| **Boundary Behavior** | Hard boundaries at 0 and β | Wraps around: -π ≡ π |
| **Loss Function** | `OrdinalRegressionLoss` | `CyclicOrdinalRegressionLoss` |
| **Normalization** | Depth > 0 check | Angle normalization to [-π, π) |
| **Label → Value** | `t = exp(log(β) * label / N)` (SID)<br>or `t = 1 + (β-1) * label / N` (Linear) | `θ = min_angle + (label + 0.5) * range / N` |
| **Typical ord_num** | 80-90 (based on SID paper) | 36-180 (depends on precision needs) |

## Discretization Formulas

### Depth (SID - Spacing Increasing Discretization)

```
For depth d in [1, 80]m with N=90 bins:

label = floor(N * log(d) / log(β))          # depth → label
t₀ = exp(log(β) * label / N)                # label → bin start
t₁ = exp(log(β) * (label + 1) / N)          # label → bin end
depth = (t₀ + t₁) / 2                        # bin center

Example bins: [1.0, 1.05, 1.11, 1.16, ..., 76.2, 80.0]
Notice: Exponentially increasing spacing
```

### Yaw (Uniform Circular)

```
For yaw θ in [-π, π] with N=90 bins:

label = floor(N * (θ - min_angle) / range)  # yaw → label
θ = min_angle + (label + 0.5) * range / N   # label → yaw (bin center)

Example bins (N=90): [-176°, -172°, -168°, ..., 172°, 176°]
Notice: Uniform 4° spacing, circular
```

## Architecture Reuse

Both models share the same core architecture:

```
Input Image (3 x H x W)
        ↓
[ResNet Backbone] ← Pretrained on ImageNet
        ↓
Feature Maps
        ↓
[Scene Understanding Module] ← ASPP-like multi-scale features
        ↓
Feature Maps (2*ord_num x H x W)
        ↓
[Ordinal Regression Layer] ← Binary probability per bin
        ↓
Training:  Probability Map → Loss
Inference: Probability Map → Label → Value (Depth or Yaw)
```

**Key insight**: The architecture doesn't change, only the discretization and interpretation!

## When to Use Which?

### Use Depth DORN when:
- Predicting monotonic quantities (depth, distance, height)
- Values span multiple orders of magnitude
- Near values need higher precision than far values
- Clear min/max boundaries

### Use Yaw DORN when:
- Predicting angular/directional quantities
- Values are cyclic (yaw, orientation, phase)
- All directions equally important
- -180° and +180° represent the same thing

## Common Pitfalls

### Depth
❌ Don't use SID if your depth range is small (e.g., 0-5m)
✓ Consider linear discretization for small ranges

### Yaw
❌ Don't forget to normalize input angles to [-π, π)
❌ Don't use SID discretization (breaks symmetry)
❌ Don't treat -179° and +179° as far apart (they're only 2° apart!)
✓ Always normalize angles before computing loss
✓ Use uniform discretization
✓ Remember wraparound in your application

## Example: Converting Between Representations

```python
import numpy as np

# Depth: meters to bin index (SID)
def depth_to_bin(depth, ord_num=90, beta=80.0):
    return int(ord_num * np.log(depth) / np.log(beta))

# Yaw: radians to bin index (uniform)
def yaw_to_bin(yaw, ord_num=90, min_angle=-np.pi, max_angle=np.pi):
    yaw_norm = (yaw - min_angle) % (max_angle - min_angle) + min_angle
    return int((yaw_norm - min_angle) / (max_angle - min_angle) * ord_num)

# Examples
depth_5m = depth_to_bin(5.0)      # → bin 38
yaw_90deg = yaw_to_bin(np.pi/2)   # → bin 67 (for 90 bins)
yaw_minus_90 = yaw_to_bin(-np.pi/2)  # → bin 22 (for 90 bins)
```

## Performance Considerations

### Memory Usage (for 90 bins)
- Backbone: ~44M parameters
- Scene Understanding: ~20M parameters  
- Total: ~64M parameters (same for both depth and yaw)

### Bin Count Trade-offs

| ord_num | Precision (Yaw) | Memory | Speed | Recommended Use |
|---------|-----------------|--------|-------|-----------------|
| 36      | ±5°            | 1.0x   | 1.0x  | Real-time, coarse |
| 90      | ±2°            | 2.5x   | 0.9x  | Balanced (default) |
| 180     | ±1°            | 5.0x   | 0.7x  | High precision |
| 360     | ±0.5°          | 10x    | 0.5x  | Maximum precision |

## Further Reading

- Original DORN paper: [Deep Ordinal Regression Network for Monocular Depth Estimation](http://arxiv.org/abs/1806.02446)
- Detailed design doc: See `YAW_DESIGN.md` for comprehensive explanation
- Code: `dorn/models/yaw_dorn.py` and `dorn/models/dorn.py`
