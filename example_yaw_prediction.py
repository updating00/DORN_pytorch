#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@Time    : 2024-02-13
@File    : example_yaw_prediction.py
@Description: Example script demonstrating yaw angle prediction using DORN
"""

import torch
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from dorn.models.yaw_dorn import YawPredModel


def demo_basic_usage():
    """
    基本使用示例 (Basic usage example)
    """
    print("=" * 60)
    print("基本使用示例 (Basic Usage Example)")
    print("=" * 60)
    
    # 创建模型 (Create model)
    # 注意：pretrained=False 因为演示时可能没有预训练权重
    # Note: pretrained=False as we might not have pretrained weights for demo
    model = YawPredModel(
        ord_num=90,           # 90 angle bins (4° per bin)
        min_angle=-np.pi,     # -180°
        max_angle=np.pi,      # +180°
        input_size=(385, 513),
        pretrained=False      # Set to True if you have pretrained backbone
    )
    
    print(f"✓ 创建模型，参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"✓ Created model with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # 准备输入 (Prepare input)
    batch_size = 2
    image = torch.randn(batch_size, 3, 385, 513)
    print(f"\n✓ 输入图像尺寸: {image.shape}")
    print(f"✓ Input image shape: {image.shape}")
    
    # 训练模式 (Training mode)
    print("\n" + "-" * 60)
    print("训练模式 (Training Mode)")
    print("-" * 60)
    
    model.train()
    target_yaw = torch.randn(batch_size, 385, 513) * np.pi  # Random angles in [-π, π]
    
    print(f"✓ 目标偏航角范围: [{target_yaw.min():.2f}, {target_yaw.max():.2f}] rad")
    print(f"  ({np.degrees(target_yaw.min()):.1f}°, {np.degrees(target_yaw.max()):.1f}°)")
    
    loss = model(image, target_yaw)
    print(f"✓ 损失值: {loss.item():.4f}")
    print(f"✓ Loss value: {loss.item():.4f}")
    
    # 推理模式 (Inference mode)
    print("\n" + "-" * 60)
    print("推理模式 (Inference Mode)")
    print("-" * 60)
    
    model.eval()
    with torch.no_grad():
        output = model(image)
        predicted_yaw = output["target"][0]
        probabilities = output["prob"][0]
        labels = output["label"][0]
        
    print(f"✓ 预测偏航角尺寸: {predicted_yaw.shape}")
    print(f"✓ Predicted yaw shape: {predicted_yaw.shape}")
    print(f"✓ 预测角度范围: [{predicted_yaw.min():.2f}, {predicted_yaw.max():.2f}] rad")
    print(f"  ({np.degrees(predicted_yaw.min()):.1f}°, {np.degrees(predicted_yaw.max()):.1f}°)")
    print(f"✓ 概率分布尺寸: {probabilities.shape}")
    print(f"✓ Probability shape: {probabilities.shape}")
    print(f"✓ 标签范围: [{labels.min()}, {labels.max()}]")
    print(f"✓ Label range: [{labels.min()}, {labels.max()}]")
    
    # 使用便捷方法 (Use convenience method)
    yaw_simple = model.predict_yaw(image)
    print(f"\n✓ 便捷方法预测结果一致: {torch.allclose(yaw_simple, predicted_yaw)}")
    print(f"✓ Convenience method matches: {torch.allclose(yaw_simple, predicted_yaw)}")


def demo_angle_normalization():
    """
    角度归一化示例 (Angle normalization example)
    """
    print("\n" + "=" * 60)
    print("角度归一化示例 (Angle Normalization Example)")
    print("=" * 60)
    
    model = YawPredModel(ord_num=90, pretrained=False)
    
    # 测试各种角度 (Test various angles)
    test_angles = [
        -np.pi,      # -180°
        -np.pi/2,    # -90°
        0,           # 0°
        np.pi/2,     # 90°
        np.pi,       # 180°
        3*np.pi/2,   # 270° (should normalize to -90°)
        2*np.pi,     # 360° (should normalize to 0°)
        -3*np.pi,    # -540° (should normalize to -180° or 180°)
    ]
    
    print("\n角度归一化测试:")
    print("Angle normalization test:")
    print(f"{'输入角度 (Input)':<20} {'输入(度) (Deg)':<15} {'归一化后 (Normalized)':<25} {'归一化(度) (Deg)':<20}")
    print("-" * 80)
    
    for angle in test_angles:
        angle_tensor = torch.tensor([[[angle]]])
        normalized = model._normalize_angle(angle_tensor).item()
        print(f"{angle:<20.4f} {np.degrees(angle):<15.1f} {normalized:<25.4f} {np.degrees(normalized):<20.1f}")


def demo_different_configurations():
    """
    不同配置示例 (Different configuration examples)
    """
    print("\n" + "=" * 60)
    print("不同配置示例 (Different Configuration Examples)")
    print("=" * 60)
    
    configs = [
        {
            "name": "粗略预测 (Coarse, 36 bins)",
            "ord_num": 36,
            "min_angle": -np.pi,
            "max_angle": np.pi,
        },
        {
            "name": "标准预测 (Standard, 90 bins)",
            "ord_num": 90,
            "min_angle": -np.pi,
            "max_angle": np.pi,
        },
        {
            "name": "精确预测 (Precise, 180 bins)",
            "ord_num": 180,
            "min_angle": -np.pi,
            "max_angle": np.pi,
        },
        {
            "name": "度数范围 (Degree range, 0-360)",
            "ord_num": 90,
            "min_angle": 0,
            "max_angle": 2 * np.pi,
        },
    ]
    
    for config in configs:
        model = YawPredModel(
            ord_num=config["ord_num"],
            min_angle=config["min_angle"],
            max_angle=config["max_angle"],
            pretrained=False
        )
        
        angle_range = config["max_angle"] - config["min_angle"]
        precision = np.degrees(angle_range / config["ord_num"])
        
        print(f"\n配置 (Config): {config['name']}")
        print(f"  区间数 (Bins): {config['ord_num']}")
        print(f"  角度范围 (Range): [{np.degrees(config['min_angle']):.0f}°, {np.degrees(config['max_angle']):.0f}°]")
        print(f"  理论精度 (Precision): ±{precision:.2f}°")
        print(f"  参数数量 (Parameters): {sum(p.numel() for p in model.parameters()):,}")


def demo_comparison_with_depth():
    """
    与深度预测的对比 (Comparison with depth prediction)
    """
    print("\n" + "=" * 60)
    print("与深度预测的对比 (Comparison with Depth Prediction)")
    print("=" * 60)
    
    print("\n| 特性 (Property)          | 深度 (Depth)        | 偏航角 (Yaw)           |")
    print("|--------------------------|---------------------|------------------------|")
    print("| 取值范围 (Range)         | [0, 80]m            | [-π, π] or [-180°, 180°] |")
    print("| 循环性 (Cyclic)          | ✗ No                | ✓ Yes                  |")
    print("| 离散化 (Discretization)  | SID/Linear          | Uniform Circular       |")
    print("| 边界 (Boundaries)        | 0 and β             | -π ≡ π (wraps around)  |")
    print("| 归一化 (Normalization)   | 不需要 (Not needed) | 需要 (Required)        |")
    
    print("\n关键区别 (Key Differences):")
    print("1. 偏航角是循环的：-180° 和 +180° 表示相同方向")
    print("   Yaw is cyclic: -180° and +180° represent the same direction")
    print("2. 需要特殊的角度归一化处理")
    print("   Requires special angle normalization")
    print("3. 使用均匀离散化而非SID")
    print("   Uses uniform discretization instead of SID")
    print("4. 所有方向同等重要")
    print("   All directions are equally important")


def main():
    """
    运行所有示例 (Run all examples)
    """
    print("DORN 偏航角预测示例")
    print("DORN Yaw Angle Prediction Examples")
    print("=" * 60)
    
    try:
        demo_basic_usage()
        demo_angle_normalization()
        demo_different_configurations()
        demo_comparison_with_depth()
        
        print("\n" + "=" * 60)
        print("✓ 所有示例运行成功！")
        print("✓ All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ 错误 (Error): {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
