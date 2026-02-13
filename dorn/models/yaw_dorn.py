#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@Time    : 2024-02-13
@Author  : GitHub Copilot
@File    : yaw_dorn.py
@Description: DORN-like model for yaw angle prediction with cyclic ordinal regression
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dorn.modules.backbones.resnet import ResNetBackbone
from dorn.modules.encoders.SceneUnderstandingModule import SceneUnderstandingModule
from dorn.modules.decoders.OrdinalRegression import OrdinalRegressionLayer


class CyclicOrdinalRegressionLoss(object):
    """
    Ordinal regression loss adapted for cyclic yaw angles.
    
    Key differences from depth:
    1. Yaw angles are cyclic: -π and π represent the same direction
    2. Need to handle wrap-around when computing labels
    3. Discretization is uniform in angle space
    """

    def __init__(self, ord_num, min_angle=-np.pi, max_angle=np.pi):
        """
        Args:
            ord_num: Number of ordinal bins
            min_angle: Minimum angle (default: -π)
            max_angle: Maximum angle (default: π)
        """
        self.ord_num = ord_num
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.angle_range = max_angle - min_angle

    def _normalize_angle(self, angle):
        """
        Normalize angle to [min_angle, max_angle) range.
        
        Args:
            angle: torch.Tensor of angles
        Returns:
            normalized angles in [min_angle, max_angle)
        """
        # Normalize to [min_angle, max_angle)
        normalized = angle - self.min_angle
        normalized = normalized % self.angle_range
        normalized = normalized + self.min_angle
        return normalized

    def _create_ord_label(self, gt):
        """
        Create ordinal labels for cyclic yaw angles.
        
        Args:
            gt: Ground truth yaw angles, NxHxW
        Returns:
            ord_label: Ordinal labels, Nx(2*ord_num)xHxW
            threshold_mask: Binary mask indicating bins above the label
        """
        N, H, W = gt.shape
        
        # Normalize angles to [min_angle, max_angle)
        gt_norm = self._normalize_angle(gt)
        
        # Convert to bin index [0, ord_num)
        # Linear discretization for yaw angles
        label = ((gt_norm - self.min_angle) / self.angle_range * self.ord_num)
        label = label.long()
        
        # Clamp to valid range
        label = torch.clamp(label, 0, self.ord_num - 1)
        
        # Create ordinal encoding
        ord_c0 = torch.ones(N, self.ord_num, H, W).to(gt.device)
        bin_indices = torch.linspace(0, self.ord_num - 1, self.ord_num, requires_grad=False) \
            .view(1, self.ord_num, 1, 1).to(gt.device)
        bin_indices_expanded = bin_indices.repeat(N, 1, H, W).contiguous().long()
        threshold_mask = (bin_indices_expanded > label)
        ord_c0[threshold_mask] = 0
        ord_c1 = 1 - ord_c0
        
        ord_label = torch.cat((ord_c0, ord_c1), dim=1)
        return ord_label, threshold_mask

    def __call__(self, prob, gt):
        """
        Compute ordinal regression loss for yaw angles.
        
        Args:
            prob: Ordinal regression probability, Nx(2*ord_num)xHxW
            gt: Ground truth yaw angles, NxHxW
        Returns:
            loss: Loss value
        """
        # For yaw angles, we don't have invalid values like depth (depth > 0)
        # But we can use a mask if needed for invalid predictions
        valid_mask = torch.isfinite(gt)
        
        ord_label, _ = self._create_ord_label(gt)
        
        # Compute cross-entropy loss
        entropy = -prob * ord_label
        loss = torch.sum(entropy, dim=1)[valid_mask]
        
        return loss.mean()


class YawPredModel(nn.Module):
    """
    DORN-like model for yaw angle prediction.
    
    This model adapts the ordinal regression approach used in DORN for depth
    estimation to predict yaw angles. Key adaptations:
    
    1. **Cyclic Discretization**: Yaw angles are discretized uniformly across
       the circular range [-π, π]. Unlike depth which uses SID or linear 
       discretization in a one-directional range, yaw uses uniform bins in
       angle space.
    
    2. **Angle Normalization**: Input and output angles are normalized to 
       handle the cyclic nature (wrap-around at ±π).
    
    3. **Ordinal Regression**: Same ordinal regression approach as DORN, where
       each bin predicts whether the angle is greater or less than the bin's
       threshold.
    
    Example usage:
        model = YawPredModel(ord_num=90, min_angle=-np.pi, max_angle=np.pi)
        output = model(image, target_yaw)  # Training
        output = model(image)  # Inference
    """

    def __init__(self, ord_num=90, min_angle=-np.pi, max_angle=np.pi,
                 input_size=(385, 513), kernel_size=16, pyramid=[8, 12, 16],
                 batch_norm=False, pretrained=True):
        """
        Args:
            ord_num: Number of ordinal bins for discretization (default: 90)
            min_angle: Minimum yaw angle in radians (default: -π)
            max_angle: Maximum yaw angle in radians (default: π)
            input_size: Input image size (H, W)
            kernel_size: Kernel size for scene understanding module
            pyramid: Pyramid sizes for scene understanding module
            batch_norm: Whether to use batch normalization
            pretrained: Whether to use pretrained backbone
        """
        super().__init__()
        assert len(input_size) == 2
        assert isinstance(kernel_size, int)
        
        self.ord_num = ord_num
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.angle_range = max_angle - min_angle

        self.backbone = ResNetBackbone(pretrained=pretrained)
        self.SceneUnderstandingModule = SceneUnderstandingModule(
            ord_num, size=input_size,
            kernel_size=kernel_size,
            pyramid=pyramid,
            batch_norm=batch_norm
        )
        self.regression_layer = OrdinalRegressionLayer()
        self.criterion = CyclicOrdinalRegressionLoss(ord_num, min_angle, max_angle)

    def _normalize_angle(self, angle):
        """
        Normalize angle to [min_angle, max_angle) range.
        
        Args:
            angle: torch.Tensor of angles
        Returns:
            normalized angles
        """
        normalized = angle - self.min_angle
        normalized = normalized % self.angle_range
        normalized = normalized + self.min_angle
        return normalized

    def forward(self, image, target=None):
        """
        Forward pass for yaw angle prediction.
        
        Args:
            image: Input RGB image, Nx3xHxW
            target: Ground truth yaw angles in radians, NxHxW (optional, for training)
            
        Returns:
            Training mode: loss value (torch.Float)
            Inference mode: dict with keys:
                - "target": Predicted yaw angles, NxHxW
                - "prob": Probability of each ordinal label, Nx(ord_num)xHxW
                - "label": Predicted ordinal labels, NxHxW
        """
        N, C, H, W = image.shape
        
        # Extract features
        feat = self.backbone(image)
        feat = self.SceneUnderstandingModule(feat)
        
        if self.training:
            # Training mode
            prob = self.regression_layer(feat)
            loss = self.criterion(prob, target)
            return loss
        
        # Inference mode
        prob, label = self.regression_layer(feat)
        
        # Convert ordinal labels back to yaw angles
        # Each label represents the bin index
        # Compute the center angle of each bin
        bin_centers = self.min_angle + (label.float() + 0.5) * self.angle_range / self.ord_num
        yaw = bin_centers
        
        return {"target": [yaw], "prob": [prob], "label": [label]}

    def predict_yaw(self, image):
        """
        Convenience method to predict yaw angles.
        
        Args:
            image: Input RGB image, Nx3xHxW
            
        Returns:
            yaw: Predicted yaw angles in radians, NxHxW
        """
        self.eval()
        with torch.no_grad():
            output = self.forward(image)
            return output["target"][0]
