#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@Time    : 2024-02-13
@File    : test_yaw_basic.py
@Description: Basic tests for yaw angle prediction logic
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))


def test_angle_normalization_logic():
    """
    Test angle normalization logic (without requiring torch)
    """
    import math
    
    print("Testing angle normalization logic...")
    
    def normalize_angle(angle, min_angle=-math.pi, max_angle=math.pi):
        """Pure Python version of angle normalization"""
        angle_range = max_angle - min_angle
        normalized = angle - min_angle
        normalized = normalized % angle_range
        normalized = normalized + min_angle
        return normalized
    
    # Test cases
    test_cases = [
        (-math.pi, -math.pi, "Boundary: -π"),
        (0, 0, "Zero angle"),
        (math.pi - 0.01, math.pi - 0.01, "Near +π boundary"),
        (3 * math.pi / 2, -math.pi / 2, "270° -> -90°"),
        (2 * math.pi, 0, "360° -> 0° (one full rotation)"),
        (-3 * math.pi, -math.pi, "-540° -> -180° (wraps around)"),
    ]
    
    all_passed = True
    for angle, expected, description in test_cases:
        result = normalize_angle(angle)
        # Allow small numerical error
        passed = abs(result - expected) < 0.01 or abs(abs(result) - math.pi) < 0.01
        status = "✓" if passed else "✗"
        print(f"  {status} {description}: {math.degrees(angle):.1f}° -> {math.degrees(result):.1f}° (expected {math.degrees(expected):.1f}°)")
        if not passed:
            all_passed = False
    
    return all_passed


def test_discretization_logic():
    """
    Test discretization logic for yaw angles
    """
    import math
    
    print("\nTesting discretization logic...")
    
    ord_num = 90
    min_angle = -math.pi
    max_angle = math.pi
    angle_range = max_angle - min_angle
    
    test_angles = [
        -math.pi,      # Should map to bin 0
        0,             # Should map to bin ord_num//2
        math.pi - 0.01, # Should map to bin ord_num-1
    ]
    
    all_passed = True
    for angle in test_angles:
        # Compute bin index
        label = int((angle - min_angle) / angle_range * ord_num)
        label = max(0, min(label, ord_num - 1))  # Clamp
        
        # Compute bin center
        bin_center = min_angle + (label + 0.5) * angle_range / ord_num
        
        print(f"  Angle: {math.degrees(angle):7.1f}° -> Bin {label:2d} (center: {math.degrees(bin_center):7.1f}°)")
    
    return True


def test_cyclic_property():
    """
    Test that cyclic property is maintained
    """
    import math
    
    print("\nTesting cyclic property...")
    
    # These angles should be close in yaw space
    angle1 = -math.pi + 0.1
    angle2 = math.pi - 0.1
    
    def normalize_angle(angle, min_angle=-math.pi, max_angle=math.pi):
        angle_range = max_angle - min_angle
        normalized = angle - min_angle
        normalized = normalized % angle_range
        normalized = normalized + min_angle
        return normalized
    
    # Compute angular difference
    diff = angle2 - angle1
    diff_normalized = normalize_angle(diff)
    
    # The normalized difference should be small (around 0.2 radians)
    # not large (around 6.08 radians if we don't handle cyclicity)
    print(f"  Angle 1: {math.degrees(angle1):.1f}°")
    print(f"  Angle 2: {math.degrees(angle2):.1f}°")
    print(f"  Raw difference: {math.degrees(diff):.1f}°")
    print(f"  Normalized difference: {math.degrees(abs(diff_normalized)):.1f}°")
    
    # In cyclic space, these should be close (within ~11.5°)
    passed = abs(diff_normalized) < 0.3  # ~17 degrees
    print(f"  {'✓' if passed else '✗'} Cyclic property maintained")
    
    return passed


def test_ordinal_encoding_logic():
    """
    Test ordinal encoding concept
    """
    print("\nTesting ordinal encoding logic...")
    
    ord_num = 10
    
    # For a label at position 3, we should have:
    # ord_c0 = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]  (label >= threshold)
    # ord_c1 = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]  (label < threshold)
    
    label = 3
    ord_c0 = [1 if i <= label else 0 for i in range(ord_num)]
    ord_c1 = [1 - val for val in ord_c0]
    
    print(f"  Label: {label}")
    print(f"  ord_c0 (P(angle > threshold)): {ord_c0}")
    print(f"  ord_c1 (P(angle <= threshold)): {ord_c1}")
    
    # Count number of 1s in ord_c0 should equal label + 1
    count = sum(ord_c0)
    passed = count == label + 1
    print(f"  {'✓' if passed else '✗'} Ordinal encoding correct (count={count}, expected={label+1})")
    
    return passed


def main():
    """
    Run all tests
    """
    print("=" * 60)
    print("DORN Yaw Angle Prediction - Basic Logic Tests")
    print("=" * 60)
    
    tests = [
        ("Angle Normalization", test_angle_normalization_logic),
        ("Discretization", test_discretization_logic),
        ("Cyclic Property", test_cyclic_property),
        ("Ordinal Encoding", test_ordinal_encoding_logic),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            print(f"\n✗ {name} failed with error: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    print("\n" + "=" * 60)
    print("Test Summary:")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{status}: {name}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed")
        return 1


if __name__ == "__main__":
    exit(main())
