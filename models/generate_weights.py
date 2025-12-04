#!/usr/bin/env python3
"""
Generate random weight files for the toy MLP model
"""

import struct
import random

def save_weights(filename, size, seed=None):
    """Save random weights to binary file"""
    if seed is not None:
        random.seed(seed)

    weights = [random.gauss(0, 0.1) for _ in range(size)]

    with open(filename, 'wb') as f:
        for w in weights:
            f.write(struct.pack('f', w))

    print(f"Generated {filename}: size={size}")

if __name__ == "__main__":
    # Dense layer 1: 4 -> 8 (weights: 4*8=32, bias: 8)
    save_weights("dense1_w.bin", 4 * 8, seed=42)
    save_weights("dense1_b.bin", 8, seed=43)

    # Dense layer 2: 8 -> 3 (weights: 8*3=24, bias: 3)
    save_weights("dense2_w.bin", 8 * 3, seed=44)
    save_weights("dense2_b.bin", 3, seed=45)

    print("\nAll weight files generated successfully!")
