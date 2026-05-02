"""
Example: Building Facade Extraction from a Synthetic Urban Point Cloud
======================================================================
Demonstrates the FacadeFilter pipeline on a procedurally generated
scene containing ground, building facades, rooftops, and vegetation.

No external data files are required - everything is self-contained.
Set the LIDAR_PLY environment variable to process your own .ply file.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lidar_filter import FacadeFilter, FilterConfig


def generate_synthetic_urban_scene(n_ground=8000, n_facade=4000,
                                   n_roof=2000, n_vegetation=1500,
                                   n_ghost=500):
    """
    Generates a synthetic urban MMS-style point cloud containing:
      - Ground plane (z ~ 0)
      - Two building blocks with vertical facades (z = 0..12m and 0..8m)
      - Flat rooftops
      - Scattered vegetation (rounded shapes, 2-6m height)
      - Ghost points (low-density transient objects)
    """
    np.random.seed(42)
    labels = []

    # Ground: flat plane with slight noise
    gx = np.random.uniform(0, 80, n_ground)
    gy = np.random.uniform(0, 80, n_ground)
    gz = np.random.normal(0, 0.03, n_ground)
    ground = np.column_stack([gx, gy, gz])
    labels.extend([0] * n_ground)  # 0 = ground

    # Building 1: 20x15m footprint, 12m tall
    n_f1 = n_facade // 2
    walls_1 = []
    for _ in range(n_f1):
        side = np.random.choice(4)
        z = np.random.uniform(0, 12)
        if side == 0:    # North wall
            walls_1.append([np.random.uniform(10, 30), 50 + np.random.normal(0, 0.02), z])
        elif side == 1:  # South wall
            walls_1.append([np.random.uniform(10, 30), 35 + np.random.normal(0, 0.02), z])
        elif side == 2:  # East wall
            walls_1.append([30 + np.random.normal(0, 0.02), np.random.uniform(35, 50), z])
        else:            # West wall
            walls_1.append([10 + np.random.normal(0, 0.02), np.random.uniform(35, 50), z])
    walls_1 = np.array(walls_1)
    labels.extend([1] * n_f1)  # 1 = facade

    # Building 2: 12x12m footprint, 8m tall
    n_f2 = n_facade - n_f1
    walls_2 = []
    for _ in range(n_f2):
        side = np.random.choice(4)
        z = np.random.uniform(0, 8)
        if side == 0:
            walls_2.append([np.random.uniform(50, 62), 20 + np.random.normal(0, 0.02), z])
        elif side == 1:
            walls_2.append([np.random.uniform(50, 62), 8 + np.random.normal(0, 0.02), z])
        elif side == 2:
            walls_2.append([62 + np.random.normal(0, 0.02), np.random.uniform(8, 20), z])
        else:
            walls_2.append([50 + np.random.normal(0, 0.02), np.random.uniform(8, 20), z])
    walls_2 = np.array(walls_2)
    labels.extend([1] * n_f2)

    # Rooftops (flat, high |nz|)
    rx1 = np.random.uniform(10, 30, n_roof // 2)
    ry1 = np.random.uniform(35, 50, n_roof // 2)
    rz1 = np.random.normal(12, 0.05, n_roof // 2)
    rx2 = np.random.uniform(50, 62, n_roof - n_roof // 2)
    ry2 = np.random.uniform(8, 20, n_roof - n_roof // 2)
    rz2 = np.random.normal(8, 0.05, n_roof - n_roof // 2)
    rooftops = np.column_stack([
        np.concatenate([rx1, rx2]),
        np.concatenate([ry1, ry2]),
        np.concatenate([rz1, rz2])
    ])
    labels.extend([2] * n_roof)  # 2 = roof

    # Vegetation: scattered clumps at 2-6m height
    vx = np.random.uniform(35, 48, n_vegetation)
    vy = np.random.uniform(10, 30, n_vegetation)
    vz = np.random.uniform(2, 6, n_vegetation) + np.random.normal(0, 0.5, n_vegetation)
    vegetation = np.column_stack([vx, vy, vz])
    labels.extend([3] * n_vegetation)  # 3 = vegetation

    # Ghost points: very sparse, scattered randomly
    ghost = np.column_stack([
        np.random.uniform(0, 80, n_ghost),
        np.random.uniform(0, 80, n_ghost),
        np.random.uniform(0, 15, n_ghost)
    ])
    labels.extend([4] * n_ghost)  # 4 = ghost

    all_points = np.vstack([ground, walls_1, walls_2, rooftops, vegetation, ghost])
    return all_points, np.array(labels)


def main():
    print("=== LiDAR Building Facade Extraction ===\n")

    # Check for external PLY file
    ply_path = os.environ.get('LIDAR_PLY', None)

    if ply_path and os.path.exists(ply_path):
        import open3d as o3d
        print(f"Loading external PLY: {ply_path}")
        pcd = o3d.io.read_point_cloud(ply_path)
        raw_points = np.asarray(pcd.points)
        gt_labels = None
    else:
        print("Generating synthetic urban point cloud...")
        print("  (Set LIDAR_PLY=/path/to/your/file.ply to use real data)\n")
        raw_points, gt_labels = generate_synthetic_urban_scene()

    print(f"Input: {len(raw_points):,} points\n")

    # Configure and run the filter
    cfg = FilterConfig(
        voxel_size=1.0,             # Larger voxels for synthetic data density
        voxel_min_count=2,          # Lower threshold for synthetic scene
        height_min=2.0,
        height_max=30.0,
        normal_nz_threshold=0.3,    # Relaxed for synthetic normals
        z_spread_threshold=2.0,     # Relaxed for 8m building
    )

    filt = FacadeFilter(config=cfg)
    facade_points = filt.run(raw_points, use_csf=False, verbose=True)

    # --- Visualization ---
    fig = plt.figure(figsize=(16, 6))

    # Raw input
    ax1 = fig.add_subplot(121, projection='3d')
    if gt_labels is not None:
        colors = np.array(['#888888', '#e74c3c', '#3498db', '#27ae60', '#f39c12'])
        ax1.scatter(raw_points[:, 0], raw_points[:, 1], raw_points[:, 2],
                    c=[colors[l] for l in gt_labels], s=0.3, alpha=0.5)
    else:
        ax1.scatter(raw_points[:, 0], raw_points[:, 1], raw_points[:, 2],
                    c=raw_points[:, 2], cmap='viridis', s=0.3, alpha=0.5)
    ax1.set_title(f'Raw Input ({len(raw_points):,} pts)')
    ax1.set_xlabel('X [m]'); ax1.set_ylabel('Y [m]'); ax1.set_zlabel('Z [m]')

    # Filtered facades
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(facade_points[:, 0], facade_points[:, 1], facade_points[:, 2],
                c=facade_points[:, 2], cmap='plasma', s=1.0, alpha=0.8)
    ax2.set_title(f'Extracted Facades ({len(facade_points):,} pts)')
    ax2.set_xlabel('X [m]'); ax2.set_ylabel('Y [m]'); ax2.set_zlabel('Z [m]')

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(__file__), 'facade_extraction.png')
    plt.savefig(out_path, dpi=150)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
