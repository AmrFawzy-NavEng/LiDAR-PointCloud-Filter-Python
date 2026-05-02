# LiDAR-PointCloud-Filter-Python

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Open3D](https://img.shields.io/badge/Open3D-0.18%2B-orange.svg)](http://www.open3d.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A configurable Python library for extracting **building facade points** from raw urban LiDAR point clouds (MMS, ALS, TLS) using a cascading 4-gate geometric filter pipeline.

## Filter Architecture

The pipeline applies four physically motivated geometric gates in sequence, progressively isolating facade surfaces from noise, ground, vegetation, and rooftops.

```
Raw Point Cloud
       |
  [Gate 1] Voxel Enumeration Persistence
       |     Remove ghost/dynamic objects (voxels with < k points)
       |
  [SOR] Statistical Outlier Removal
       |     Remove isolated noise
       |
  [CSF] Cloth Simulation Filter
       |     Separate ground from non-ground, normalize to nDSM
       |
  [Gate 2] Height Band Filter
       |     Keep only building-height structures (2m < h < 30m)
       |
  [Gate 3] Normal Vector Verticality
       |     Retain near-vertical surfaces (|n_z| < threshold)
       |
  [Gate 4] Z-Spread Structural Persistence
       |     Confirm full-height facades (vertical extent > threshold)
       v
  Facade Points
```

### Gate Details

| Gate | Filter | Principle | Key Parameter |
|------|--------|-----------|---------------|
| **1** | Voxel Enumeration | Points in sparsely occupied voxels are transient objects | `voxel_min_count` |
| **2** | nDSM Height Band | Buildings occupy a known height range above ground | `height_min`, `height_max` |
| **3** | Normal Verticality | Facades have near-vertical surface normals ($\|n_z\| \approx 0$) | `normal_nz_threshold` |
| **4** | Z-Spread | True facades span multiple meters vertically per grid column | `z_spread_threshold` |

## Installation

```bash
git clone https://github.com/AmrFawzy-NavEng/LiDAR-PointCloud-Filter-Python.git
cd LiDAR-PointCloud-Filter-Python
pip install -r requirements.txt
```

## Quick Start

```python
from lidar_filter import FacadeFilter, FilterConfig

cfg = FilterConfig(height_min=2.0, height_max=25.0, normal_nz_threshold=0.1)
filt = FacadeFilter(config=cfg)

facade_points = filt.run(raw_points, use_csf=True)
```

## Example

```bash
python examples/ex01_facade_extraction.py
```

Generates a synthetic urban scene and runs the full pipeline:

![Facade Extraction](examples/facade_extraction.png)

### Using Your Own Data

```bash
export LIDAR_PLY=/path/to/your/pointcloud.ply
python examples/ex01_facade_extraction.py
```

## Configuration

All thresholds are exposed via the `FilterConfig` dataclass:

```python
FilterConfig(
    voxel_size=0.10,           # Grid resolution [m]
    voxel_min_count=3,         # Min points per voxel (Gate 4)
    sor_neighbors=20,          # SOR: k-neighbors
    sor_std_ratio=2.0,         # SOR: std multiplier
    csf_cloth_resolution=1.0,  # CSF ground filter resolution
    height_min=2.0,            # Min nDSM height [m] (Gate 1)
    height_max=30.0,           # Max nDSM height [m] (Gate 1)
    normal_nz_threshold=0.08,  # Max |nz| for vertical (Gate 2)
    z_spread_threshold=3.0,    # Min vertical extent [m] (Gate 3)
)
```

## License

MIT — see [LICENSE](LICENSE) for details.
