"""
Configuration for the LiDAR Building Facade Filter Pipeline.
All thresholds are fully configurable via the FilterConfig dataclass.
"""

from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    """
    Configuration parameters for the cascading 4-gate facade filter.

    Attributes:
        voxel_size: Grid resolution for voxel discretization [m].
        voxel_min_count: Minimum points per voxel to be considered persistent (Gate 4).
        sor_neighbors: Number of neighbors for Statistical Outlier Removal.
        sor_std_ratio: Standard deviation multiplier for SOR.
        csf_cloth_resolution: Cloth Simulation Filter resolution [m].
        csf_rigidness: CSF rigidness (1=flat, 2=slopes, 3=steep terrain).
        csf_iterations: Maximum CSF iterations.
        csf_class_threshold: CSF ground classification distance threshold [m].
        height_min: Minimum height above ground to keep [m] (Gate 1).
        height_max: Maximum height above ground to keep [m] (Gate 1).
        normal_radius: Search radius for normal estimation [m].
        normal_max_nn: Max neighbors for normal estimation.
        normal_nz_threshold: Maximum |n_z| for a point to be considered vertical (Gate 2).
        z_spread_threshold: Minimum vertical extent per grid column [m] (Gate 3).
    """
    # Voxel Enumeration (Gate 4)
    voxel_size: float = 0.10
    voxel_min_count: int = 3

    # Statistical Outlier Removal
    sor_neighbors: int = 20
    sor_std_ratio: float = 2.0

    # Cloth Simulation Filter (Ground Removal)
    csf_cloth_resolution: float = 1.0
    csf_rigidness: int = 2
    csf_iterations: int = 500
    csf_class_threshold: float = 0.5

    # nDSM Height Band (Gate 1)
    height_min: float = 2.0
    height_max: float = 30.0

    # Normal Vector Verticality (Gate 2)
    normal_radius: float = 0.8
    normal_max_nn: int = 30
    normal_nz_threshold: float = 0.08

    # Z-Spread Structural Persistence (Gate 3)
    z_spread_threshold: float = 3.0
