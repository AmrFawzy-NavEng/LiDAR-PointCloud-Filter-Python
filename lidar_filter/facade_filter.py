"""
Building Facade Filter — Cascading 4-Gate LiDAR Point Cloud Pipeline
=====================================================================
Isolates building facade points from raw MMS/ALS/TLS point clouds
using a sequence of physically motivated geometric filters.

Gate pipeline (Brenner, 2016):
  Gate 4 → Voxel Enumeration Persistence (removes ghost/dynamic objects)
  Gate 1 → nDSM Height Band (isolates building-height structures)
  Gate 2 → Normal Vector Verticality (retains near-vertical surfaces)
  Gate 3 → Z-Spread Structural Persistence (confirms full-height facades)
"""

import numpy as np
import open3d as o3d

from .config import FilterConfig


class FacadeFilter:
    """
    Cascading multi-gate filter for extracting building facade points
    from unstructured 3D point clouds.
    """

    def __init__(self, config: FilterConfig = None):
        """
        Args:
            config: FilterConfig instance. Uses defaults if None.
        """
        self.cfg = config or FilterConfig()
        self.stats_ = {}

    def run(self, points: np.ndarray, use_csf: bool = True,
            verbose: bool = True) -> np.ndarray:
        """
        Execute the full 4-gate filtering pipeline.

        Args:
            points: Raw point cloud, shape (N, 3).
            use_csf: If True, use Cloth Simulation Filter for ground removal.
                     If False, use a simple percentile-based ground estimate
                     (useful when the `cloth-simulation-filter` package is
                     not installed).
            verbose: Print progress messages.

        Returns:
            Filtered facade points, shape (M, 3).
        """
        self.stats_ = {'raw_count': len(points)}

        # Gate 4: Voxel Enumeration Persistence
        pts = self._gate4_voxel_persistence(points, verbose)

        # Statistical Outlier Removal
        pts = self._sor(pts, verbose)

        # Ground Removal + nDSM normalization
        if use_csf:
            pts = self._ground_removal_csf(pts, verbose)
        else:
            pts = self._ground_removal_simple(pts, verbose)

        # Gate 1: Height Band Filter
        pts = self._gate1_height_filter(pts, verbose)

        # Gate 2: Normal Vector Verticality
        pts = self._gate2_normal_verticality(pts, verbose)

        # Gate 3: Z-Spread Structural Persistence
        pts = self._gate3_z_spread(pts, verbose)

        self.stats_['final_count'] = len(pts)
        if verbose:
            ratio = len(pts) / self.stats_['raw_count'] * 100
            print(f"\nPipeline complete: {self.stats_['raw_count']:,} -> "
                  f"{len(pts):,} points ({ratio:.1f}% retained)")
        return pts

    # ------------------------------------------------------------------
    # Gate 4: Voxel Enumeration Persistence
    # ------------------------------------------------------------------
    def _gate4_voxel_persistence(self, points, verbose):
        """Remove transient/ghost objects by requiring minimum voxel occupancy."""
        if verbose:
            print("[Gate 4] Voxel Enumeration Persistence...")

        origin = points.min(axis=0)
        coords = np.floor((points - origin) / self.cfg.voxel_size).astype(np.int32)
        _, inv, counts = np.unique(coords, axis=0, return_inverse=True,
                                   return_counts=True)

        mask = counts[inv] >= self.cfg.voxel_min_count
        persistent = points[mask]

        # Voxel downsampling for uniform density
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(persistent)
        pcd = pcd.voxel_down_sample(voxel_size=self.cfg.voxel_size)
        result = np.asarray(pcd.points)

        if verbose:
            print(f"  Ghost removal: {len(points):,} -> {len(persistent):,}")
            print(f"  Voxel downsample: {len(persistent):,} -> {len(result):,}")
        self.stats_['after_gate4'] = len(result)
        return result

    # ------------------------------------------------------------------
    # Statistical Outlier Removal
    # ------------------------------------------------------------------
    def _sor(self, points, verbose):
        """Remove isolated noise points via statistical neighbor analysis."""
        if verbose:
            print("[SOR] Statistical Outlier Removal...")

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd_clean, idx = pcd.remove_statistical_outlier(
            nb_neighbors=self.cfg.sor_neighbors,
            std_ratio=self.cfg.sor_std_ratio
        )
        result = np.asarray(pcd_clean.points)

        if verbose:
            print(f"  {len(points):,} -> {len(result):,} "
                  f"(removed {len(points) - len(result):,} outliers)")
        self.stats_['after_sor'] = len(result)
        return result

    # ------------------------------------------------------------------
    # Ground Removal via Cloth Simulation Filter
    # ------------------------------------------------------------------
    def _ground_removal_csf(self, points, verbose):
        """Separate ground from non-ground using CSF, then normalize to nDSM."""
        if verbose:
            print("[CSF] Cloth Simulation Filter (ground removal)...")

        import CSF
        csf = CSF.CSF()
        csf.params.bSloopSmooth = True
        csf.params.cloth_resolution = self.cfg.csf_cloth_resolution
        csf.params.rigidness = self.cfg.csf_rigidness
        csf.params.interations = self.cfg.csf_iterations
        csf.params.time_step = 0.65
        csf.params.class_threshold = self.cfg.csf_class_threshold

        csf.setPointCloud(points)
        ground_idx = CSF.VecInt()
        non_ground_idx = CSF.VecInt()
        csf.do_filtering(ground_idx, non_ground_idx)

        non_ground = points[np.array(non_ground_idx)].copy()

        # Normalize to nDSM
        z_ground = np.percentile(points[:, 2], 5)
        non_ground[:, 2] -= z_ground

        if verbose:
            print(f"  Ground: {len(ground_idx):,}, Non-ground: {len(non_ground):,}")
        self.stats_['after_csf'] = len(non_ground)
        return non_ground

    def _ground_removal_simple(self, points, verbose):
        """Fallback ground removal using percentile height estimation."""
        if verbose:
            print("[Ground] Percentile-based ground removal (CSF unavailable)...")

        z_ground = np.percentile(points[:, 2], 5)
        pts = points.copy()
        pts[:, 2] -= z_ground
        mask = pts[:, 2] > 0.5  # Keep anything clearly above ground
        result = pts[mask]

        if verbose:
            print(f"  Ground estimate z={z_ground:.2f}m, "
                  f"kept {len(result):,}/{len(points):,}")
        self.stats_['after_ground'] = len(result)
        return result

    # ------------------------------------------------------------------
    # Gate 1: nDSM Height Band Filter
    # ------------------------------------------------------------------
    def _gate1_height_filter(self, points, verbose):
        """Keep only points within the building height band."""
        if verbose:
            print(f"[Gate 1] Height filter ({self.cfg.height_min}m - "
                  f"{self.cfg.height_max}m)...")

        mask = ((points[:, 2] > self.cfg.height_min) &
                (points[:, 2] < self.cfg.height_max))
        result = points[mask]

        if verbose:
            print(f"  {len(points):,} -> {len(result):,}")
        self.stats_['after_gate1'] = len(result)
        return result

    # ------------------------------------------------------------------
    # Gate 2: Normal Vector Verticality
    # ------------------------------------------------------------------
    def _gate2_normal_verticality(self, points, verbose):
        """Retain only near-vertical surfaces based on surface normals."""
        if verbose:
            print(f"[Gate 2] Normal verticality (|nz| < "
                  f"{self.cfg.normal_nz_threshold})...")

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.cfg.normal_radius,
                max_nn=self.cfg.normal_max_nn
            )
        )
        normals = np.asarray(pcd.normals)
        mask = np.abs(normals[:, 2]) < self.cfg.normal_nz_threshold
        result = points[mask]

        if verbose:
            pct = mask.mean() * 100
            print(f"  Vertical facades: {mask.sum():,} / {len(points):,} "
                  f"({pct:.1f}%)")
        self.stats_['after_gate2'] = len(result)
        return result

    # ------------------------------------------------------------------
    # Gate 3: Z-Spread Structural Persistence
    # ------------------------------------------------------------------
    def _gate3_z_spread(self, points, verbose):
        """Keep grid columns with sufficient vertical extent (full facades)."""
        if verbose:
            print(f"[Gate 3] Z-spread persistence (>= "
                  f"{self.cfg.z_spread_threshold}m)...")

        origin = points[:, :2].min(axis=0)
        cols = np.floor((points[:, :2] - origin) / self.cfg.voxel_size).astype(np.int32)

        # Compute z-spread per column using vectorized approach
        col_keys = cols[:, 0].astype(np.int64) * 1_000_000 + cols[:, 1]
        unique_keys, inv = np.unique(col_keys, return_inverse=True)

        # Min/max per group
        z_vals = points[:, 2]
        z_min = np.full(len(unique_keys), np.inf)
        z_max = np.full(len(unique_keys), -np.inf)
        np.minimum.at(z_min, inv, z_vals)
        np.maximum.at(z_max, inv, z_vals)

        spread = z_max - z_min
        mask = spread[inv] >= self.cfg.z_spread_threshold
        result = points[mask]

        if verbose:
            print(f"  {len(points):,} -> {len(result):,}")
        self.stats_['after_gate3'] = len(result)
        return result
