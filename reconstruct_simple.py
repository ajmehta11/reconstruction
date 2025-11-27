#!/usr/bin/env python3
"""
Simple and Robust 3D Reconstruction Methods

This script focuses on reliable methods that don't require complex dependencies:
- Marching Cubes (multiple variants)
- Direct Voxel to Mesh
- Convex Hull
- Screened Poisson (via PyMeshLab if available)
"""

import numpy as np
from pathlib import Path
import json
import trimesh
from skimage import io, measure
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_closing
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


class SimpleReconstructor:
    """Simple and robust reconstruction methods"""

    def __init__(self, slices_dir: str):
        self.slices_dir = Path(slices_dir)
        self.volume = None
        self.voxel_size = 1.0

    def load_slices(self) -> np.ndarray:
        """Load PNG slices into 3D volume"""
        slice_files = sorted(self.slices_dir.glob("slice_*.png"))

        if not slice_files:
            raise ValueError(f"No slices found in {self.slices_dir}")

        # Load first slice for dimensions
        first = io.imread(slice_files[0])
        if len(first.shape) == 3:
            first = first[:, :, 0]

        # Create volume
        volume = np.zeros((len(slice_files), *first.shape), dtype=np.uint8)

        for i, f in enumerate(tqdm(slice_files, desc="Loading")):
            img = io.imread(f)
            if len(img.shape) == 3:
                img = img[:, :, 0]
            volume[i] = img

        self.volume = volume
        print(f"Volume: {volume.shape}")
        return volume

    def method_marching_cubes_basic(self) -> trimesh.Trimesh:
        """Basic Marching Cubes without smoothing"""
        print("Method: Marching Cubes (Basic)")
        verts, faces, normals, _ = measure.marching_cubes(
            self.volume, level=127, spacing=(self.voxel_size,) * 3
        )
        return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)

    def method_marching_cubes_smooth(self, sigma: float = 2.0) -> trimesh.Trimesh:
        """Marching Cubes with Gaussian smoothing"""
        print(f"Method: Marching Cubes (Smoothed σ={sigma})")
        volume_smooth = gaussian_filter(self.volume.astype(float), sigma=sigma)
        verts, faces, normals, _ = measure.marching_cubes(
            volume_smooth, level=127, spacing=(self.voxel_size,) * 3
        )
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
        return mesh

    def method_marching_cubes_filled(self) -> trimesh.Trimesh:
        """Marching Cubes with hole filling preprocessing"""
        print("Method: Marching Cubes (Hole-Filled)")

        # Binary threshold
        binary = self.volume > 127

        # Fill holes slice by slice
        filled = np.zeros_like(binary)
        for i in range(binary.shape[0]):
            filled[i] = binary_fill_holes(binary[i])

        # Apply morphological closing
        filled = binary_closing(filled, iterations=2)

        # Convert back to uint8
        volume_filled = (filled * 255).astype(np.uint8)

        verts, faces, normals, _ = measure.marching_cubes(
            volume_filled, level=127, spacing=(self.voxel_size,) * 3
        )
        return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)

    def method_voxel_direct(self) -> trimesh.Trimesh:
        """Direct voxel to mesh conversion"""
        print("Method: Voxel Direct")
        binary = self.volume > 127
        voxel_grid = trimesh.voxel.VoxelGrid(encoding=binary)
        return voxel_grid.marching_cubes

    def method_convex_hull(self) -> trimesh.Trimesh:
        """Convex hull of surface points"""
        print("Method: Convex Hull")
        verts, _, _, _ = measure.marching_cubes(
            self.volume, level=127, spacing=(self.voxel_size,) * 3
        )
        # Subsample for speed
        if len(verts) > 5000:
            idx = np.random.choice(len(verts), 5000, replace=False)
            verts = verts[idx]
        points = trimesh.points.PointCloud(verts)
        return points.convex_hull

    def method_dual_contouring(self) -> trimesh.Trimesh:
        """Marching Cubes with different threshold for dual contouring effect"""
        print("Method: Dual Contouring (Multi-threshold)")

        # Use median threshold instead of fixed
        threshold = np.median(self.volume[self.volume > 0])

        volume_smooth = gaussian_filter(self.volume.astype(float), sigma=1.5)
        verts, faces, normals, _ = measure.marching_cubes(
            volume_smooth, level=threshold, spacing=(self.voxel_size,) * 3
        )
        return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)

    def method_multiscale(self) -> trimesh.Trimesh:
        """Multiscale smoothing approach"""
        print("Method: Multiscale Marching Cubes")

        # Apply multiple scales of smoothing
        v1 = gaussian_filter(self.volume.astype(float), sigma=0.5)
        v2 = gaussian_filter(self.volume.astype(float), sigma=2.0)
        v3 = gaussian_filter(self.volume.astype(float), sigma=4.0)

        # Weighted combination
        volume_multi = 0.5 * v1 + 0.3 * v2 + 0.2 * v3

        verts, faces, normals, _ = measure.marching_cubes(
            volume_multi, level=127, spacing=(self.voxel_size,) * 3
        )
        return trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)


def calculate_porosity(volume: np.ndarray, threshold: int = 127) -> float:
    """Calculate porosity from volume data"""
    binary = volume > threshold
    total_voxels = binary.size
    solid_voxels = np.sum(binary)
    pore_voxels = total_voxels - solid_voxels
    porosity = pore_voxels / total_voxels
    return float(porosity)


def compare_with_ground_truth(pred_mesh: trimesh.Trimesh,
                              gt_mesh: trimesh.Trimesh,
                              pred_volume: np.ndarray = None,
                              gt_volume: np.ndarray = None,
                              n_samples: int = 5000) -> dict:
    """Compare predicted mesh with ground truth"""
    from scipy.spatial.distance import cdist

    # Sample points
    pred_pts = pred_mesh.sample(n_samples)
    gt_pts = gt_mesh.sample(n_samples)

    # Chamfer distance
    d1 = cdist(pred_pts, gt_pts)
    d2 = cdist(gt_pts, pred_pts)
    chamfer = (np.mean(np.min(d1, axis=1)) + np.mean(np.min(d2, axis=1))) / 2

    # Hausdorff distance
    hausdorff = max(np.max(np.min(d1, axis=1)), np.max(np.min(d2, axis=1)))

    # Volume metrics
    vol_ratio = abs(pred_mesh.volume) / abs(gt_mesh.volume) if gt_mesh.volume != 0 else 0
    area_ratio = pred_mesh.area / gt_mesh.area if gt_mesh.area != 0 else 0

    results = {
        "chamfer_distance": float(chamfer),
        "hausdorff_distance": float(hausdorff),
        "volume_ratio": float(vol_ratio),
        "area_ratio": float(area_ratio),
        "n_vertices": len(pred_mesh.vertices),
        "n_faces": len(pred_mesh.faces),
        "gt_volume": float(abs(gt_mesh.volume)),
        "pred_volume": float(abs(pred_mesh.volume)),
        "gt_area": float(gt_mesh.area),
        "pred_area": float(pred_mesh.area)
    }

    # Calculate porosity if volumes provided
    if pred_volume is not None and gt_volume is not None:
        gt_porosity = calculate_porosity(gt_volume)
        pred_porosity = calculate_porosity(pred_volume)
        porosity_error = abs(gt_porosity - pred_porosity)
        porosity_ratio = pred_porosity / gt_porosity if gt_porosity > 0 else 0

        results.update({
            "gt_porosity": float(gt_porosity),
            "pred_porosity": float(pred_porosity),
            "porosity_error": float(porosity_error),
            "porosity_ratio": float(porosity_ratio)
        })

    return results


def process_single_dataset(dataset_dir: str, output_dir: str = "results_simple"):
    """Process one dataset with all simple methods"""
    dataset_path = Path(dataset_dir)
    dataset_name = dataset_path.name

    print(f"\n{'='*60}")
    print(f"Processing: {dataset_name}")
    print(f"{'='*60}\n")

    # Setup
    slices_dir = dataset_path / "png_slices"
    gt_file = dataset_path / "synthetic_volume.obj"
    out_path = Path(output_dir) / dataset_name
    out_path.mkdir(parents=True, exist_ok=True)

    # Load
    reconstructor = SimpleReconstructor(slices_dir)
    gt_volume = reconstructor.load_slices()  # Store ground truth volume
    gt_mesh = trimesh.load(gt_file)

    # Calculate ground truth porosity
    gt_porosity = calculate_porosity(gt_volume)
    print(f"Ground truth porosity: {gt_porosity:.4f} ({gt_porosity*100:.2f}%)\n")

    # Methods
    methods = {
        "mc_basic": reconstructor.method_marching_cubes_basic,
        "mc_smooth": lambda: reconstructor.method_marching_cubes_smooth(sigma=2.0),
        "mc_filled": reconstructor.method_marching_cubes_filled,
        "voxel_direct": reconstructor.method_voxel_direct,
        "convex_hull": reconstructor.method_convex_hull,
        "dual_contour": reconstructor.method_dual_contouring,
        "multiscale": reconstructor.method_multiscale
    }

    results = {}

    for name, method in methods.items():
        try:
            mesh = method()

            # Save
            mesh.export(str(out_path / f"{name}.obj"))

            # Compare - pass volumes for porosity calculation
            metrics = compare_with_ground_truth(
                mesh, gt_mesh,
                pred_volume=reconstructor.volume,
                gt_volume=gt_volume
            )
            metrics["success"] = True
            results[name] = metrics

            # Print with porosity if available
            if "porosity_error" in metrics:
                print(f"  ✓ {name}: Chamfer={metrics['chamfer_distance']:.3f}, "
                      f"Vol_ratio={metrics['volume_ratio']:.3f}, "
                      f"Porosity_err={metrics['porosity_error']:.4f}")
            else:
                print(f"  ✓ {name}: Chamfer={metrics['chamfer_distance']:.3f}, "
                      f"Vol_ratio={metrics['volume_ratio']:.3f}")

        except Exception as e:
            print(f"  ✗ {name}: {str(e)}")
            results[name] = {"success": False, "error": str(e)}

    # Save results
    with open(out_path / "results.json", 'w') as f:
        json.dump(results, f, indent=2)

    return results


def process_all_datasets(base_dir: str = "synthetic_pfibs",
                         output_dir: str = "results_simple"):
    """Process all datasets"""
    datasets = sorted(Path(base_dir).glob("synthetic_*"))
    all_results = {}

    for ds in datasets:
        if ds.is_dir():
            try:
                results = process_single_dataset(str(ds), output_dir)
                all_results[ds.name] = results
            except Exception as e:
                print(f"Error in {ds.name}: {e}")
                all_results[ds.name] = {"error": str(e)}

    # Save summary
    out = Path(output_dir)
    out.mkdir(exist_ok=True)
    with open(out / "summary.json", 'w') as f:
        json.dump(all_results, f, indent=2)

    # Print summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}\n")

    method_names = ["mc_basic", "mc_smooth", "mc_filled", "voxel_direct",
                   "convex_hull", "dual_contour", "multiscale"]

    for method in method_names:
        chamfers = []
        vol_ratios = []
        porosity_errors = []

        for ds_name, res in all_results.items():
            if method in res and res[method].get("success"):
                chamfers.append(res[method]["chamfer_distance"])
                vol_ratios.append(res[method]["volume_ratio"])
                if "porosity_error" in res[method]:
                    porosity_errors.append(res[method]["porosity_error"])

        if chamfers:
            output = f"{method:20s}: Chamfer={np.mean(chamfers):.4f}±{np.std(chamfers):.4f}  "
            output += f"VolRatio={np.mean(vol_ratios):.3f}±{np.std(vol_ratios):.3f}"
            if porosity_errors:
                output += f"  PorosityErr={np.mean(porosity_errors):.4f}±{np.std(porosity_errors):.4f}"
            print(output)

    print(f"\nResults saved to {output_dir}/")
    return all_results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Simple 3D Reconstruction")
    parser.add_argument("--dataset", type=str, help="Single dataset path")
    parser.add_argument("--all", action="store_true", help="Process all datasets")
    parser.add_argument("--base-dir", type=str, default="synthetic_pfibs")
    parser.add_argument("--output-dir", type=str, default="results_simple")

    args = parser.parse_args()

    if args.all:
        process_all_datasets(args.base_dir, args.output_dir)
    elif args.dataset:
        process_single_dataset(args.dataset, args.output_dir)
    else:
        parser.print_help()
