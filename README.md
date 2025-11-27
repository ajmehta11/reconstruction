# 3D Reconstruction from 2D Slices

A comprehensive Python toolkit for reconstructing 3D meshes from 2D image slices using multiple reconstruction algorithms. This project focuses on reliable, robust methods suitable for porous fiber material analysis and medical imaging applications.

## Overview

This project provides implementations of various 3D reconstruction methods and tools for comparing their performance. It processes stacks of 2D PNG slices and generates 3D mesh representations using algorithms ranging from basic Marching Cubes to advanced multiscale approaches.

## Setup

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Installation

1. **Clone or download this repository**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   The required packages include:
   - `numpy` - Numerical operations
   - `scipy` - Scientific computing (filters, distance calculations)
   - `scikit-image` - Image processing and Marching Cubes algorithm
   - `trimesh` - 3D mesh processing and manipulation
   - `open3d` - Advanced 3D data processing
   - `matplotlib` - Visualization and figure generation
   - `tqdm` - Progress bars
   - `Pillow` - Image loading
   - `pandas` - Data analysis
   - `seaborn` - Statistical visualizations

3. **Verify installation:**
   ```bash
   python -c "import numpy, trimesh, skimage; print('Setup successful!')"
   ```

## Project Structure

```
reconstruction/
├── reconstruct_simple.py         # Main reconstruction script
├── compare_methods.py            # Results comparison and analysis
├── generate_poster_figures.py   # Publication-quality figure generation
├── test_poster_figures.py        # Test figure generation with synthetic data
├── requirements.txt              # Python dependencies
├── synthetic_pfibs/             # Input data directory (PNG slices)
└── results_simple/              # Output directory (generated meshes)
```

## Python Files

### 1. `reconstruct_simple.py` (Main Reconstruction Script)

The core reconstruction engine implementing multiple 3D reconstruction algorithms.

**Key Components:**

- **SimpleReconstructor Class**: Orchestrates the reconstruction process
- **7 Reconstruction Methods**: Different approaches to 3D reconstruction
- **Evaluation Metrics**: Chamfer distance, Hausdorff distance, volume/area ratios, porosity
- **Batch Processing**: Process single or multiple datasets

**Usage:**
```bash
# Process a single dataset
python reconstruct_simple.py --dataset synthetic_pfibs/synthetic_0

# Process all datasets
python reconstruct_simple.py --all

# Custom directories
python reconstruct_simple.py --all --base-dir my_data --output-dir my_results
```

**Output:**
- `.obj` mesh files for each reconstruction method
- `results.json` with detailed metrics
- `summary.json` with aggregated statistics

### 2. `compare_methods.py` (Results Analysis)

Analyzes and compares reconstruction results across datasets and methods.

**Features:**
- Summary statistics (mean, std, min, max) for all metrics
- Method ranking by performance
- Comparison visualizations (box plots, heatmaps)
- CSV export for further analysis

**Usage:**
```bash
# Analyze results and create visualizations
python compare_methods.py results_simple/

# Export comparison table
python compare_methods.py results_simple/ --export-csv comparison.csv

# Custom output location
python compare_methods.py results_simple/ --output my_viz.png
```

### 3. `generate_poster_figures.py` (Publication Figures)

Generates high-quality figures for academic presentations.

**Generated Figures:**
1. **Method Comparison**: Bar charts showing Chamfer distance, volume ratio, and porosity error
2. **Performance Heatmap**: Dataset × Method performance matrices
3. **Distribution Boxplots**: Statistical distributions for all metrics
4. **Ranking Summary**: Method rankings and top performance frequency
5. **Summary Table**: Comprehensive statistics table
6. **Performance vs Complexity**: Scatter plots of accuracy vs mesh size

**Usage:**
```bash
# Generate all figures
python generate_poster_figures.py results_simple/

# Generate specific figure
python generate_poster_figures.py results_simple/ --figure 1

# Custom output directory
python generate_poster_figures.py results_simple/ --output-dir figures/
```

---

## Detailed Method Explanations (`reconstruct_simple.py`)

### Class: `SimpleReconstructor`

Main class that handles loading 2D slices and applying reconstruction algorithms.

#### **`__init__(self, slices_dir: str)`**

**Purpose:** Initialize the reconstructor with a directory containing PNG slices.

**Parameters:**
- `slices_dir` (str): Path to directory containing slice images

**What it does:**
- Stores the path to slice images
- Initializes volume storage (set to None initially)
- Sets default voxel size to 1.0 (isotropic spacing)

**Example:**
```python
reconstructor = SimpleReconstructor("synthetic_pfibs/synthetic_0/png_slices")
```

---

#### **`load_slices(self) -> np.ndarray`**

**Purpose:** Load all PNG slices into a 3D numpy array (volume).

**Returns:**
- `np.ndarray`: 3D volume with shape (depth, height, width)

**What it does:**
1. Finds all files matching pattern `slice_*.png` in the slices directory
2. Sorts files to ensure correct ordering
3. Loads first slice to determine dimensions (height × width)
4. Converts color images to grayscale (takes first channel if RGB/RGBA)
5. Creates a 3D volume array to hold all slices
6. Iteratively loads each slice and stores it in the volume
7. Displays progress bar using tqdm
8. Stores volume in `self.volume` for later use
9. Prints final volume dimensions

**Example:**
```python
volume = reconstructor.load_slices()
# Output: "Volume: (100, 512, 512)" - 100 slices of 512×512 images
```

---

#### **`method_marching_cubes_basic(self) -> trimesh.Trimesh`**

**Purpose:** Basic Marching Cubes reconstruction without any preprocessing.

**Returns:**
- `trimesh.Trimesh`: 3D mesh object

**Algorithm:**
1. Uses scikit-image's `measure.marching_cubes` function
2. Applies threshold of 127 (middle of 0-255 grayscale range)
3. Uses isotropic voxel spacing (1.0 in all directions)
4. Extracts isosurface at threshold level
5. Returns mesh with vertices, faces, and computed normals

**Mathematical Foundation:**
- Marching Cubes divides 3D volume into voxel cubes
- For each cube, determines which edges the isosurface crosses
- Connects edge intersections to form triangular faces
- Creates watertight surface mesh

**Use Case:** Fastest method, good baseline for comparison.

**Limitations:** Can be noisy without smoothing, sensitive to input data quality.

---

#### **`method_marching_cubes_smooth(self, sigma: float = 2.0) -> trimesh.Trimesh`**

**Purpose:** Marching Cubes with Gaussian smoothing preprocessing.

**Parameters:**
- `sigma` (float): Standard deviation for Gaussian kernel (default: 2.0)

**Returns:**
- `trimesh.Trimesh`: Smoothed 3D mesh

**Algorithm:**
1. Converts volume to float for filtering
2. Applies 3D Gaussian filter to entire volume
3. Gaussian kernel size: ~6×sigma (99% of distribution)
4. Smooths out noise and small irregularities
5. Runs Marching Cubes on smoothed volume
6. Threshold: 127, same as basic method

**Mathematical Foundation:**
- Gaussian filter: G(x,y,z) = (1/√(2πσ²))³ × exp(-(x²+y²+z²)/(2σ²))
- Each voxel is replaced by weighted average of neighbors
- Weights decrease with distance according to Gaussian distribution
- Removes high-frequency noise while preserving overall structure

**Use Case:** Smoother surfaces, better for noisy data, reduces mesh complexity.

**Trade-offs:**
- Pros: Cleaner meshes, fewer artifacts
- Cons: Can lose fine details, may blur sharp edges

---

#### **`method_marching_cubes_filled(self) -> trimesh.Trimesh`**

**Purpose:** Marching Cubes with hole filling and morphological closing.

**Returns:**
- `trimesh.Trimesh`: Mesh with filled holes

**Algorithm:**
1. **Binary Thresholding**: Convert volume to binary (>127 = True)
2. **Slice-by-Slice Hole Filling**:
   - Iterate through each 2D slice
   - Apply `binary_fill_holes` (fills enclosed regions)
   - Finds connected components and fills interior holes
3. **Morphological Closing**:
   - Applies dilation followed by erosion
   - Iterations=2 (small structural element)
   - Closes small gaps and connects nearby regions
4. **Convert back to uint8** (0-255 range)
5. **Run Marching Cubes** on processed volume

**Mathematical Foundation:**
- Hole filling: Flood fill from borders, subtract from complement
- Morphological closing: (A ⊕ B) ⊖ B where ⊕=dilation, ⊖=erosion
- Removes small holes, smooths contours, bridges small gaps

**Use Case:** Porous materials, incomplete scans, data with gaps.

**Limitations:** May over-fill intentional pores, alters topology.

---

#### **`method_voxel_direct(self) -> trimesh.Trimesh`**

**Purpose:** Direct conversion from binary voxel grid to mesh.

**Returns:**
- `trimesh.Trimesh`: Mesh from voxel representation

**Algorithm:**
1. **Binary Conversion**: Threshold volume at 127
2. **Create VoxelGrid**: trimesh's voxel data structure
3. **Marching Cubes**: Internally applies MC to voxel grid
4. **Direct Output**: Returns mesh without intermediate processing

**What makes it different:**
- Uses trimesh's optimized voxel-to-mesh pipeline
- No preprocessing or smoothing
- Aligned to voxel grid (blocky appearance possible)
- Fast, simple, deterministic

**Use Case:** When voxel-accurate representation is needed, CAD-like models.

**Characteristics:**
- Tends to produce more vertices/faces than smoothed methods
- Preserves exact voxel boundaries
- Can appear blocky or stepped

---

#### **`method_convex_hull(self) -> trimesh.Trimesh`**

**Purpose:** Construct convex hull of surface points.

**Returns:**
- `trimesh.Trimesh`: Convex hull mesh

**Algorithm:**
1. **Extract Surface Points**: Run Marching Cubes to get vertices
2. **Subsample** (if >5000 points):
   - Randomly select 5000 points
   - Reduces computation time
   - Maintains overall shape
3. **Create Point Cloud**: Convert to trimesh PointCloud
4. **Compute Convex Hull**:
   - Uses QuickHull or similar algorithm
   - Finds minimal convex polyhedron containing all points

**Mathematical Foundation:**
- Convex hull: Smallest convex set containing all points
- Point p is in hull if: p = Σ(λᵢ·vᵢ) where Σλᵢ=1, λᵢ≥0
- QuickHull algorithm: O(n log n) average complexity
- Incrementally builds facets, discarding interior points

**Use Case:**
- Simplified outer boundary
- Volume estimation
- Fast approximation

**Limitations:**
- **Cannot represent concave features**
- Loses all internal structure
- Poor for porous or hollow objects
- Over-estimates volume for complex shapes

---

#### **`method_dual_contouring(self) -> trimesh.Trimesh`**

**Purpose:** Adaptive thresholding variant of Marching Cubes.

**Returns:**
- `trimesh.Trimesh`: Mesh using median-based threshold

**Algorithm:**
1. **Adaptive Threshold**:
   - Calculates median of non-zero voxels
   - Ignores background (value=0)
   - More robust to varying intensities
2. **Light Smoothing**: Gaussian filter with σ=1.5
3. **Marching Cubes**: Extracts isosurface at median level

**What makes it different:**
- **Dynamic threshold** instead of fixed 127
- Adapts to each dataset's intensity distribution
- Better for varying acquisition parameters
- Named "dual contouring" as it targets the median contour

**Use Case:**
- Variable image intensities
- Different imaging modalities
- Inconsistent preprocessing

**Advantages:**
- More robust to brightness variations
- Self-calibrating
- Good for multi-source data

---

#### **`method_multiscale(self) -> trimesh.Trimesh`**

**Purpose:** Combines multiple smoothing scales for robust reconstruction.

**Returns:**
- `trimesh.Trimesh`: Multi-scale filtered mesh

**Algorithm:**
1. **Three Scale Filters**:
   - **Fine scale** (σ=0.5): Preserves details, captures texture
   - **Medium scale** (σ=2.0): Balances detail and smoothness
   - **Coarse scale** (σ=4.0): Captures overall shape
2. **Weighted Combination**:
   - Fine: 50% weight (primary structure)
   - Medium: 30% weight (transition features)
   - Coarse: 20% weight (global shape)
   - Formula: V_multi = 0.5×V₁ + 0.3×V₂ + 0.2×V₃
3. **Marching Cubes**: On combined volume
4. **Fixed threshold**: 127

**Mathematical Foundation:**
- Multi-resolution analysis
- Scale-space theory: f(x,σ) = f(x) * G(x,σ)
- Combines information across frequency spectrum
- Balances noise reduction with feature preservation

**Use Case:**
- Best all-around method
- When both details and global shape matter
- Noisy data with important fine features

**Advantages:**
- Robust to noise
- Preserves important details
- Smooth yet detailed results
- Good generalization

**Computational Cost:** Highest (3× filtering operations)

---

### Utility Functions

#### **`compare_with_ground_truth(...) -> dict`**

**Purpose:** Comprehensive comparison between predicted and ground truth meshes.

**Parameters:**
- `pred_mesh` (trimesh.Trimesh): Reconstructed mesh
- `gt_mesh` (trimesh.Trimesh): Ground truth mesh
- `pred_volume` (np.ndarray, optional): Predicted volume data
- `gt_volume` (np.ndarray, optional): Ground truth volume data
- `n_samples` (int): Number of points to sample (default: 5000)

**Returns:**
- `dict`: Dictionary with metrics

**Metrics Calculated:**

1. **Chamfer Distance**:
   - Measures geometric similarity
   - Formula: CD = (1/|X|)Σmin||x-y|| + (1/|Y|)Σmin||y-x||
   - Average of bidirectional nearest-neighbor distances
   - Lower is better (0 = perfect match)

2. **Hausdorff Distance**:
   - Measures maximum error
   - Formula: H = max(sup_x inf_y d(x,y), sup_y inf_x d(y,x))
   - Worst-case distance metric
   - Sensitive to outliers

3. **Volume Ratio**:
   - Ratio: V_pred / V_gt
   - Ideal: 1.0
   - <1.0: under-estimation
   - >1.0: over-estimation

4. **Area Ratio**:
   - Ratio: A_pred / A_gt
   - Surface area comparison
   - Indicates smoothness/complexity differences

5. **Porosity Error** (if volumes provided):
   - Absolute difference: |ϕ_pred - ϕ_gt|
   - Direct measure of material property accuracy

6. **Porosity Ratio** (if volumes provided):
   - Ratio: ϕ_pred / ϕ_gt
   - Relative porosity accuracy

**Algorithm:**
1. Sample points uniformly from both meshes
2. Compute pairwise distance matrices using cdist
3. Find minimum distances in both directions
4. Calculate Chamfer (mean) and Hausdorff (max)
5. Extract mesh properties (volume, area)
6. Calculate ratios and errors
7. Calculate porosity if volume data provided

**Use Case:** Validation, method comparison, accuracy assessment.

---

#### **`process_single_dataset(dataset_dir: str, output_dir: str = "results_simple")`**

**Purpose:** Process one dataset with all reconstruction methods.

**Parameters:**
- `dataset_dir` (str): Path to dataset directory
- `output_dir` (str): Where to save results

**Workflow:**
1. **Setup**:
   - Extracts dataset name
   - Locates PNG slices directory
   - Finds ground truth OBJ file
   - Creates output directory

2. **Loading**:
   - Loads volume from PNG slices
   - Loads ground truth mesh
   - Calculates ground truth porosity

3. **Reconstruction**:
   - Iterates through all 7 methods
   - Wraps each in try-except for robustness
   - Saves each mesh as OBJ file
   - Computes metrics vs ground truth
   - Handles failures gracefully

4. **Output**:
   - Prints progress and results
   - Saves `results.json` with all metrics
   - Returns results dictionary

**Error Handling:**
- Each method isolated (one failure doesn't stop others)
- Errors logged in results with `"success": False`
- Continues processing remaining methods

---

#### **`process_all_datasets(base_dir: str = "synthetic_pfibs", output_dir: str = "results_simple")`**

**Purpose:** Batch process all datasets in a directory.

**Parameters:**
- `base_dir` (str): Directory containing multiple datasets
- `output_dir` (str): Where to save all results

**Workflow:**
1. **Discovery**:
   - Finds all subdirectories matching `synthetic_*`
   - Sorts alphabetically for consistent ordering

2. **Processing**:
   - Calls `process_single_dataset` for each
   - Aggregates results into `all_results` dict
   - Error handling per dataset

3. **Summary**:
   - Saves `summary.json` with all results
   - Computes aggregate statistics across datasets
   - Prints summary table with mean ± std for each method

4. **Output Statistics**:
   - Mean and standard deviation for:
     - Chamfer distance
     - Volume ratio
     - Porosity error (if available)
   - Method-wise performance overview

**Use Case:** Full experimental evaluation, method comparison across conditions.

---

## Quick Start Example

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run reconstruction on all datasets
python reconstruct_simple.py --all

# 3. Analyze results
python compare_methods.py results_simple/

# 4. Generate publication figures
python generate_poster_figures.py results_simple/
```

## Output Interpretation

### Metrics Guide

- **Chamfer Distance**: Lower is better. Typical good values: <10
- **Hausdorff Distance**: Lower is better. Maximum error metric
- **Volume Ratio**: Closer to 1.0 is better. Range: typically 0.8-1.2
- **Porosity Error**: Lower is better. Typical good values: <0.05
- **Area Ratio**: Closer to 1.0 is better

### Method Selection Guide

- **Best accuracy**: `multiscale` or `mc_smooth`
- **Fastest**: `mc_basic` or `voxel_direct`
- **Porous materials**: `mc_filled` or `multiscale`
- **Rough approximation**: `convex_hull`
- **Noisy data**: `mc_smooth` or `multiscale`

## Common Issues

**Issue**: `No slices found in directory`
- **Solution**: Ensure PNG files follow naming pattern `slice_*.png`

**Issue**: Memory error with large datasets
- **Solution**: Process datasets individually, reduce image resolution

**Issue**: Poor reconstruction quality
- **Solution**: Try different methods, adjust smoothing parameters, check input data quality

