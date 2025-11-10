cat > report_sfm.md << 'EOF'
# 3D Reconstruction for Robotic Manipulation — Coursework 1 (7CCEMSAP)

**Student:** Youssef — K25116399  
**Camera:** iPhone (3024×4032)  
**Date:** 10/11/2025  

---

## 1. Objective
Build a sparse 3D model from multi-view images and prepare it for robotic manipulation. The iPhone camera was calibrated, relative poses were recovered using the Essential matrix, 3D points were triangulated, and a coloured point cloud was exported for integration in Gazebo/ROS.

---

## 2. Methodology

### 2.1 Data acquisition & calibration
- **Images:** 23 views taken around the object (uniform lighting, high overlap, neutral background).  
- **Intrinsics (K, D):** obtained from iPhone monocular pinhole calibration.

**K (iPhone) used:**
\[
K=\begin{bmatrix}
3681.09 & 0 & 1753.16\\
0 & 3671.80 & 2063.44\\
0 & 0 & 1
\end{bmatrix},\quad
D=[0.1275,\;-0.4031,\;-0.0167,\;0.0137,\;0]
\]

**Sample matches (1st vs 2nd image):**  
![SIFT matches](matches_preview.jpg)

**Notes:** Undistortion applied with `cv.undistort` where needed.

### 2.2 Feature extraction & matching
- SIFT keypoints per image; BFMatcher with Lowe’s ratio 0.75.  
- Reference image = first view; matched against all others.  
- RANSAC removes outliers.

### 2.3 Pose estimation
- Normalise with `cv.undistortPoints`.  
- Estimate Essential matrix with `cv.findEssentialMat` (RANSAC).  
- Recover relative pose with `cv.recoverPose` → \((R_i,t_i)\).

### 2.4 Triangulation
- \(P_1 = K[I|0]\), \(P_2 = K[R|t]\).  
- `cv.triangulatePoints` → homogeneous → Euclidean 3D.  
- Colours sampled from the reference image.

### 2.5 Post-processing
- Z-score filtering (|z| ≤ 3).  
- Cheirality (z > 0) + percentile crop (1–99%).  
- Recentre at centroid; scale to unit span for clean visualisation.

---

## 3. Results

**Reconstruction size:**  
- Raw points: **1932**  
- After cleaning (z-score): **1902**  
- After cheirality + percentiles: **1812**

**Bounding box (raw):** Δx = 12.18, Δy = 12.24, Δz = 33.94  
**Normalised spans:** Δx = 0.299, Δy = 0.162, Δz = 1.000

**Projections of the normalised cloud:**

<p align="center">
<img src="view_XY.png" alt="XY" width="32%">
<img src="view_XZ.png" alt="XZ" width="32%">
<img src="view_YZ.png" alt="YZ" width="32%">
</p>

**3D view (normalised):**  
![3D](view_3D.png)

**Point cloud files:**  
- `pointCloud.ply` (raw)  
- `pointCloud_clean.ply` (z-score filtered)  
- `pointCloud_norm.ply` (centred + unit-scale)

**Observations:**  
- Inliers per pair (examples): 62, 65, 72, **668**, 105, 169…  
- Stable cloud after normalisation; outliers < 2%.  
- Limitations: sparse only; no bundle adjustment or MVS.

---

## 4. Robotic application
- Import `pointCloud_norm.ply` in Gazebo/ROS for grasp planning.  
- Segment planes/edges (PCL) or generate grasp candidates (e.g., GPD/GraspNet).  
- Plan a parallel-jaw grasp on stable regions; simulate in RViz/Gazebo.  
- **Video (≤2 min):** show point cloud + grasp demo.

---

## 5. Discussion & Future Work
- Add bundle adjustment to refine \((R,t)\) and points.  
- Move from sparse to dense reconstruction (MVS).  
- Stronger outlier rejection (epipolar + reprojection error).  
- Mesh generation (Poisson/ball-pivoting) for CAD-ready surfaces.

---

## 6. Reproducibility
```bash
# Environment
python3 -m venv .venv && source .venv/bin/activate
pip install opencv-python numpy matplotlib

# Intrinsics
ls intrinsics/iphone_K.npy intrinsics/iphone_D.npy

# Reconstruction
python run_sfm.py

# Diagnosis & cleaning
python diagnose_ply.py
python clean_normalize_ply.py

# Export visualisations
python export_views.py
