# diagnose_ply.py
# Lee un PLY ASCII (x y z r g b), saca estadísticas básicas y guarda 3 proyecciones (XY/XZ/YZ).
# También hace una limpieza simple por outliers (z-score en distancia al centro) y guarda pointCloud_clean.ply.

import numpy as np
import matplotlib.pyplot as plt

PLY_IN  = 'pointCloud.ply'
PLY_OUT = 'pointCloud_clean.ply'

def load_ply_xyzrgb(path):
    with open(path, 'r') as f:
        header = True
        n = 0
        xyzrgb = []
        for line in f:
            if header:
                if line.startswith('element vertex'):
                    n = int(line.strip().split()[-1])
                if line.strip() == 'end_header':
                    header = False
                continue
            # Datos: x y z r g b
            parts = line.strip().split()
            if len(parts) < 6: 
                continue
            x, y, z = map(float, parts[:3])
            r, g, b = map(float, parts[3:6])
            xyzrgb.append([x, y, z, r, g, b])
        arr = np.array(xyzrgb, dtype=np.float64)
        if n and arr.shape[0] != n:
            print(f'Advertencia: header decía {n} vértices, leídos {arr.shape[0]}')
        return arr

def save_ply_xyzrgb(vertices_colors, path):
    vc = vertices_colors
    with open(path, 'w') as f:
        f.write('''ply
format ascii 1.0
element vertex %d
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
end_header
''' % vc.shape[0])
        for x,y,z,r,g,b in vc:
            f.write(f'{x} {y} {z} {int(r)} {int(g)} {int(b)}\n')

def plot_proj(points, i, j, outname, title):
    plt.figure()
    plt.scatter(points[:, i], points[:, j], s=1)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(True)
    axes = ['X','Y','Z']
    plt.xlabel(axes[i]); plt.ylabel(axes[j])
    plt.title(title)
    plt.xlim(np.percentile(points[:, i], [1, 99]))
    plt.ylim(np.percentile(points[:, j], [1, 99]))
    plt.savefig(outname, dpi=200, bbox_inches='tight')
    plt.close()

def main():
    pc = load_ply_xyzrgb(PLY_IN)
    if pc.size == 0:
        raise RuntimeError('PLY vacío o mal formateado.')
    pts = pc[:, :3]
    cols = pc[:, 3:]

    # Stats
    n = pts.shape[0]
    min_xyz = pts.min(axis=0)
    max_xyz = pts.max(axis=0)
    span = max_xyz - min_xyz
    ctr = pts.mean(axis=0)
    dists = np.linalg.norm(pts - ctr, axis=1)
    med_dist = np.median(dists)
    std_dist = np.std(dists)

    print(f'# puntos: {n}')
    print(f'BBox min: {min_xyz}')
    print(f'BBox max: {max_xyz}')
    print(f'Span (Δx,Δy,Δz): {span}')
    print(f'Centro: {ctr}')
    print(f'Distancias → mediana: {med_dist:.4f}, std: {std_dist:.4f}')

    # Proyecciones
    plot_proj(pts, 0, 1, 'proj_XY.png', 'Proyección XY')
    plot_proj(pts, 0, 2, 'proj_XZ.png', 'Proyección XZ')
    plot_proj(pts, 1, 2, 'proj_YZ.png', 'Proyección YZ')
    print('Guardadas: proj_XY.png, proj_XZ.png, proj_YZ.png')

    # Limpieza simple: keep |z-score| <= 3 en distancia al centro
    zscores = (dists - dists.mean()) / (dists.std() + 1e-9)
    keep = np.abs(zscores) <= 3.0
    kept = keep.sum()
    pct = 100.0 * kept / n
    pc_clean = pc[keep]
    save_ply_xyzrgb(pc_clean, PLY_OUT)
    print(f'Limpieza simple: {kept}/{n} ({pct:.1f}%) → {PLY_OUT}')

if __name__ == '__main__':
    main()

