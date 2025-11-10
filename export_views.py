# export_views.py
# Carga pointCloud_norm.ply y exporta:
#  - view_XY.png, view_XZ.png, view_YZ.png (proyecciones 2D)
#  - view_3D.png (dispersión 3D)

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

PLY = 'pointCloud_norm.ply'

def load_ply_xyzrgb(path):
    with open(path, 'r') as f:
        header = True
        n = 0
        data = []
        for line in f:
            if header:
                if line.startswith('element vertex'):
                    n = int(line.strip().split()[-1])
                if line.strip() == 'end_header':
                    header = False
                continue
            parts = line.strip().split()
            if len(parts) < 6: 
                continue
            x,y,z = map(float, parts[:3])
            r,g,b = map(float, parts[3:6])
            data.append([x,y,z,r,g,b])
    arr = np.array(data, dtype=np.float64)
    if n and arr.shape[0] != n:
        print(f'Advertencia: header {n}, leídos {arr.shape[0]}')
    return arr

def proj_plot(pts, i, j, outname, title):
    plt.figure(figsize=(6,6))
    plt.scatter(pts[:, i], pts[:, j], s=1)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.grid(True)
    axn = ['X','Y','Z']
    plt.xlabel(axn[i]); plt.ylabel(axn[j])
    plt.title(title)
    plt.xlim(np.percentile(pts[:, i],[1,99]))
    plt.ylim(np.percentile(pts[:, j],[1,99]))
    plt.savefig(outname, dpi=300, bbox_inches='tight')
    plt.close()

def plot_3d(pts, outname):
    fig = plt.figure(figsize=(7,7))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=1)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Vista 3D (normalizada)')
    # encuadre: percentiles para que no se vean colas residuales
    xlim = np.percentile(pts[:,0],[1,99])
    ylim = np.percentile(pts[:,1],[1,99])
    zlim = np.percentile(pts[:,2],[1,99])
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_zlim(zlim)
    plt.savefig(outname, dpi=300, bbox_inches='tight')
    plt.close()

def main():
    pc = load_ply_xyzrgb(PLY)
    if pc.size == 0:
        raise RuntimeError('PLY vacío.')
    pts = pc[:, :3]

    proj_plot(pts, 0, 1, 'view_XY.png', 'Proyección XY')
    proj_plot(pts, 0, 2, 'view_XZ.png', 'Proyección XZ')
    proj_plot(pts, 1, 2, 'view_YZ.png', 'Proyección YZ')
    plot_3d(pts, 'view_3D.png')
    print('OK → view_XY.png, view_XZ.png, view_YZ.png, view_3D.png')

if __name__ == '__main__':
    main()
