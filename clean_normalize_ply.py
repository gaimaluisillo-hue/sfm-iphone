# clean_normalize_ply.py
# Toma pointCloud_clean.ply  -> filtra z<=0 y outliers por percentil
# -> recentra en el origen -> reescala a span máximo = 1
# -> guarda pointCloud_norm.ply

import numpy as np

IN_PLY  = 'pointCloud_clean.ply'   # entrada (ya filtrada leve)
OUT_PLY = 'pointCloud_norm.ply'    # salida normalizada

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
        print(f'Advertencia: header: {n}, leídos: {arr.shape[0]}')
    return arr

def save_ply_xyzrgb(vc, path):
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

def main():
    pc = load_ply_xyzrgb(IN_PLY)
    if pc.size == 0:
        raise RuntimeError('PLY vacío.')

    pts = pc[:, :3]
    cols = pc[:, 3:]

    n0 = len(pts)

    # 1) Cheirality básico: z > 0 (descarta puntos detrás de la cámara)
    keep = pts[:,2] > 0
    pts, cols = pts[keep], cols[keep]

    # 2) Recorte por percentiles por eje (1..99) para matar colas largas
    low = np.percentile(pts, 1, axis=0)
    high = np.percentile(pts, 99, axis=0)
    keep = np.all((pts >= low) & (pts <= high), axis=1)
    pts, cols = pts[keep], cols[keep]

    n1 = len(pts)

    # 3) Recentrar en el origen (restar centroide)
    ctr = pts.mean(axis=0)
    pts -= ctr

    # 4) Reescalar a span máximo = 1 (útil para visual)
    span = (pts.max(axis=0) - pts.min(axis=0)).max()
    if span > 0:
        pts /= span

    out = np.hstack([pts, cols])
    save_ply_xyzrgb(out, OUT_PLY)

    # Reporte
    span_vec = pts.max(axis=0) - pts.min(axis=0)
    print(f'Entraron: {n0}  | Tras z>0+percentiles: {n1}')
    print(f'Centro movido a ~0. Span por eje (X,Y,Z): {span_vec}')
    print(f'Guardado: {OUT_PLY}')

if __name__ == '__main__':
    main()
