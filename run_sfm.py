# run_sfm.py — Reconstrucción SfM mínima con tu K y tus fotos
import os, glob
import numpy as np
import cv2 as cv

IMAGES_GLOB = os.path.join('images','SfM_Photos','*.*')
K_NPY = os.path.join('intrinsics','iphone_K.npy')
D_NPY = os.path.join('intrinsics','iphone_D.npy')  # opcional

def load_images():
    paths = sorted(glob.glob(IMAGES_GLOB))
    if len(paths) < 2:
        raise RuntimeError(f'Necesitas >=2 imágenes en {IMAGES_GLOB}')
    imgs = [cv.imread(p) for p in paths]
    if any(im is None for im in imgs):
        raise RuntimeError('Alguna imagen no se pudo leer (extensión/ruta).')
    return imgs, paths

def undistort_all(imgs, K, D):
    if D is None:
        return imgs
    out = []
    for im in imgs:
        out.append(cv.undistort(im, K, D))
    return out

def sift_match(img1, img2):
    sift = cv.SIFT_create()
    k1, d1 = sift.detectAndCompute(img1, None)
    k2, d2 = sift.detectAndCompute(img2, None)
    if d1 is None or d2 is None:
        raise RuntimeError('SIFT sin descriptores: fotos malas o sin textura.')
    bf = cv.BFMatcher()
    matches = bf.knnMatch(d1, d2, k=2)
    good = [m for m,n in matches if m.distance < 0.75*n.distance]
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    return p1, p2

def estimate_pose(K, p1, p2):
    # Normaliza con undistortPoints → coords en plano focal (f=1)
    p1n = cv.undistortPoints(p1[:,None,:], K, None)
    p2n = cv.undistortPoints(p2[:,None,:], K, None)
    E, mask = cv.findEssentialMat(p1n, p2n, focal=1.0, pp=(0,0),
                                  method=cv.RANSAC, prob=0.999, threshold=1.0)
    if E is None:
        raise RuntimeError('No se pudo estimar EssentialMat.')
    inliers, R, t, mask2 = cv.recoverPose(E, p1, p2, cameraMatrix=K)
    return R, t, mask2.ravel().astype(bool)

def triangulate_linear(K, R, t, pts1, pts2, img1):
    # Cámara 1 como referencia: [I|0], Cámara 2: [R|t]
    P1 = K @ np.hstack([np.eye(3), np.zeros((3,1))])
    P2 = K @ np.hstack([R, t.reshape(3,1)])
    # Triangula con OpenCV (más robusto que hacer SVD manual en 4x4)
    pts1_h = pts1.T
    pts2_h = pts2.T
    X_h = cv.triangulatePoints(P1, P2, pts1_h, pts2_h)  # 4xN
    X = (X_h[:3] / X_h[3]).T  # Nx3

    # Colores desde img1
    img1_rgb = cv.cvtColor(img1, cv.COLOR_BGR2RGB)
    cols = []
    for (x,y) in pts1:
        xi, yi = int(round(x)), int(round(y))
        xi = np.clip(xi, 0, img1_rgb.shape[1]-1)
        yi = np.clip(yi, 0, img1_rgb.shape[0]-1)
        cols.append(img1_rgb[yi, xi])
    cols = np.array(cols)
    return X, cols

def save_ply(vertices, colors, path):
    vertices = vertices.reshape(-1,3)
    colors   = colors.reshape(-1,3)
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
''' % len(vertices))
        for (x,y,z),(r,g,b) in zip(vertices, colors):
            f.write(f'{x} {y} {z} {int(r)} {int(g)} {int(b)}\n')

def main():
    # Carga K (+D si existe)
    if not os.path.isfile(K_NPY):
        raise FileNotFoundError('Falta intrinsics/iphone_K.npy')
    K = np.load(K_NPY).astype(np.float64)
    D = np.load(D_NPY).astype(np.float64) if os.path.isfile(D_NPY) else None
    print('K:\n', K)
    print('D:', ('none' if D is None else D.tolist()))

    # Carga imágenes (y opcionalmente las undistorsiona)
    imgs, paths = load_images()
    imgs_u = undistort_all(imgs, K, D)

    # Tomamos la 1ª imagen como referencia y emparejamos con cada siguiente
    X_all, C_all = [], []
    ref = imgs_u[0]
    for i in range(1, len(imgs_u)):
        print(f'>> Emparejando {os.path.basename(paths[0])} vs {os.path.basename(paths[i])}')
        p1, p2 = sift_match(ref, imgs_u[i])
        if len(p1) < 30:
            print('   Muy pocos matches, me lo salto.')
            continue
        R, t, inl = estimate_pose(K, p1, p2)
        p1_inl, p2_inl = p1[inl], p2[inl]
        X, C = triangulate_linear(K, R, t, p1_inl, p2_inl, ref)
        X_all.append(X); C_all.append(C)
        print(f'   Inliers: {inl.sum()}  Puntos 3D añadidos: {len(X)}')

    if not X_all:
        raise RuntimeError('No se generaron puntos 3D (dataset pobre o errores).')

    X_all = np.vstack(X_all)
    C_all = np.vstack(C_all)
    save_ply(X_all, C_all, 'pointCloud.ply')
    print(f'OK → pointCloud.ply  (total puntos: {len(X_all)})')

if __name__ == '__main__':
    main()
