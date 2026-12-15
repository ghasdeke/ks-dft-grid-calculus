"""A small ray tracer for ball-and-stick pictures (NumPy only): spheres, cylinders, and cones in parallel projection,
two lights with a soft shadow, glossy highlights, ambient occlusion, supersampling. Colours are computed in linear light.
figures.py uses it for the picture of water (Figure 10 of the article); nothing in the program ksgrid.py depends on it."""
import numpy as np

INF, EPS = np.inf, 1e-7
dot = lambda a, b: np.einsum('ij,ij->i', a, b)


def unit(v):
    v = np.asarray(v, float); return v/np.linalg.norm(v)


def linear(hex_or_rgb):
    """sRGB (hex string or 0..1 triple) -> linear RGB"""
    c = hex_or_rgb
    if isinstance(c, str): c = [int(c.lstrip('#')[i:i + 2], 16)/255 for i in (0, 2, 4)]
    c = np.asarray(c, float); return np.where(c <= 0.04045, c/12.92, ((c + 0.055)/1.055)**2.4)


class Material:
    def __init__(self, color, ks=0.35, shine=60, kd=1.0):
        self.color, self.ks, self.shine, self.kd = linear(color), ks, shine, kd


class Sphere:
    def __init__(self, c, r, mat): self.c, self.r, self.mat = np.asarray(c, float), float(r), mat

    def hit(self, O, D, normal=True):
        oc = O - self.c; b = dot(oc, D); disc = b*b - (dot(oc, oc) - self.r**2)
        t = np.full(len(O), INF); ok = disc > 0
        tt = -b[ok] - np.sqrt(disc[ok]); tt[tt < EPS] = INF; t[ok] = tt
        if not normal: return t
        N = np.zeros_like(O); h = np.isfinite(t); N[h] = (oc[h] + t[h, None]*D[h])/self.r
        return t, N


class Cylinder:
    """from p0 to p1 with flat caps"""
    def __init__(self, p0, p1, r, mat):
        self.p0 = np.asarray(p0, float); d = np.asarray(p1, float) - self.p0; self.L = np.linalg.norm(d); self.a = d/self.L
        self.r, self.mat = float(r), mat

    def hit(self, O, D, normal=True):
        a, r, L = self.a, self.r, self.L
        oc = O - self.p0; da = D @ a; oa = oc @ a; dp = D - da[:, None]*a; op = oc - oa[:, None]*a
        A = dot(dp, dp); B = dot(dp, op); C = dot(op, op) - r*r; disc = B*B - A*C
        t = np.full(len(O), INF); kind = np.zeros(len(O), int)
        ok = (disc > 0) & (A > 1e-14)
        ts = (-B[ok] - np.sqrt(disc[ok]))/A[ok]; s = oa[ok] + ts*da[ok]; good = (ts > EPS) & (s >= 0) & (s <= L)
        ts[~good] = INF; t[ok] = ts
        for s0, k in ((0.0, 1), (L, 2)):                                   # caps
            with np.errstate(divide='ignore', invalid='ignore'): tc = (s0 - oa)/da
            q = op + tc[:, None]*dp
            good = np.isfinite(tc) & (tc > EPS) & (dot(q, q) <= r*r) & (tc < t)
            t[good] = tc[good]; kind[good] = k
        if not normal: return t
        N = np.zeros_like(O); h = np.isfinite(t) & (kind == 0); N[h] = (op[h] + t[h, None]*dp[h])/r
        N[kind == 1] = -a; N[kind == 2] = a
        return t, N


class Cone:
    """base circle of radius r at p0, apex at p1"""
    def __init__(self, p0, p1, r, mat):
        self.p0, self.apex = np.asarray(p0, float), np.asarray(p1, float); d = self.p0 - self.apex
        self.h = np.linalg.norm(d); self.m = d/self.h; self.r, self.mat = float(r), mat; self.cos2 = self.h**2/(self.h**2 + r*r)

    def hit(self, O, D, normal=True):
        m, h, c2 = self.m, self.h, self.cos2
        co = O - self.apex; dm = D @ m; cm = co @ m
        A = dm*dm - c2; B = dm*cm - c2*dot(D, co); C = cm*cm - c2*dot(co, co); disc = B*B - A*C
        t = np.full(len(O), INF); cap = np.zeros(len(O), bool)
        ok = (disc > 0) & (np.abs(A) > 1e-14); sq = np.sqrt(disc[ok])
        for sign in (-1.0, 1.0):
            tr = (-B[ok] + sign*sq)/A[ok]; s = cm[ok] + tr*dm[ok]; good = (tr > EPS) & (s > 0) & (s <= h)
            tr[~good] = INF; t[ok] = np.minimum(t[ok], tr)
        with np.errstate(divide='ignore', invalid='ignore'): tc = (h - cm)/dm
        q = co + tc[:, None]*D - h*m
        good = np.isfinite(tc) & (tc > EPS) & (dot(q, q) <= self.r**2) & (tc < t)
        t[good] = tc[good]; cap[good] = True
        if not normal: return t
        N = np.zeros_like(O); hmask = np.isfinite(t) & ~cap
        v = co[hmask] + t[hmask, None]*D[hmask]; n = c2*v - (v @ m)[:, None]*m
        N[hmask] = n/np.linalg.norm(n, axis=1)[:, None]; N[cap] = m
        return t, N


def arrow(tail, tip, mat, rs=0.07, rh=0.18, lh=0.42):
    tail, tip = np.asarray(tail, float), np.asarray(tip, float); L = np.linalg.norm(tip - tail); u = (tip - tail)/L
    if L < 1.6*lh: f = L/(1.6*lh); rs, rh, lh = rs*f, rh*f, lh*f
    base = tip - lh*u
    return [Sphere(tail, rs, mat), Cylinder(tail, base, rs, mat), Cone(base, tip, rh, mat)]          # rounded tail


def nearest(O, D, prims):
    n = len(O); T = np.full(n, INF); N = np.zeros((n, 3)); I = np.full(n, -1)
    for i, p in enumerate(prims):
        t, nr = p.hit(O, D); m = t < T; T[m] = t[m]; N[m] = nr[m]; I[m] = i
    return T, N, I


def blocked(O, D, prims, dist=INF):
    b = np.zeros(len(O), bool)
    for p in prims: b |= p.hit(O, D, normal=False) < dist
    return b


def frame(N):
    h = np.where(np.abs(N[:, 2:3]) > 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]]))
    T1 = np.cross(h, N); T1 /= np.linalg.norm(T1, axis=1)[:, None]
    return T1, np.cross(N, T1)


def render(prims, x0, x1, y0, y1, ppb, ss=3, ao=16, ao_dist=2.2, ao_strength=0.85, key=(-0.42, 0.55, 0.72), key_i=0.62,
           fill=(0.35, -0.1, 0.93), fill_i=0.24, amb=0.34, soft=0.06, shadow=4, rim=0.32, seed=3, chunk=300000, background=1.0):
    """parallel projection along -z of the window x0..x1, y0..y1 with ppb pixels per unit of length (ss x ss rays per pixel);
    returns an image (ny, nx, 3) in sRGB (uint8) on a white background"""
    rng = np.random.default_rng(seed)
    nx, ny = int(round((x1 - x0)*ppb))*ss, int(round((y1 - y0)*ppb))*ss
    xs = x0 + (np.arange(nx) + 0.5)*(x1 - x0)/nx; ys = y1 - (np.arange(ny) + 0.5)*(y1 - y0)/ny
    key, fill = unit(key), unit(fill); V = np.array([0.0, 0, 1.0])
    colors = np.array([p.mat.color for p in prims]); ks = np.array([p.mat.ks for p in prims]); sh = np.array([p.mat.shine for p in prims])
    img = np.full((ny*nx, 3), float(background))
    for start in range(0, nx*ny, chunk):
        idx = np.arange(start, min(start + chunk, nx*ny)); iy, ix = np.divmod(idx, nx)
        O = np.stack([xs[ix], ys[iy], np.full(len(idx), 100.0)], 1); D = np.tile(-V, (len(idx), 1))
        T, N, I = nearest(O, D, prims); h = I >= 0
        if not h.any(): continue
        P = O[h] + T[h, None]*D[h]; N = N[h]; I = I[h]; n = len(P); P0 = P + 1e-5*N
        # soft shadow of the key light: jittered rays
        lit = np.zeros(n)
        for _ in range(shadow):
            Lk = key + soft*rng.normal(size=(n, 3)); Lk /= np.linalg.norm(Lk, axis=1)[:, None]; lit += ~blocked(P0, Lk, prims)
        lit /= shadow
        ndk = np.clip(N @ key, 0, 1); ndf = np.clip(N @ fill, 0, 1)
        # ambient occlusion
        occ = np.zeros(n)
        if ao:
            T1, T2 = frame(N); phi0 = rng.uniform(0, 2*np.pi, n)
            for k in range(ao):
                u1 = (k + rng.uniform(size=n))/ao; r = np.sqrt(u1); phi = phi0 + 2.399963229728653*k
                d = (r*np.cos(phi))[:, None]*T1 + (r*np.sin(phi))[:, None]*T2 + np.sqrt(1 - u1)[:, None]*N
                occ += blocked(P0, d, prims, ao_dist)
            occ /= ao
        a = 1 - ao_strength*occ
        diff = amb*a + key_i*ndk*lit + fill_i*ndf*(0.6 + 0.4*a)
        diff *= 1 - rim*(1 - np.clip(N @ V, 0, 1))**3                         # darker towards the silhouette: white atoms keep an outline on paper
        Hk = unit(key + V); spec = ks[I]*np.clip(N @ Hk, 0, 1)**sh[I]*lit                                # one highlight, from the key light
        img[idx[h]] = colors[I]*diff[:, None] + spec[:, None]
    img = np.clip(img, 0, 1).reshape(ny, nx, 3)
    if ss > 1: img = img.reshape(ny//ss, ss, nx//ss, ss, 3).mean(axis=(1, 3))
    img = np.where(img <= 0.0031308, 12.92*img, 1.055*img**(1/2.4) - 0.055)
    return np.rint(255*np.clip(img, 0, 1)).astype(np.uint8)              # rounded, so that the background is exactly white
