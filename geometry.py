"""Camera-coordinate point clouds and first-person camera math (NumPy only)."""
import numpy as np


def relative_to_distance(raw, near=0.65, far=8.0):
    """Depth Anything relative output is larger for nearer objects.
    Percentile normalization and inverse-depth interpolation give arbitrary units.
    """
    raw = np.asarray(raw, dtype=np.float32)
    valid = np.isfinite(raw)
    if not valid.any():
        raise ValueError('Depth model returned no finite values')
    lo, hi = np.percentile(raw[valid], [2, 98])
    if hi - lo < 1e-6:
        return np.full(raw.shape, (near + far) / 2, np.float32)
    n = np.clip((np.where(valid, raw, lo) - lo) / (hi - lo), 0, 1)
    return (1 / (1/far + n*(1/near - 1/far))).astype(np.float32)


def metric_distance(raw, near=.15, far=20.):
    """Preserve metric scale; reject invalid/out-of-range depths, never normalize."""
    z=np.asarray(raw,dtype=np.float32)
    return np.where(np.isfinite(z)&(z>=near)&(z<=far),z,0).astype(np.float32)


def backproject(rgb, distance, fov=70.0, stride=2):
    """Return Nx7 float32: X,Y,Z,R,G,B,source distance; Z points backward."""
    h, w = distance.shape
    if rgb.shape != (h,w,3):
        raise ValueError('RGB and depth dimensions differ')
    yy, xx = np.mgrid[0:h:stride, 0:w:stride].astype(np.float32)
    z = distance[::stride,::stride]
    fx = w / (2*np.tan(np.deg2rad(fov)/2))
    x = (xx - (w-1)/2) * z / fx
    y = ((h-1)/2 - yy) * z / fx
    c = rgb[::stride,::stride].astype(np.float32)/255
    pts = np.column_stack((x.ravel(),y.ravel(),-z.ravel(),c.reshape(-1,3),z.ravel()))
    return np.ascontiguousarray(pts[np.isfinite(pts).all(axis=1) & (pts[:,6]>0)], dtype=np.float32)


def basis(yaw, pitch):
    y,p = np.deg2rad([yaw,pitch])
    f = np.array([np.sin(y)*np.cos(p),np.sin(p),-np.cos(y)*np.cos(p)],np.float32)
    r = np.array([np.cos(y),0,np.sin(y)],np.float32)
    u = np.cross(r,f)
    return f,r,u


def view_matrix(position,yaw,pitch):
    f,r,u = basis(yaw,pitch)
    m = np.eye(4,dtype=np.float32)
    m[:3,:3] = np.stack([r,u,-f]); m[:3,3] = -m[:3,:3] @ position
    return m


def projection(aspect, hfov=70, near=.04, far=80):
    f = 1/np.tan(np.deg2rad(hfov)/2)
    return np.array([[f,0,0,0],[0,f*aspect,0,0],[0,0,(far+near)/(near-far),2*far*near/(near-far)],[0,0,-1,0]],np.float32)


def demo_frame(w=480,h=270):
    """Procedural test pattern, not an actual camera capture."""
    y,x=np.mgrid[:h,:w]; u=x/w; v=y/h
    rgb=np.zeros((h,w,3),np.uint8); rgb[:]=[51,78,104]
    d=np.full((h,w),5.5,np.float32)
    floor=v>.65; rgb[floor]=[89,85,105]; d[floor]=np.clip(5.5-(v[floor]-.65)*12,1.2,5.5)
    for a,b in [(.05,.22),(.25,.42),(.45,.61)]:
        mask=(u>a)&(u<b)&(v>.24)&(v<.57); rgb[mask]=[25,33,51]
    table=(u>.57)&(u<.94)&(v>.58)&(v<.73); rgb[table]=[180,130,90]; d[table]=2.7
    head=((u-.34)/.055)**2+((v-.39)/.11)**2<1
    body=((u-.34)/.095)**2+((v-.73)/.27)**2<1
    rgb[body]=[170,120,104]; d[body]=1.7; rgb[head]=[215,164,124]; d[head]=1.65
    rgb=np.clip(rgb.astype(np.int16)+(((x//8+y//8)%2)*5)[...,None],0,255).astype(np.uint8)
    return rgb,d


def layer_colors(points, layer, depth_colormap="turbo"):
    from depth_palette import palette_rgb, depth_color_indices
    rgb=points[:,3:6]
    if layer==0: return rgb
    if layer==1: return palette_rgb(depth_colormap)[depth_color_indices(points[:,6])].astype(np.float32)/255
    t=np.clip((8-points[:,6])/7.35,0,1)
    if layer==2: t=np.clip(.65*t+.35*(rgb @ np.array([.299,.587,.114],np.float32)),0,1)
    colors=np.array([[.025,.11,.22],[.035,.35,.58],[.39,.27,.65],[.95,.38,.63],[1,.83,.12]],np.float32)
    return np.column_stack([np.interp(t,np.linspace(0,1,5),colors[:,i]) for i in range(3)]).astype(np.float32)
