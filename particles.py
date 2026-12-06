"""Gather-inspired display-only particles; never mutate or resample exported geometry."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass
class ParticleView:
    style: str = 'gather'
    density: float = 1.0
    drift: float = 0.0
    background: str = 'black'
    time: float = 0.0
    splash: float = 0.0
    depth_colormap: str = "turbo"


def splash_envelope(age, duration=1.6):
    """A quick burst followed by a slower, smooth return to original positions."""
    if age < 0 or age >= duration:
        return 0.0
    peak = duration * .24
    t = age / peak if age < peak else 1 - (age-peak)/(duration-peak)
    return float(t*t*(3-2*t))


def hash01(ids, salt=0):
    """Same uint32 mixing as the GLSL implementation; stable for each vertex index."""
    x = np.asarray(ids, dtype=np.uint32) ^ np.uint32(salt)
    x = x ^ (x >> np.uint32(16))
    x = x * np.uint32(0x7feb352d)
    x = x ^ (x >> np.uint32(15))
    x = x * np.uint32(0x846ca68b)
    x = x ^ (x >> np.uint32(16))
    return (x >> np.uint32(8)).astype(np.float32) / np.float32(16777216)


def display_points(points, view):
    """Return displaced display positions and original row indices (CPU reference)."""
    ids = np.arange(len(points), dtype=np.uint32)
    if view.density < 1:
        ids = ids[hash01(ids, 0x9e3779b9) < view.density]
    xyz = points[ids, :3].copy()
    if len(ids) and (view.splash or view.drift):
        a = hash01(ids, 0x1234)
        b = hash01(ids, 0x2345)
        c = hash01(ids, 0x3456)
        direction = np.stack((2*a-1, 2*b-1, 2*c-1), axis=1)
        xyz += direction * np.float32(view.splash * .85)
        # Artistically let points on the right of the origin drift. No map edits.
        side = np.clip(points[ids,0] / .8, 0, 1)
        side = side*side*(3-2*side)
        phase = np.float32(view.time * .65) + a*6.2831853
        flow = (.5 + .5*np.sin(phase)) * side * np.float32(view.drift)
        xyz[:,0] += flow*(.4 + .6*b)
        xyz[:,1] += flow*(c-.5)*.5
        xyz[:,2] += flow*(a-.5)*.5
    return xyz, ids


def background_rgb(view):
    return (245,245,245) if view.background=='white' else (0,0,0)


def splat_image(x, y, depth, colors, diameters, width, height, background, style="gather"):
    """Software fallback: center z-buffer + nearest seed splat.

    Euclidean or Chebyshev distance-transform expansion gives circular or square splats and preserves the source RGB (unlike channelwise
    dilation). For overlapping splat edges, nearest screen seed wins, so this is
    an approximation of GPU per-fragment depth testing.
    """
    import cv2
    out = np.empty((height,width,3),np.uint8); out[:] = background
    if len(x)==0: return out
    order = np.argsort(depth, kind='stable')
    _, first = np.unique((y*width+x)[order], return_index=True)
    k = order[first]
    xx, yy = x[k], y[k]
    out[yy,xx] = colors[k]
    radius = np.asarray(diameters, dtype=np.float32)
    if radius.ndim==0: radius=np.full(len(x),radius,np.float32)
    radius = radius[k] * .5
    if float(radius.max()) <= .5: return out
    mask=np.ones((height,width),np.uint8); mask[yy,xx]=0
    metric = cv2.DIST_C if style == "gather-square" else cv2.DIST_L2
    dist, labels = cv2.distanceTransformWithLabels(mask,metric,5,labelType=cv2.DIST_LABEL_PIXEL)
    seed_labels=labels[yy,xx]
    table=np.zeros((int(labels.max())+1,3),np.uint8); table[seed_labels]=colors[k]
    sizes=np.zeros(len(table),np.float32); sizes[seed_labels]=radius
    r=sizes[labels]
    alpha=np.clip((r+.35-dist)/.8,0,1); alpha[yy,xx]=1
    return np.rint(table[labels]*alpha[...,None]+np.asarray(background,dtype=np.float32)*(1-alpha[...,None])).astype(np.uint8)
