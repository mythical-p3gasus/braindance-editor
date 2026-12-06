"""Shared RGB lookup tables for the CPU, OpenGL and HUD depth displays."""
from functools import lru_cache
import numpy as np

PALETTES=('turbo','viridis','inferno','plasma','grayscale','cyan')
DEFAULT_PALETTE='turbo'
DEPTH_NEAR=.65
DEPTH_FAR=8.

@lru_cache(maxsize=None)
def palette_rgb(name):
    """256 RGB entries, far to near. Standard OpenCV maps are converted from BGR."""
    ramp=np.arange(256,dtype=np.uint8)
    if name=='grayscale':
        colors=np.repeat(ramp[:,None],3,axis=1)
    elif name=='cyan':
        anchors=np.array([[.025,.08,.16],[.03,.22,.45],[.03,.5,.72],[.25,.8,.82],[.85,1,.95]])
        colors=np.rint(255*np.column_stack([np.interp(ramp,np.linspace(0,255,5),anchors[:,i]) for i in range(3)])).astype(np.uint8)
    elif name in PALETTES:
        import cv2
        colors=cv2.applyColorMap(ramp[:,None],getattr(cv2,'COLORMAP_'+name.upper()))[:,0,::-1]
    else: raise ValueError(f'Unknown depth colormap: {name}')
    colors=np.ascontiguousarray(colors);colors.setflags(write=False)
    return colors

def depth_color_indices(depth):
    t=np.clip((DEPTH_FAR-np.asarray(depth,dtype=np.float32))/(DEPTH_FAR-DEPTH_NEAR),0,1)
    return np.floor(t*255+.5).astype(np.uint8)
