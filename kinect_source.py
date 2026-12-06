"""Xbox 360 Kinect v1 via OpenKinect's native synchronous C API.
No Python C extension or torch is required. RGB and registered depth are
copied out of the library's reusable buffers before the next acquisition.
"""
import ctypes as C
from ctypes.util import find_library
import logging
import os
import numpy as np
import cv2
from geometry import backproject

WIDTH, HEIGHT = 640, 480
VIDEO_RGB, DEPTH_REGISTERED = 0, 4  # libfreenect.h enums


class KinectV1:
    def __init__(self, index=0, library=None):
        self.index = index
        names = [library] if library else [find_library('freenect_sync'),
                 'libfreenect_sync.so.0.5', 'libfreenect_sync.so',
                 'libfreenect_sync.dylib', 'freenect_sync.dll', 'libfreenect_sync.dll']
        errors = []
        for name in filter(None, names):
            try:
                self.lib = C.CDLL(os.fspath(name))
                for func in ('freenect_sync_get_video', 'freenect_sync_get_depth'):
                    f = getattr(self.lib, func)
                    f.argtypes = [C.POINTER(C.c_void_p), C.POINTER(C.c_uint32), C.c_int, C.c_int]
                    f.restype = C.c_int
                self.lib.freenect_sync_stop.argtypes = []
                self.lib.freenect_sync_stop.restype = None
                logging.info('[KINECT] Loaded %s', name)
                break
            except (OSError, AttributeError) as exc:
                errors.append(f'{name}: {exc}')
        else:
            raise RuntimeError('Cannot load libfreenect_sync. On Ubuntu install libfreenect-dev and libfreenect-bin; or supply --kinect-library. ' + '; '.join(errors))
        self.closed = False

    def _read(self, func, mode, dtype, shape):
        if self.closed:
            raise RuntimeError('Kinect already closed')
        buf, stamp = C.c_void_p(), C.c_uint32()
        rc = func(C.byref(buf), C.byref(stamp), self.index, mode)
        if rc or not buf.value:
            raise RuntimeError(f'Kinect frame acquisition failed (code {rc}, index {self.index}). Check external power, USB connection, permissions and other camera applications.')
        count = int(np.prod(shape))
        arr = np.ctypeslib.as_array(C.cast(buf, C.POINTER(dtype)), shape=(count,)).reshape(shape).copy()
        return arr, stamp.value

    def read_rgb(self):
        return self._read(self.lib.freenect_sync_get_video, VIDEO_RGB, C.c_uint8, (HEIGHT, WIDTH, 3))

    def read_depth(self):
        return self._read(self.lib.freenect_sync_get_depth, DEPTH_REGISTERED, C.c_uint16, (HEIGHT, WIDTH))

    def read_pair(self):
        # Best-effort sequential acquisition; not hardware synchronized.
        rgb, rgb_ts = self.read_rgb()
        depth, depth_ts = self.read_depth()
        return rgb, depth, rgb_ts, depth_ts

    def close(self):
        if not self.closed:
            self.closed = True
            self.lib.freenect_sync_stop()


def measured_cloud(rgb, depth_mm, width=640, fov=62, stride=2, near=.5, far=5.):
    """Registered uint16 depth in mm -> metric RGB point cloud; approximate intrinsics."""
    if depth_mm.ndim != 2 or rgb.shape != (*depth_mm.shape, 3):
        raise ValueError('Kinect RGB/depth dimensions do not match')
    if depth_mm.dtype != np.uint16:
        raise ValueError('Expected registered uint16 depth in millimeters')
    h, w = depth_mm.shape
    if width < w:
        # Same nearest-neighbor sampling for depth and color, preserving alignment
        # and avoiding averaging missing depths into false surfaces.
        size = (width, max(1, round(h * width / w)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_NEAREST)
        depth_mm = cv2.resize(depth_mm, size, interpolation=cv2.INTER_NEAREST)
    z = depth_mm.astype(np.float32) * .001
    valid = (depth_mm != 0) & (depth_mm < 10000) & (z >= near) & (z <= far)
    z[~valid] = 0
    return backproject(rgb, z, fov, stride), z[valid]
