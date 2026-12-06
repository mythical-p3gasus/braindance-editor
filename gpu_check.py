#!/usr/bin/env python3
"""Test the exact Python environment that will run Braindance; no camera/model required."""
import argparse
import logging
import os
import platform
import sys
import time
from pathlib import Path


def probe(torch, device='cuda', index=0):
    """Run real matrix and convolution kernels, not just a device enumeration."""
    if device == 'cuda':
        torch.cuda.set_device(index)
    def sync():
        if device == 'cuda': torch.cuda.synchronize()
        elif device == 'mps': torch.mps.synchronize()
    with torch.inference_mode():
        a = torch.randn((512, 512), device=device)
        b = torch.randn((512, 512), device=device)
        x = torch.randn((1, 16, 64, 64), device=device)
        weight = torch.randn((32, 16, 3, 3), device=device)
        def work():
            return a @ b, torch.nn.functional.conv2d(x, weight, padding=1)
        work(); sync()
        start = time.perf_counter()
        for _ in range(10): y, z = work()
        sync()
        ms = (time.perf_counter()-start)*100
        if not bool(torch.isfinite(y).all().item() and torch.isfinite(z).all().item()):
            raise RuntimeError('Compute probe returned non-finite output')
    return ms


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu-index', type=int, default=0)
    p.add_argument('--opengl', action='store_true', help='Also test the desktop OpenGL context')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    print('Python:', sys.executable, sys.version.split()[0], flush=True)
    print('OS:', platform.platform(), flush=True)
    if sys.platform.startswith('linux'):
        for path in ['/dev/kfd', '/dev/dri/renderD128']:
            print(f'{path}: exists={Path(path).exists()} read/write={os.access(path, os.R_OK | os.W_OK)}')
    ok = False
    try:
        import torch
        print('PyTorch:', torch.__version__, 'from', torch.__file__)
        print('HIP build:', torch.version.hip, 'CUDA build:', torch.version.cuda)
        print('GPU available:', torch.cuda.is_available(), 'GPU count:', torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            print(f'GPU {i}: {prop.name}, {prop.total_memory/2**30:.2f} GiB, architecture={getattr(prop,"gcnArchName", "not reported")}')
        if torch.cuda.is_available():
            print(f'GPU compute PASS: {probe(torch, "cuda", args.gpu_index):.2f} ms per matrix+convolution iteration')
            ok = True
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print(f'MPS compute PASS: {probe(torch, "mps"):.2f} ms per iteration'); ok = True
        else:
            print('GPU compute UNAVAILABLE. Check the installed PyTorch build, supported GPU and driver permissions.')
    except Exception:
        logging.exception('GPU compute FAILED')
    if args.opengl:
        try:
            import pygame
            from renderer import GLRenderer, is_software_gl
            pygame.init()
            try:
                r = GLRenderer(800, 450)
                info = r.ctx.info
                for k in ('GL_VENDOR','GL_RENDERER','GL_VERSION'): print(k, info.get(k))
                if is_software_gl(info.get('GL_RENDERER','')):
                    print('OpenGL SOFTWARE implementation detected'); ok = False
                else: print('OpenGL context PASS (not a model-inference test)')
            finally: pygame.quit()
        except Exception:
            logging.exception('OpenGL context FAILED'); ok = False
    return 0 if ok else 1

if __name__ == '__main__':
    sys.exit(main())
