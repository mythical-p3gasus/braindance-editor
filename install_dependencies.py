"""Install both ONNX and an explicit, matching PyTorch wheel pair in this environment."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
PROFILES={
    'rocm7.1':('2.10.0','0.25.0','rocm7.1'),
    'rocm6.4':('2.9.1','0.24.1','rocm6.4'),
    'cu128':('2.10.0','0.25.0','cu128'),
    'cu126':('2.10.0','0.25.0','cu126'),
    'cpu':('2.10.0','0.25.0','cpu'),
}

def select_auto(system=None, vendors=None, rocm_version=None):
    system=system or platform.system()
    if vendors is None:
        vendors=set()
        if system=='Linux':
            for path in Path('/sys/bus/pci/devices').glob('*'):
                try:
                    if (path/'class').read_text().strip().startswith('0x03'):
                        vendors.add((path/'vendor').read_text().strip().lower())
                except OSError: pass
        elif system=='Windows':
            try:
                result=subprocess.run(['powershell','-NoProfile','-Command','(Get-CimInstance Win32_VideoController).PNPDeviceID'],capture_output=True,text=True,timeout=15)
                output=result.stdout.upper()
                if 'VEN_10DE' in output: vendors.add('0x10de')
                if 'VEN_1002' in output: vendors.add('0x1002')
            except (OSError,subprocess.TimeoutExpired): pass
        if shutil.which('nvidia-smi'):vendors.add('0x10de')
    if system in ('Linux','Windows') and '0x10de' in vendors:return 'cu128'
    if system=='Linux' and '0x1002' in vendors:
        if rocm_version is None:
            try:rocm_version=Path('/opt/rocm/.info/version').read_text().strip()
            except OSError:rocm_version=''
        return 'rocm6.4' if rocm_version.startswith('6.4') else 'rocm7.1'
    if system=='Darwin':return 'macos'
    if system=='Windows' and '0x1002' in vendors:
        print('AMD on Windows: these official ROCm wheel profiles are Linux-only; selecting CPU. Use a supported AMD Windows installation separately if applicable.',flush=True)
    return 'cpu'

def installed_torch():
    # A subprocess isolates broken imports and dynamic library failures.
    code='import json,torch,torchvision;print(json.dumps(dict(hip=torch.version.hip,cuda=torch.version.cuda,torch=torch.__version__,vision=torchvision.__version__,available=torch.cuda.is_available())))'
    try:
        result=subprocess.run([sys.executable,'-c',code],capture_output=True,text=True,timeout=90,check=True)
        return json.loads(result.stdout.splitlines()[-1])
    except (OSError,subprocess.SubprocessError,ValueError,IndexError):return {}

def compatible(info,profile):
    if not info:return False
    if profile.startswith('rocm'):return bool(info.get('hip')) and info['hip'].startswith(profile[4:])
    if profile.startswith('cu'):return bool(info.get('cuda')) and info['cuda'].replace('.','')==profile[2:]
    return not info.get('hip') and not info.get('cuda')

def wheel_args(profile):
    if profile=='macos':return ['torch==2.10.0','torchvision==0.25.0']
    t,v,index=PROFILES[profile]
    return [f'torch=={t}',f'torchvision=={v}','--index-url',f'https://download.pytorch.org/whl/{index}']

def pip(*args):subprocess.run([sys.executable,'-m','pip','install',*args],check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['auto',*PROFILES,'macos'],default=os.environ.get('BRAINDANCE_TORCH','auto'))
    p.add_argument('--force',action='store_true',help='Reinstall the selected PyTorch wheel pair')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();profile=select_auto() if a.backend=='auto' else a.backend
    if profile.startswith('rocm') and platform.system()!='Linux':p.error('This ROCm wheel profile requires Linux.')
    if profile.startswith('cu') and platform.system() not in ('Linux','Windows'):p.error('CUDA wheel profile requires Linux or Windows.')
    if profile=='macos' and platform.system()!='Darwin':p.error('macos profile requires macOS.')
    print('Braindance PyTorch profile:',profile,flush=True)
    print('Official wheel command:',sys.executable,'-m pip install',*wheel_args(profile),flush=True)
    if a.dry_run:return
    info=installed_torch()
    # Preserve a functioning GPU install chosen by the user, even on a hybrid system.
    keep_gpu=a.backend=='auto' and info.get('available') and bool(info.get('hip') or info.get('cuda'))
    if a.force or not (keep_gpu or compatible(info,profile)):
        # Uninstall first: equal public versions can otherwise leave a CPU wheel in place.
        subprocess.run([sys.executable,'-m','pip','uninstall','-y','torch','torchvision','torchaudio'],check=True)
        pip(*wheel_args(profile))
    else:print('Keeping existing PyTorch:',info,flush=True)
    # Always resolve the complete requirements file; no stale installation marker.
    pip('-r',str(ROOT/'requirements.txt'))
    info=installed_torch()
    if not info:raise RuntimeError('PyTorch/torchvision import failed after installation; check the chosen wheel profile and Python version.')
    print('Installed torch/torchvision:',info,flush=True)
    if (profile.startswith(('rocm','cu')) or keep_gpu) and not info.get('available'):
        print('WARNING: GPU build installed but GPU compute unavailable. Check driver, GPU compatibility and device permissions; CPU inference and ONNX remain available.',flush=True)

if __name__=='__main__':main()
