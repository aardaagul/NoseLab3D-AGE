"""Local environment diagnostics. Does not install, download or print private paths."""
import importlib.util, platform, shutil, subprocess, sys

def command(args):
    executable = shutil.which(args[0])
    if not executable:
        return 'not found'
    try:
        p = subprocess.run([executable, *args[1:]], capture_output=True, text=True, timeout=8)
        return p.stdout.strip() if p.returncode == 0 else f'exit {p.returncode}'
    except (OSError, subprocess.TimeoutExpired):
        return 'failed or timed out'

if __name__ == '__main__':
    print('OS:', platform.system(), platform.machine())
    print('Python:', platform.python_version())
    for tool in ['node', 'npm', 'git']:
        print(tool + ':', command([tool, '--version']))
    print('GPU:', command(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader']))
    for module in ['torch','mediapipe','cv2','numpy','scipy','fastapi','trimesh']:
        print(module + ':', 'present (not runtime-verified)' if importlib.util.find_spec(module) else 'not installed')
    if importlib.util.find_spec('torch'):
        try:
            import torch
            print('Torch CUDA:', torch.cuda.is_available())
            print('Torch MPS:', bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available()))
        except Exception as exc:
            print('Torch import failed:', type(exc).__name__)
    print('No model/inference/latency verified by doctor.')
