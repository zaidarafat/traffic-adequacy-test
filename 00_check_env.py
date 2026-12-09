"""Step 0: check that all packages are installed and whether a GPU is available."""
import importlib, platform, sys
print("python", sys.version.split()[0], "|", platform.platform())
ok = True
for m in ["numpy", "scipy", "pandas", "matplotlib", "pywt", "sklearn", "torch", "tables", "IPython", "cesnet_tszoo"]:
    try:
        mod = importlib.import_module(m)
        print(f"  OK   {m:13s} {getattr(mod, '__version__', '')}")
    except Exception as e:
        ok = False
        print(f"  FAIL {m:13s} {e}")
try:
    import torch
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("GPU: none (CPU only - the full run of DDPM will take several hours)")
    print("CPU threads used by torch:", torch.get_num_threads())
except Exception:
    pass
print("ALL OK" if ok else "Some packages are missing: pip install -r requirements.txt")
