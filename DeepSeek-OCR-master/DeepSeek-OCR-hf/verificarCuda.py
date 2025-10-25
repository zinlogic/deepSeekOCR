# python
import torch, subprocess

print("torch:", getattr(torch, "__version__", "<no torch>"))
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    try:
        print("Device 0:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("No device name:", e)
else:
    try:
        print("nvidia-smi output:\n", subprocess.check_output(["nvidia-smi"]).decode())
    except Exception as e:
        print("nvidia-smi no disponible o driver faltante:", e)
