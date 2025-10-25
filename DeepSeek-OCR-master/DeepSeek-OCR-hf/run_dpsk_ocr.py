from transformers import AutoModel, AutoTokenizer
import torch, os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

MODEL_DIR = r"E:\Proyectos\modelos\DeepSeek-OCR-main\DeepSeek-OCR"
IMAGE_FILE = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\una_pagina.png\page_001.png"

# Generar automáticamente OUTPUT_DIR basado en el nombre del archivo de imagen
image_path = Path(IMAGE_FILE)
OUTPUT_DIR = image_path.parent / image_path.stem  # Directorio con el mismo nombre que la imagen (sin extensión)

PROMPT = "<image>\n<|grounding|>Convert the document to markdown. Pay special attention to reference letters in parentheses like (a), (b), (c), (d). Preserve them exactly as they appear."

# Verificar CUDA disponible
if not torch.cuda.is_available():
    print("❌ CUDA no disponible, usando CPU")
    device = "cpu"
    DTYPE = torch.float32
else:
    device = "cuda"
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"✅ Usando GPU: {torch.cuda.get_device_name(0)}")
    print(f"🔧 Memoria GPU inicial: {torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GB")

# Optimizaciones para GPU
if device == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

print("📥 Cargando tokenizer...")
tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)

print("📥 Cargando modelo...")
model = AutoModel.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=DTYPE,
    attn_implementation="eager",
    local_files_only=True,
).to(device).eval()

# Verificar que el modelo está en GPU
if device == "cuda":
    print(f"📍 Modelo cargado en: {next(model.parameters()).device}")
    print(f"💾 Memoria GPU después de cargar modelo: {torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GB")

    # Información adicional de GPU
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    print(f"📊 GPU: {allocated:.2f} GB / {total_memory:.2f} GB usados")

# Limpiar caché antes de inferencia
if device == "cuda":
    torch.cuda.empty_cache()

# Verificar que el archivo de imagen existe
if not Path(IMAGE_FILE).exists():
    print(f"❌ Error: No se encuentra el archivo de imagen: {IMAGE_FILE}")
    exit(1)

# Crear directorio de salida si no existe
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

print("🚀 Iniciando inferencia...")
start_time = time.time()

if device == "cuda":
    gpu_start = torch.cuda.Event(enable_timing=True)
    gpu_end = torch.cuda.Event(enable_timing=True)
    gpu_start.record()

# El modelo guardará automáticamente los resultados en OUTPUT_DIR
res = model.infer(
    tok,
    prompt=PROMPT,
    image_file=IMAGE_FILE,
    output_path=OUTPUT_DIR,  # Directorio donde se guardarán los resultados
    base_size=1024,          # Resolución base estable (no 1280 - causa error CUDA)
    image_size=640,          # Resolución de crops estable (no 1024 - causa error)
    crop_mode=True,
    save_results=True,       # El modelo guardará automáticamente
    test_compress=False,     # Desactivar compresión para mejor calidad sin aumentar resolución
    eval_mode=False,         # No necesitamos que devuelva el texto
)

end_time = time.time()

if device == "cuda":
    gpu_end.record()
    torch.cuda.synchronize()
    gpu_time = gpu_start.elapsed_time(gpu_end)
    print(f"⏱️ Tiempo de inferencia GPU: {gpu_time:.2f} ms")
    print(f"💾 Memoria GPU máxima usada: {torch.cuda.max_memory_allocated(0) / 1024 ** 3:.2f} GB")

print(f"⏱️ Tiempo total: {end_time - start_time:.2f} segundos")

# Verificar que se guardaron los archivos
result_file = Path(OUTPUT_DIR) / "result.mmd"
if result_file.exists():
    print(f"✅ Resultado guardado en: {result_file}")
    print(f"📁 Directorio de salida: {OUTPUT_DIR}")
else:
    print(f"⚠️ No se encontró el archivo result.mmd en {OUTPUT_DIR}")

# Información final de GPU
if device == "cuda":
    final_memory = torch.cuda.memory_allocated(0) / 1024 ** 3
    print(f"🧹 Memoria GPU final: {final_memory:.2f} GB")
    torch.cuda.empty_cache()

print("🎉 Proceso completado")
