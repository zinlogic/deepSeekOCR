"""
Test simple para verificar que se crean los archivos de salida
"""
import sys
sys.path.append(r"E:\Proyectos\modelos\DeepSeek-OCR-main\DeepSeek-OCR-master\DeepSeek-OCR-hf")

from llm_ocr import llmOCR
from pathlib import Path

MODEL_DIR = r"E:\Proyectos\modelos\DeepSeek-OCR-main\DeepSeek-OCR"
IMAGE_FILE = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\pagina_1201\page_001.png"

print("=" * 80)
print("TEST: Verificar creación de archivos de salida")
print("=" * 80)

# Instanciar OCR
ocr = llmOCR(
    model_dir=MODEL_DIR,
    base_size=1024,
    image_size=640,
    crop_mode=True,
    device="cuda",
    verbose=True
)

# Procesar con save_results=True y eval_mode=False (para guardar archivos)
print("\n" + "=" * 80)
print("Procesando con save_results=True, eval_mode=False")
print("=" * 80)

result = ocr.getOCR(
    image_path=IMAGE_FILE,
    save_results=True,
    eval_mode=False,  # No retornar texto, solo guardar archivos
    clean_tags=False,  # No limpiar porque no hay texto
    return_stats=True
)

print("\n" + "=" * 80)
print("RESULTADOS:")
print("=" * 80)

if result["success"]:
    print(f"✅ Proceso exitoso")
    print(f"\n📁 Directorio: {result['output_dir']}")

    # Verificar cada archivo
    output_dir = Path(result['output_dir'])

    result_mmd = output_dir / "result.mmd"
    boxes_jpg = output_dir / "result_with_boxes.jpg"
    images_dir = output_dir / "images"

    print(f"\n📄 result.mmd:")
    if result_mmd.exists():
        size = result_mmd.stat().st_size
        print(f"   ✅ EXISTE ({size} bytes)")
        if size > 0:
            content = result_mmd.read_text(encoding='utf-8')
            print(f"   Preview (primeros 200 chars):")
            print(f"   {content[:200]}")
    else:
        print(f"   ❌ NO EXISTE")

    print(f"\n🖼️ result_with_boxes.jpg:")
    if boxes_jpg.exists():
        size = boxes_jpg.stat().st_size
        print(f"   ✅ EXISTE ({size} bytes)")
    else:
        print(f"   ❌ NO EXISTE")

    print(f"\n📁 images/:")
    if images_dir.exists():
        images = list(images_dir.glob("*.jpg"))
        print(f"   ✅ EXISTE ({len(images)} imágenes)")
        for img in images[:5]:  # Mostrar máximo 5
            size = img.stat().st_size
            print(f"      - {img.name} ({size} bytes)")
    else:
        print(f"   ❌ NO EXISTE")

    if result.get("stats"):
        print(f"\n⏱️ Tiempo: {result['stats']['total_time_seconds']:.2f}s")
else:
    print(f"❌ Error: {result.get('error', 'Desconocido')}")

print("\n" + "=" * 80)

