"""
pdf_to_png.py

Convierte un PDF en imágenes PNG de alta resolución usando PyMuPDF (fitz).

Uso:
    python pdf_to_png.py

Configuración hardcodeada en el script (edita las variables en main()):
    - input_pdf    : ruta al archivo PDF de entrada
    - out_dir      : directorio de salida para las imágenes
    - dpi          : resolución en DPI (300 por defecto)
    - first        : primera página a convertir (1-index)
    - last         : última página a convertir (None = todas)
    - prefix       : prefijo para los archivos de salida
    - fmt          : formato de salida (png o jpeg)

Requiere: PyMuPDF (pip install pymupdf)

Guarda las imágenes en formato PNG y preserva buena calidad aumentando la matriz de escalado.
"""

from pathlib import Path

try:
    import fitz  # PyMuPDF
except Exception as e:
    print("ERROR: no se pudo importar 'fitz' (PyMuPDF). Instálalo con: pip install pymupdf")
    raise


def pdf_to_images(input_pdf: Path, out_dir: Path, dpi: int = 300, first: int = 1, last: int = None, prefix: str = "page", fmt: str = "png"):
    if not input_pdf.exists():
        raise FileNotFoundError(f"Archivo no encontrado: {input_pdf}")
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(str(input_pdf))
    page_count = doc.page_count
    if last is None or last > page_count:
        last = page_count
    if first < 1 or first > page_count or first > last:
        raise ValueError(f"Rango de páginas inválido: first={first}, last={last}, page_count={page_count}")

    print(f"Convirtiendo '{input_pdf}' -> '{out_dir}' ({first}-{last}) a {dpi} DPI, formato: {fmt}")

    # factor: DPI / 72 (punto por pulgada base en MuPDF)
    scale = dpi / 72.0
    mat = fitz.Matrix(scale, scale)

    written = []
    for i in range(first - 1, last):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_file = out_dir / f"{prefix}_{i+1:03d}.{fmt}"
        pix.save(str(out_file))
        written.append(out_file)
        print(f"  - página {i+1}/{page_count} -> {out_file} (w={pix.width}, h={pix.height})")

    doc.close()
    return written


def main():
    # ============================================
    # CONFIGURACIÓN HARDCODEADA - EDITAR AQUÍ
    # ============================================
    input_pdf = Path(r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\pagina_1201.pdf")
    out_dir =  Path(r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\pagina_1201")
    dpi = 300
    first = 1
    last = None  # None = todas las páginas
    prefix = "page"
    fmt = "png"  # "png" o "jpeg"
    # ============================================

    try:
        imgs = pdf_to_images(input_pdf, out_dir, dpi=dpi, first=first, last=last, prefix=prefix, fmt=fmt)
        print(f"Listo: {len(imgs)} imágenes generadas en '{out_dir}'")
        return 0
    except Exception as e:
        print("ERROR:", str(e))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
