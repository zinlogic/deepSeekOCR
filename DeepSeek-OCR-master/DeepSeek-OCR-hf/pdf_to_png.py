"""
pdf_to_png.py

Convierte un PDF en imágenes PNG de alta resolución usando PyMuPDF (fitz).

Uso:
    from pdf_to_png import PDFToImageConverter

    converter = PDFToImageConverter(input_pdf="ruta/al/archivo.pdf", output_base_dir="ruta/salida")
    converter.convert(dpi=300, fmt="png")

O usando el script directamente:
    python pdf_to_png.py

La clase crea la siguiente estructura:
    output_base_dir/
        nombre_del_pdf/
            pagina_001/
                page_001.png
            pagina_002/
                page_002.png
            ...

Requiere: PyMuPDF (pip install pymupdf)
"""

from pathlib import Path
from typing import Optional, List

try:
    import fitz  # PyMuPDF
except Exception as e:
    print("ERROR: no se pudo importar 'fitz' (PyMuPDF). Instálalo con: pip install pymupdf")
    raise


class PDFToImageConverter:
    """
    Clase para convertir páginas de PDF a imágenes PNG/JPEG de alta resolución.

    Crea una estructura de directorios organizada:
    - Directorio principal con el nombre del PDF (sin extensión)
    - Subdirectorios para cada página numerados
    """

    def __init__(self, input_pdf: str | Path, output_base_dir: str | Path):
        """
        Inicializa el conversor.

        Args:
            input_pdf: Ruta al archivo PDF de entrada
            output_base_dir: Directorio base donde se creará la estructura de salida
        """
        self.input_pdf = Path(input_pdf)
        self.output_base_dir = Path(output_base_dir)

        if not self.input_pdf.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {self.input_pdf}")

        # Nombre del PDF sin extensión para el directorio principal
        self.pdf_name = self.input_pdf.stem
        self.main_output_dir = self.output_base_dir / self.pdf_name

    def convert(
        self,
        dpi: int = 300,
        first_page: int = 1,
        last_page: Optional[int] = None,
        fmt: str = "png",
        skip_existing: bool = True
    ) -> List[Path]:
        """
        Convierte las páginas del PDF a imágenes.

        Args:
            dpi: Resolución en DPI (por defecto 300)
            first_page: Primera página a convertir (1-indexed, por defecto 1)
            last_page: Última página a convertir (None = todas las páginas)
            fmt: Formato de salida ("png" o "jpeg")
            skip_existing: Saltar páginas cuya imagen ya existe (por defecto True)

        Returns:
            Lista de rutas a los archivos de imagen generados o encontrados
        """
        # Abrir el documento PDF
        doc = fitz.open(str(self.input_pdf))
        page_count = doc.page_count

        # Validar y ajustar rango de páginas
        if last_page is None or last_page > page_count:
            last_page = page_count
        if first_page < 1 or first_page > page_count or first_page > last_page:
            doc.close()
            raise ValueError(
                f"Rango de páginas inválido: first_page={first_page}, "
                f"last_page={last_page}, page_count={page_count}"
            )

        print(f"Convirtiendo '{self.input_pdf.name}' -> '{self.main_output_dir}'")
        print(f"  Páginas: {first_page}-{last_page} de {page_count}")
        print(f"  Resolución: {dpi} DPI | Formato: {fmt}")

        # Crear directorio principal
        self.main_output_dir.mkdir(parents=True, exist_ok=True)

        # Calcular matriz de escalado
        scale = dpi / 72.0
        mat = fitz.Matrix(scale, scale)

        written = []
        skipped_images = 0
        converted_images = 0

        # Procesar cada página
        for i in range(first_page - 1, last_page):
            page_num = i + 1

            # Crear subdirectorio para esta página
            page_dir = self.main_output_dir / f"pagina_{page_num:03d}"
            page_dir.mkdir(exist_ok=True)

            # Verificar si la imagen ya existe
            out_file = page_dir / f"page_{page_num:03d}.{fmt}"

            if skip_existing and out_file.exists():
                print(f"  ⏭️ Página {page_num}/{page_count} -> Ya existe {out_file.name}")
                written.append(out_file)
                skipped_images += 1
                continue

            # Renderizar página
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)

            # Guardar imagen
            pix.save(str(out_file))
            written.append(out_file)
            converted_images += 1

            print(f"  ✓ Página {page_num}/{page_count} -> {out_file.relative_to(self.output_base_dir)}")
            print(f"    Dimensiones: {pix.width}x{pix.height} px")

        doc.close()

        print(f"\n¡Listo! Total: {len(written)} imágenes")
        if converted_images > 0:
            print(f"  - Convertidas: {converted_images}")
        if skipped_images > 0:
            print(f"  - Saltadas (ya existían): {skipped_images}")
        print(f"Directorio: '{self.main_output_dir}'")

        return written

    def get_page_info(self) -> dict:
        """
        Obtiene información sobre el PDF sin convertirlo.

        Returns:
            Diccionario con información del PDF (página count, dimensiones, etc.)
        """
        doc = fitz.open(str(self.input_pdf))
        info = {
            "filename": self.input_pdf.name,
            "page_count": doc.page_count,
            "pages": []
        }

        for i in range(doc.page_count):
            page = doc.load_page(i)
            rect = page.rect
            info["pages"].append({
                "page_num": i + 1,
                "width": rect.width,
                "height": rect.height,
                "rotation": page.rotation
            })

        doc.close()
        return info


def main():
    """
    Función principal para ejecutar el script de forma standalone.
    """
    # ============================================
    # CONFIGURACIÓN HARDCODEADA - EDITAR AQUÍ
    # ============================================
    input_pdf = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\eu_1201_1230.pdf"
    output_base_dir = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\eu_1201_1230"
    dpi = 300
    first_page = 1
    last_page = None  # None = todas las páginas
    fmt = "png"  # "png" o "jpeg"
    # ============================================

    try:
        # Crear instancia del conversor
        converter = PDFToImageConverter(input_pdf, output_base_dir)

        # Mostrar información del PDF
        info = converter.get_page_info()
        print(f"PDF: {info['filename']}")
        print(f"Total de páginas: {info['page_count']}\n")

        # Convertir páginas
        imgs = converter.convert(
            dpi=dpi,
            first_page=first_page,
            last_page=last_page,
            fmt=fmt
        )

        return 0
    except Exception as e:
        print(f"ERROR: {str(e)}")
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
