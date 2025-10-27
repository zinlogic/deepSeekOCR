"""
pdf_to_ocr_pipeline.py

Pipeline completo para convertir un PDF a imágenes y luego aplicar OCR a cada página.

Uso:
    from pdf_to_ocr_pipeline import PDFToOCRPipeline

    pipeline = PDFToOCRPipeline(
        pdf_path="documento.pdf",
        output_base_dir="output",
        model_dir="path/to/DeepSeek-OCR"
    )

    results = pipeline.process()

O usando el script directamente:
    python pdf_to_ocr_pipeline.py

Estructura de salida:
    output_base_dir/
        nombre_del_pdf/
            pagina_001/
                page_001.png           # Imagen original
                result.mmd             # OCR resultado raw
                result_full.mmd        # OCR limpio con todo el texto
                result_with_boxes.jpg  # Imagen con boxes de detección
                images/                # Imágenes extraídas del OCR
            pagina_002/
                ...
            _summary.txt               # Resumen del procesamiento
"""

from pathlib import Path
from typing import Optional, List, Dict
import time
import json
from datetime import datetime

from pdf_to_png import PDFToImageConverter
from llm_ocr import llmOCR


class PDFToOCRPipeline:
    """
    Pipeline completo para procesar un PDF: conversión a imágenes + OCR en cada página.
    """

    def __init__(
        self,
        pdf_path: str | Path,
        output_base_dir: str | Path,
        model_dir: str | Path,
        dpi: int = 300,
        image_format: str = "png",
        base_size: int = 1024,
        image_size: int = 640,
        crop_mode: bool = True,
        device: str = "cuda",
        verbose: bool = True
    ):
        """
        Inicializa el pipeline.

        Args:
            pdf_path: Ruta al archivo PDF de entrada
            output_base_dir: Directorio base para la salida
            model_dir: Directorio del modelo DeepSeek-OCR
            dpi: Resolución para convertir el PDF (default: 300)
            image_format: Formato de imagen PNG o JPEG (default: "png")
            base_size: Resolución vista global OCR (default: 1024)
            image_size: Resolución de crops OCR (default: 640)
            crop_mode: Activar modo de recorte OCR (default: True)
            device: Dispositivo para OCR ("cuda" o "cpu")
            verbose: Mostrar progreso detallado (default: True)
        """
        self.pdf_path = Path(pdf_path)
        self.output_base_dir = Path(output_base_dir)
        self.model_dir = Path(model_dir)
        self.dpi = dpi
        self.image_format = image_format
        self.base_size = base_size
        self.image_size = image_size
        self.crop_mode = crop_mode
        self.device = device
        self.verbose = verbose

        if not self.pdf_path.exists():
            raise FileNotFoundError(f"PDF no encontrado: {self.pdf_path}")

        if not self.model_dir.exists():
            raise FileNotFoundError(f"Modelo no encontrado: {self.model_dir}")

        # Inicializar el conversor de PDF
        self.pdf_converter = PDFToImageConverter(
            input_pdf=self.pdf_path,
            output_base_dir=self.output_base_dir
        )

        # El OCR se inicializará bajo demanda
        self.ocr_engine = None

    def _init_ocr(self):
        """Inicializa el motor OCR solo cuando se necesita."""
        if self.ocr_engine is None:
            if self.verbose:
                print("\n" + "="*80)
                print("🤖 INICIALIZANDO MOTOR OCR")
                print("="*80)

            self.ocr_engine = llmOCR(
                model_dir=str(self.model_dir),
                base_size=self.base_size,
                image_size=self.image_size,
                crop_mode=self.crop_mode,
                device=self.device,
                verbose=self.verbose
            )

    def process(
        self,
        first_page: int = 1,
        last_page: Optional[int] = None,
        prompt: Optional[str] = None
    ) -> Dict:
        """
        Ejecuta el pipeline completo: PDF -> Imágenes -> OCR.

        Args:
            first_page: Primera página a procesar (1-indexed)
            last_page: Última página a procesar (None = todas)
            prompt: Prompt personalizado para el OCR (None = usar default)

        Returns:
            Diccionario con resultados del procesamiento
        """
        start_time = time.time()

        if self.verbose:
            print("\n" + "="*80)
            print(f"📄 PIPELINE DE PROCESAMIENTO PDF -> OCR")
            print("="*80)
            print(f"PDF: {self.pdf_path.name}")
            print(f"Salida: {self.output_base_dir}")
            print("="*80 + "\n")

        # PASO 1: Convertir PDF a imágenes
        if self.verbose:
            print("\n" + "="*80)
            print("📸 PASO 1: CONVIRTIENDO PDF A IMÁGENES")
            print("="*80)

        try:
            image_files = self.pdf_converter.convert(
                dpi=self.dpi,
                first_page=first_page,
                last_page=last_page,
                fmt=self.image_format
            )
        except Exception as e:
            error_msg = f"Error al convertir PDF a imágenes: {str(e)}"
            if self.verbose:
                print(f"❌ {error_msg}")
            return {
                "success": False,
                "error": error_msg,
                "stage": "pdf_conversion"
            }

        if not image_files:
            return {
                "success": False,
                "error": "No se generaron imágenes",
                "stage": "pdf_conversion"
            }

        # PASO 2: Inicializar OCR
        self._init_ocr()

        # PASO 3: Procesar cada imagen con OCR
        if self.verbose:
            print("\n" + "="*80)
            print("🔍 PASO 2: APLICANDO OCR A CADA PÁGINA")
            print("="*80)

        ocr_results = []
        successful = 0
        failed = 0
        skipped = 0

        for idx, image_path in enumerate(image_files, start=1):
            if self.verbose:
                print(f"\n{'─'*80}")
                print(f"📄 Procesando página {idx}/{len(image_files)}")
                print(f"{'─'*80}")

            # El output_dir será el mismo directorio donde está la imagen
            output_dir = image_path.parent

            # Verificar si ya existe el archivo result.mmd
            result_mmd_file = output_dir / "result.mmd"
            if result_mmd_file.exists():
                if self.verbose:
                    print(f"⏭️ Saltando página {idx} - Ya existe {result_mmd_file.name}")

                skipped += 1
                ocr_results.append({
                    "page_num": idx,
                    "image_path": str(image_path),
                    "success": True,
                    "skipped": True,
                    "output_dir": str(output_dir),
                    "result_file": str(result_mmd_file),
                    "message": "Ya procesado anteriormente"
                })
                continue

            try:
                result = self.ocr_engine.getOCR(
                    image_path=str(image_path),
                    output_dir=str(output_dir),
                    prompt=prompt,
                    save_results=True,
                    clean_tags=True,
                    return_stats=True
                )

                if result.get("success"):
                    successful += 1
                    ocr_results.append({
                        "page_num": idx,
                        "image_path": str(image_path),
                        "success": True,
                        "skipped": False,
                        "output_dir": result.get("output_dir"),
                        "result_file": result.get("result_file"),
                        "text_full_file": result.get("text_full_file"),
                        "stats": result.get("stats")
                    })
                else:
                    failed += 1
                    ocr_results.append({
                        "page_num": idx,
                        "image_path": str(image_path),
                        "success": False,
                        "skipped": False,
                        "error": result.get("error")
                    })

            except Exception as e:
                failed += 1
                error_msg = f"Error procesando página {idx}: {str(e)}"
                if self.verbose:
                    print(f"❌ {error_msg}")
                ocr_results.append({
                    "page_num": idx,
                    "image_path": str(image_path),
                    "success": False,
                    "skipped": False,
                    "error": error_msg
                })

        # Calcular tiempo total
        total_time = time.time() - start_time

        # Crear resumen
        summary = {
            "pdf_name": self.pdf_path.name,
            "total_pages": len(image_files),
            "successful": successful,
            "failed": failed,
            "skipped": skipped,
            "total_time_seconds": total_time,
            "avg_time_per_page": total_time / len(image_files) if image_files else 0,
            "timestamp": datetime.now().isoformat(),
            "config": {
                "dpi": self.dpi,
                "image_format": self.image_format,
                "base_size": self.base_size,
                "image_size": self.image_size,
                "crop_mode": self.crop_mode,
                "device": self.device
            },
            "results": ocr_results
        }

        # Guardar resumen
        summary_file = self.pdf_converter.main_output_dir / "_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        # Crear resumen legible
        summary_txt_file = self.pdf_converter.main_output_dir / "_summary.txt"
        with open(summary_txt_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write(f"RESUMEN DE PROCESAMIENTO - {self.pdf_path.name}\n")
            f.write("="*80 + "\n\n")
            f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"PDF: {self.pdf_path}\n")
            f.write(f"Salida: {self.pdf_converter.main_output_dir}\n\n")
            f.write(f"Total de páginas procesadas: {len(image_files)}\n")
            f.write(f"Procesadas con OCR: {successful}\n")
            f.write(f"Saltadas (ya existían): {skipped}\n")
            f.write(f"Fallidas: {failed}\n")
            f.write(f"Tiempo total: {total_time:.2f} segundos\n")
            f.write(f"Tiempo promedio por página: {summary['avg_time_per_page']:.2f} segundos\n\n")

            f.write("="*80 + "\n")
            f.write("RESULTADOS POR PÁGINA\n")
            f.write("="*80 + "\n\n")

            for result in ocr_results:
                page_num = result['page_num']
                f.write(f"Página {page_num:03d}: ")
                if result.get('skipped'):
                    f.write("⏭️ SALTADA (ya existía)\n")
                    f.write(f"  - Resultado: {result.get('result_file')}\n")
                elif result['success']:
                    f.write("✓ OK\n")
                    f.write(f"  - Resultado: {result.get('result_file')}\n")
                    f.write(f"  - Texto limpio: {result.get('text_full_file')}\n")
                    if result.get('stats'):
                        time_s = result['stats'].get('total_time_seconds', 0)
                        f.write(f"  - Tiempo: {time_s:.2f}s\n")
                else:
                    f.write("✗ ERROR\n")
                    f.write(f"  - Error: {result.get('error')}\n")
                f.write("\n")

        # Mostrar resumen final
        if self.verbose:
            print("\n" + "="*80)
            print("📊 RESUMEN FINAL")
            print("="*80)
            print(f"Total de páginas: {len(image_files)}")
            print(f"✓ Procesadas con OCR: {successful}")
            print(f"⏭️ Saltadas (ya existían): {skipped}")
            print(f"✗ Fallidas: {failed}")
            print(f"⏱️ Tiempo total: {total_time:.2f} segundos")
            print(f"⏱️ Promedio por página: {summary['avg_time_per_page']:.2f} segundos")
            print(f"\n📄 Resumen guardado en:")
            print(f"  - JSON: {summary_file}")
            print(f"  - TXT:  {summary_txt_file}")
            print("="*80 + "\n")

        return {
            "success": True,
            "summary": summary,
            "summary_file": str(summary_file),
            "output_dir": str(self.pdf_converter.main_output_dir)
        }


def main():
    """
    Función principal para ejecutar el pipeline de forma standalone.
    """
    # ============================================
    # CONFIGURACIÓN - EDITAR AQUÍ
    # ============================================
    pdf_path = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\European Pharmacopoeia 10.0.pdf"
    output_base_dir = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\European_Pharmacopoeia_10_0"
    model_dir = r"E:\Proyectos\modelos\DeepSeek-OCR-main\DeepSeek-OCR"

    # Configuración de conversión PDF
    dpi = 300
    image_format = "png"

    # Configuración de OCR
    base_size = 1024
    image_size = 640
    crop_mode = True
    device = "cuda"  # "cuda" o "cpu"

    # Páginas a procesar
    first_page = 1
    last_page = None  # None = todas las páginas

    # Prompt personalizado (None = usar default)
    prompt = None
    # ============================================

    try:
        # Crear pipeline
        pipeline = PDFToOCRPipeline(
            pdf_path=pdf_path,
            output_base_dir=output_base_dir,
            model_dir=model_dir,
            dpi=dpi,
            image_format=image_format,
            base_size=base_size,
            image_size=image_size,
            crop_mode=crop_mode,
            device=device,
            verbose=True
        )

        # Ejecutar procesamiento
        result = pipeline.process(
            first_page=first_page,
            last_page=last_page,
            prompt=prompt
        )

        if result.get("success"):
            print("\n✅ Pipeline completado exitosamente!")
            return 0
        else:
            print(f"\n❌ Pipeline falló: {result.get('error')}")
            return 1

    except Exception as e:
        print(f"\n❌ Error crítico: {str(e)}")
        import traceback
        traceback.print_exc()
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
