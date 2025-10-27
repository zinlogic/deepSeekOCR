"""
Clase llmOCR para realizar OCR con el modelo DeepSeek-OCR
Permite instanciar el modelo una vez y procesar múltiples imágenes
"""

from transformers import AutoModel, AutoTokenizer
import torch
import os
from pathlib import Path
import time
import re


class llmOCR:
    """
    Clase para realizar OCR usando el modelo DeepSeek-OCR

    Ejemplo de uso:
        ocr = llmOCR(
            model_dir="path/to/model",
            base_size=1024,
            image_size=640,
            device="cuda"
        )

        result = ocr.getOCR(
            image_path="path/to/image.png",
            prompt="Convert to markdown"
        )
    """

    def __init__(
        self,
        model_dir: str,
        base_size: int = 1024,
        image_size: int = 640,
        crop_mode: bool = True,
        test_compress: bool = False,
        device: str = "cuda",
        dtype: str = "auto",
        trust_remote_code: bool = True,
        local_files_only: bool = True,
        verbose: bool = True
    ):
        """
        Inicializa el modelo OCR con las opciones de inferencia

        Args:
            model_dir: Directorio donde está el modelo
            base_size: Resolución de la vista global (default: 1024)
            image_size: Resolución de los crops/parches (default: 640)
            crop_mode: Activar modo de recorte para mayor detalle (default: True)
            test_compress: Activar compresión (default: False para mejor calidad)
            device: Dispositivo a usar ("cuda" o "cpu")
            dtype: Tipo de datos ("auto", "bfloat16", "float16", "float32")
            trust_remote_code: Permitir código remoto (default: True)
            local_files_only: Usar solo archivos locales (default: True)
            verbose: Mostrar información de progreso (default: True)
        """
        self.model_dir = model_dir
        self.base_size = base_size
        self.image_size = image_size
        self.crop_mode = crop_mode
        self.test_compress = test_compress
        self.verbose = verbose

        # Configurar variables de entorno
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

        # Determinar dispositivo y dtype
        if device == "cuda" and not torch.cuda.is_available():
            if self.verbose:
                print("⚠️ CUDA solicitado pero no disponible, usando CPU")
            device = "cpu"

        self.device = device

        # Determinar dtype automáticamente si es necesario
        if dtype == "auto":
            if self.device == "cuda":
                self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                self.dtype = torch.float32
        else:
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32
            }
            self.dtype = dtype_map.get(dtype, torch.float32)

        if self.verbose:
            print(f"🔧 Inicializando llmOCR...")
            if self.device == "cuda":
                print(f"✅ Usando GPU: {torch.cuda.get_device_name(0)}")
                print(f"💾 Memoria GPU inicial: {torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GB")
            else:
                print(f"💻 Usando CPU")

        # Optimizaciones para GPU
        if self.device == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # Cargar tokenizer
        if self.verbose:
            print("📥 Cargando tokenizer...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only
        )

        # Cargar modelo
        if self.verbose:
            print("📥 Cargando modelo...")

        self.model = AutoModel.from_pretrained(
            self.model_dir,
            trust_remote_code=trust_remote_code,
            use_safetensors=True,
            torch_dtype=self.dtype,
            attn_implementation="eager",
            local_files_only=local_files_only,
        ).to(self.device).eval()

        if self.verbose and self.device == "cuda":
            print(f"📍 Modelo cargado en: {next(self.model.parameters()).device}")
            print(f"💾 Memoria GPU después de cargar: {torch.cuda.memory_allocated(0) / 1024 ** 3:.2f} GB")

            total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            print(f"📊 GPU: {allocated:.2f} GB / {total_memory:.2f} GB usados")

        # Limpiar caché
        if self.device == "cuda":
            torch.cuda.empty_cache()

        if self.verbose:
            print("✅ Modelo OCR listo\n")

    @staticmethod
    def clean_ocr_tags(text):
        """
        Limpia las etiquetas de referencia del modelo preservando TODO el texto.

        El modelo genera texto en este formato:
        <|ref|>text<|/ref|><|det|>[[coordenadas]]<|/det|>
        Contenido real aquí

        Esta función elimina las etiquetas pero preserva todo el contenido que sigue.

        Args:
            text: Texto raw del modelo con etiquetas <|ref|> y <|det|>

        Returns:
            Texto limpio en markdown con TODO el contenido visible
        """
        if not text:
            return ""

        # Patrón que captura: etiqueta completa + texto que le sigue hasta la próxima etiqueta o final
        # Captura: <|ref\|>tipo<|/ref\|><|det\|>\[\[(.*?)\]\]<\|/det\|>\s* seguido de contenido
        pattern = r'<\|ref\|>(.*?)<\|/ref\|><\|det\|>\[\[(.*?)\]\]<\|/det\|>\s*'

        # Simplemente eliminar todas las etiquetas y dejar el texto que está entre ellas
        cleaned_text = re.sub(pattern, '', text, flags=re.DOTALL)

        # Limpiar espacios múltiples pero preservar estructura
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
        cleaned_text = cleaned_text.strip()

        return cleaned_text

    def getOCR(
        self,
        image_path: str,
        output_dir: str = None,
        prompt: str = None,
        save_results: bool = True,
        eval_mode: bool = False,
        return_stats: bool = False,
        clean_tags: bool = True
    ) -> dict:
        """
        Realiza OCR sobre una imagen

        Args:
            image_path: Ruta a la imagen a procesar
            output_dir: Directorio de salida (si None, usa el nombre de la imagen)
            prompt: Prompt personalizado (si None, usa el default)
            save_results: Guardar resultados automáticamente (default: True)
            eval_mode: Retornar el texto extraído (default: False)
            return_stats: Incluir estadísticas de tiempo/memoria (default: False)
            clean_tags: Limpiar etiquetas preservando TODO el texto (default: True)

        Returns:
            dict con:
                - success: bool indicando si fue exitoso
                - output_dir: ruta del directorio de salida
                - result_file: ruta al archivo result.mmd
                - text: texto extraído (solo si eval_mode=True)
                - text_with_headers: texto con encabezados/pies preservados
                - stats: estadísticas (solo si return_stats=True)
                - error: mensaje de error (solo si success=False)
        """
        # Validar que la imagen existe
        image_path_obj = Path(image_path)
        if not image_path_obj.exists():
            error_msg = f"❌ Error: No se encuentra el archivo de imagen: {image_path}"
            if self.verbose:
                print(error_msg)
            return {"success": False, "error": error_msg}

        # Determinar directorio de salida
        if output_dir is None:
            output_dir = image_path_obj.parent / image_path_obj.stem
        else:
            output_dir = Path(output_dir)

        # Crear directorio de salida si no existe
        output_dir.mkdir(parents=True, exist_ok=True)

        # Prompt optimizado para detección de regiones Y conversión a markdown
        if prompt is None:
            # prompt = ("<image>\n<|grounding|>Convert the document to markdown format.\n"
            #                 " Preserve all visible text including headers, footers, and page numbers.\n"
            #                 "Explicitly detect page headers and footers as separate sections."
            #                 "Detect and label them explicitly:\n"
            #                 "Use 'Header:' for text at the top margin.\n"
            #                 "Use 'Footer:' for text at the bottom margin.\n"
            #           )

            # prompt = ("<image>\n<|grounding|>Convert the document to markdown format.\n"
            #                 "Do not remove or alter of page numbers, chapter markers, or section labels.\n"
            #                 "Do not remove or alter of header, footnotes, endnotes, or appendices."
            #             )

            prompt = "<image>\n<|grounding|>Convert the document to markdown format."



        if self.verbose:
            print(f"🚀 Procesando: {image_path_obj.name}")
            print(f"📁 Output: {output_dir}")

        # Preparar medición de tiempo
        start_time = time.time()

        if self.device == "cuda":
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()

        try:
            # Una sola inferencia
            result_text = self.model.infer(
                self.tokenizer,
                prompt=prompt,
                image_file=str(image_path),
                output_path=str(output_dir),
                base_size=self.base_size,
                image_size=self.image_size,
                crop_mode=self.crop_mode,
                save_results=save_results,
                test_compress=self.test_compress,
                eval_mode=eval_mode,
            )

            # Calcular estadísticas
            end_time = time.time()
            total_time = end_time - start_time

            stats = {"total_time_seconds": total_time}

            if self.device == "cuda":
                gpu_end.record()
                torch.cuda.synchronize()
                gpu_time = gpu_start.elapsed_time(gpu_end)
                max_memory = torch.cuda.max_memory_allocated(0) / 1024 ** 3

                stats["gpu_time_ms"] = gpu_time
                stats["max_gpu_memory_gb"] = max_memory

                if self.verbose:
                    print(f"⏱️ Tiempo GPU: {gpu_time:.2f} ms")
                    print(f"💾 Memoria GPU máxima: {max_memory:.2f} GB")

            if self.verbose:
                print(f"⏱️ Tiempo total: {total_time:.2f} segundos")

            # Limpiar etiquetas si se solicitó
            cleaned_text = None
            if clean_tags and result_text:
                cleaned_text = self.clean_ocr_tags(result_text)

                # Guardar versión limpia con TODO el contenido
                if cleaned_text:
                    clean_file = output_dir / "result_full.mmd"
                    clean_file.write_text(cleaned_text, encoding="utf-8")
                    if self.verbose:
                        print(f"📄 Texto completo (limpio): {clean_file}")

            # Verificar archivos generados
            result_file = output_dir / "result.mmd"
            boxes_file = output_dir / "result_with_boxes.jpg"
            images_dir = output_dir / "images"

            if self.verbose:
                if result_file.exists():
                    print(f"✅ Resultado: {result_file}")
                if boxes_file.exists():
                    print(f"🖼️ Imagen con boxes: {boxes_file}")
                if images_dir.exists():
                    num_images = len(list(images_dir.glob("*.jpg")))
                    print(f"📸 Imágenes extraídas: {num_images} en {images_dir}")
                print()

            response = {
                "success": True,
                "output_dir": str(output_dir),
                "result_file": str(result_file) if result_file.exists() else None,
                "boxes_image": str(boxes_file) if boxes_file.exists() else None,
                "images_dir": str(images_dir) if images_dir.exists() else None
            }

            if result_text:
                response["text_raw"] = result_text

            if cleaned_text:
                response["text_with_headers"] = cleaned_text
                response["text_full_file"] = str(output_dir / "result_full.mmd")

            if return_stats:
                response["stats"] = stats

            return response

        except Exception as e:
            error_msg = f"❌ Error durante inferencia: {str(e)}"
            if self.verbose:
                print(error_msg)
                import traceback
                traceback.print_exc()

            return {
                "success": False,
                "error": error_msg,
                "output_dir": str(output_dir)
            }

        finally:
            # Limpiar memoria GPU
            if self.device == "cuda":
                torch.cuda.empty_cache()

    def batch_process(
        self,
        image_paths: list,
        output_base_dir: str = None,
        prompt: str = None,
        save_results: bool = True,
        verbose_per_image: bool = False
    ) -> list:
        """
        Procesa múltiples imágenes en batch

        Args:
            image_paths: Lista de rutas a imágenes
            output_base_dir: Directorio base de salida (cada imagen tendrá su subcarpeta)
            prompt: Prompt personalizado
            save_results: Guardar resultados automáticamente
            verbose_per_image: Mostrar progreso para cada imagen

        Returns:
            Lista de diccionarios con resultados de cada imagen
        """
        results = []
        original_verbose = self.verbose

        if not verbose_per_image:
            self.verbose = False

        print(f"\n🔄 Procesando {len(image_paths)} imágenes...\n")

        for idx, image_path in enumerate(image_paths, 1):
            print(f"[{idx}/{len(image_paths)}] Procesando: {Path(image_path).name}")

            if output_base_dir:
                output_dir = Path(output_base_dir) / Path(image_path).stem
            else:
                output_dir = None

            result = self.getOCR(
                image_path=image_path,
                output_dir=output_dir,
                prompt=prompt,
                save_results=save_results,
                return_stats=True
            )

            results.append(result)

            if result["success"]:
                print(f"  ✅ Completado en {result['stats']['total_time_seconds']:.2f}s")
            else:
                print(f"  ❌ Error: {result.get('error', 'Desconocido')}")

        self.verbose = original_verbose

        print(f"\n✅ Batch completado: {sum(1 for r in results if r['success'])}/{len(results)} exitosos\n")

        return results

    def get_info(self) -> dict:
        """
        Retorna información sobre la configuración del modelo

        Returns:
            dict con configuración actual
        """
        info = {
            "model_dir": self.model_dir,
            "device": self.device,
            "dtype": str(self.dtype),
            "base_size": self.base_size,
            "image_size": self.image_size,
            "crop_mode": self.crop_mode,
            "test_compress": self.test_compress
        }

        if self.device == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_allocated_gb"] = torch.cuda.memory_allocated(0) / 1024 ** 3
            info["gpu_memory_total_gb"] = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3

        return info

    def __repr__(self):
        return f"llmOCR(device={self.device}, base_size={self.base_size}, image_size={self.image_size})"


# Ejemplo de uso
if __name__ == "__main__":
    # Configuración
    MODEL_DIR = r"E:\Proyectos\modelos\DeepSeek-OCR-main\DeepSeek-OCR"
    IMAGE_FILE = r"E:\Proyectos\Agentes\Farmacopeas\Farmacopeas\pagina_1201\page_001.png"

    # Instanciar el OCR con configuración personalizada
    ocr = llmOCR(
        model_dir=MODEL_DIR,
        base_size=1024,      # Resolución base
        image_size=640,      # Resolución de crops
        crop_mode=True,      # Activar recortes para mayor detalle
        test_compress=False, # Desactivar compresión
        device="cuda",       # Usar GPU
        verbose=True         # Mostrar progreso
    )

    # Procesar una imagen
    result = ocr.getOCR(
        image_path=IMAGE_FILE,
        output_dir=None,
        save_results=True,
        clean_tags=True,
        return_stats=True
    )

    # Mostrar resultado
    if result["success"]:
        print(f"\n🎉 Proceso exitoso!")
        print(f"📁 Resultados en: {result['output_dir']}")
        print(f"📄 Archivo: {result['result_file']}")
        if "stats" in result:
            print(f"⏱️ Tiempo: {result['stats']['total_time_seconds']:.2f}s")
    else:
        print(f"\n❌ Error: {result['error']}")
