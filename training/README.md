# Avance 3 — LoRA de sombras para SIF

El dataset fusionado original (`data/inputs`) se conserva para evaluación sobre sofás. El entrenamiento usa **DESOBAv2** (principalmente exteriores) como piloto supervisado, no un dataset específico de interiores. Los pesos aún no están entrenados. El proyecto original mantiene su comportamiento si no se indica un adaptador.

## 1. Entrenar en Colab (recomendado)

Abre `training/train_lora.ipynb` en Colab, activa GPU (A100 si está disponible) y ejecuta sus celdas en orden. La primera celda requiere subir el ZIP del proyecto actualizado. La descarga inicial por defecto es un mirror público de DESOBAv2 de aproximadamente 925 MB; la versión HR es aproximadamente 6.82 GB. Verifica las condiciones de uso del dataset original. Si el mirror falla, descarga el RAR oficial y usa `--archive`.

Para ejecutar los mismos scripts en Linux/WSL, desde la raíz del proyecto, en un entorno de entrenamiento independiente con PyTorch CUDA instalado (>=2.4; no reinstales PyTorch de Colab):

```bash
python -m pip install -r training/requirements_train.txt
# Si no está instalado:
sudo apt-get install unrar
python training/download_training_data.py
python training/prepare_dataset.py --max-train 1000 --max-val 100 --max-test 100
```

Alternativas: `python training/download_training_data.py --archive /ruta/desobav2-256x256.rar` o `--full-resolution`. Si ya tienes la versión de 256 extraída, usa otro `--output` y luego `--raw` en preparación para HR.

### Prueba inicial y entrenamiento

```bash
python training/train_lora.py --steps 10 --batch-size 1 --accumulation 1 --eval-every 5 --val-batches 2 --output weights/shadow_smoke
python training/train_lora.py --steps 300 --batch-size 2 --accumulation 4 --eval-every 50 --output weights/shadow_pilot
python training/plot_loss.py weights/shadow_pilot
```

Si el piloto produce mejoras, lanzar una corrida de 1500 pasos desde cero para comparar o continuar el ajuste desde el mejor adaptador:

```bash
python training/train_lora.py --steps 1200 --batch-size 2 --accumulation 4 --eval-every 100 --lr 5e-5 --init-lora weights/shadow_pilot/best/pytorch_lora_weights.safetensors --output weights/shadow_lora
python training/plot_loss.py weights/shadow_lora
```

`--init-lora` inicializa los parámetros LoRA; no recupera el estado del optimizador. Si hay OOM, usa `--batch-size 1 --accumulation 8`; para una prueba rápida prepara un subconjunto con `--max-train 100 --max-val 20 --max-test 20` y otro directorio. `--optimizer adamw` es una alternativa si falla bitsandbytes; no es AdamW de 8 bits y debes documentarlo. `--precision auto` usa BF16 en GPU compatible (A100) y FP16 en caso contrario. No se han ejecutado estas dependencias ni el entrenamiento CUDA en el entorno de entrega.

## 2. Qué se está entrenando

- Mismo checkpoint SD 1.5 Inpainting que M4. U-Net de nueve canales: cuatro latentes de objetivo con ruido, un canal de máscara, cuatro latentes de composición enmascarada.
- VAE, encoder de texto y pesos base de U-Net congelados; LoRA rank/alpha 16 en proyecciones de atención `to_q`, `to_k`, `to_v`, `to_out.0`. Solo parámetros LoRA actualizados.
- Máscara blanca editable: dilatación de la sombra y anillo del objeto; el objeto se excluye. ROI con contexto, resolución 512. La versión pequeña del dataset se reescala: no añade detalle real.
- El objetivo supervisado es la fotografía con sombra. MSE de predicción del ruido con peso extra en sombra y región editable, no MSE RGB. Train con flip horizontal conjunto; validación sin augmentation y ruido/latentes con semilla fija.
- Respeta train/test oficiales y separa validación desde train por hash de píxeles del objetivo. Duplicados no idénticos y escenas similares podrían permanecer; no se afirma independencia total por escena.
- La máscara de entrenamiento/test DESOBAv2 se construye con la anotación real de sombra; esto es una condición privilegiada, no una predicción de sombras. La máscara de inferencia en M4 procede de la sombra algorítmica; el test real con sofás es necesario para determinar generalización.
- Cada corrida guarda `config.json`, `metrics.csv` (incluye paso 0), `latest/` y `best/` con `.safetensors`. Best corresponde al mínimo de loss de validación entre checkpoints entrenados, no garantiza mejora visual ni superar el paso 0. No usar test para seleccionar hiperparámetros.

## 3. Evaluación supervisada

```bash
python training/evaluate_lora.py --lora weights/shadow_pilot/best/pytorch_lora_weights.safetensors --limit 20 --output data/training/eval/pilot
```

Misma entrada, máscara, prompt, semilla, DDIM, strength y pasos para base y LoRA. Guardará las imágenes, hojas de comparación, MAE/RMSE en sombra (normalizados 0–1), MAE global, preservación de objeto, tiempos y VRAM. La preservación del objeto está forzada al componer fuera de la máscara, por lo que no es evidencia independiente de aprendizaje. La inferencia con máscara anotada no mide cómo detecta sombras. Los tiempos incluyen offload y se ven afectados por el calentamiento; no son benchmarks rigurosos.

## 4. Integrar en el proyecto original

Copia el archivo `best/pytorch_lora_weights.safetensors` de Colab a `weights/shadow_lora/pytorch_lora_weights.safetensors` en tu repositorio. El ZIP incluye M4 y main modificados solo para carga opcional y nombre de salida. No se cambia la geometría, máscara, sombra algorítmica o modelo base.

El requirements original declara Diffusers 0.29.2 y PEFT 0.21.0. Si hay error de API/importación LoRA, utiliza las versiones coherentes de Diffusers/PEFT/Transformers/HF Hub de `requirements_train.txt` en un entorno de inferencia separado con tus restantes dependencias (no sobrescribas tu entorno funcional sin respaldo). Primero prueba la carga con un par. La compatibilidad con la GPU/entorno exacto del repositorio no ha sido ejecutada aquí.

```bash
python main_pipeline.py --producto data/inputs/test/pair0041_item.jpg --habitacion data/inputs/test/pair0041_room.jpg --modo sin_controlnet
python main_pipeline.py --producto data/inputs/test/pair0041_item.jpg --habitacion data/inputs/test/pair0041_room.jpg --modo sin_controlnet --lora weights/shadow_lora/pytorch_lora_weights.safetensors --lora-scale 0.8
```

Sustituye `pair0041` por un par que exista. El resultado con LoRA usa el sufijo `_lora`. La opción también se aplica a ControlNet (pruébalo por separado). En Linux se puede usar `SIF_LORA_PATH=... SIF_LORA_SCALE=0.8 python main_pipeline.py ...`; para desactivarlo, elimina la variable. Las salidas principales se separan, pero el archivo auxiliar fijo `test_compositing.png` de M4 puede sobrescribirse. M1–M3 reutilizan sus intermediarios como antes.

Usa varios pares de tu dataset test, mismas semillas y parámetros, compara sombra de contacto, dirección, suavidad, sensación de flotación, fidelidad del sofá. Como tus pares no tienen ground truth, no calcules MAE contra una imagen real inexistente. Si la región editable es demasiado estrecha, amplía la máscara del suelo de forma controlada y evalúa esa modificación por separado; LoRA no puede crear sombras fuera de la región que M4 conserva en la composición final.

## 5. Si llega RoomBench

`prepare_dataset.py --manifest archivo.csv --output data/training/prepared/roombench` acepta un CSV de pares alineados con columnas:

```csv
id,group,split,source,target,object_mask,shadow_mask
sample01,scene01,train,source.png,target.png,object_mask.png,shadow_mask.png
```

`source` = misma escena y mismo sofá con sombra eliminada/degradada; `target` = misma escena con sombra correcta; `object_mask` y `shadow_mask` = imágenes binarias blanco/negro alineadas. Las rutas son relativas al CSV; `group` identifica escena/imagen objetivo, `split` es `train` o `test`. Hace falta construir estos datos a partir de la entrega real de RoomBench: sus máscaras de muebles no equivalen a máscaras de sombra. No se simula un downloader de un dataset privado ni se asume su estructura. Se puede entrenar desde cero con `--data ...` o iniciar desde el piloto con `--init-lora ...`. Mantener separado un test de interiores no usado en selección.

## Referencias

- DESOBAv2 / SGDiffusion, Liu et al., CVPR 2024: https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBAv2
- Mirror público (no oficial): https://huggingface.co/datasets/imthanhlv/DESOBAv2/tree/main
- API de inpainting: https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/inpaint
- LoRA Diffusers: https://huggingface.co/docs/diffusers/training/lora
