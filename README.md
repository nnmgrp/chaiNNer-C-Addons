# chaiNNer-C-Addons

Модульный пакет аддонов для портативной сборки [Rift73/chaiNNer-C](https://github.com/Rift73/chaiNNer-C) (`v0.3.14+`).

**Главный принцип:** ни один оригинальный файл `Rift73` (и бинарник `chainner_ext.pyd`) не редактируется и не перезаписывается. Пакет ставится рядом в `resources/src/_chainner_addons/` и подключается через тонкие загрузчики в `resources/src/packages/.../`. При выходе новой версии `Rift73` достаточно распаковать свежий `chaiNNer-C`, открыть менеджер и нажать **«Установить / Обновить»**.

<img width="738" height="626" alt="image" src="https://github.com/user-attachments/assets/b0bd70df-4e48-4e88-8315-628b292571da" />

---

## Быстрая установка (в 2 клика, без консоли)

1. Скачайте архив из [GitHub Releases](https://github.com/nnmgrp/chaiNNer-C-Addons/releases) (или `Code -> Download ZIP`) и распакуйте в любую папку.
2. Запустите двойным кликом **`chaiNNer-C-Addons-Manager.bat`**.
3. В открывшемся окне:
   - Выберите папку с распакованным `chaiNNer-C` через **«Обзор…»** (менеджер также ищет её автоматически рядом и в `Downloads`).
   - Отметьте галочками нужные аддоны.
   - При необходимости включите:
     - **«Установить Python-зависимости»** — сам поставит `kandinsky-image-sr[gguf]` во встроенный Python портативки;
     - **«Скачать официальные DLL SD.cpp (C API v2)»** — сам скачает свежую `stable-diffusion.dll` (C API v2) из официального релиза `leejet/stable-diffusion.cpp` с выбором бэкенда (`CUDA 12` / `Vulkan` / `CPU`) и сохранит в локальный кэш (`%LOCALAPPDATA%\chaiNNer-C-Addons\bin-cache\`), чтобы при обновлениях `chaiNNer-C` не качать повторно. Если выбран `CUDA 12` и в системе уже стоит CUDA 12 Toolkit, лишние 563 MB `cudart` не скачиваются.
   - Нажмите **«Установить / Обновить»** и запустите `chaiNNer-C`.
4. Чтобы полностью удалить все аддоны без следов — нажмите **«Удалить все аддоны»** в менеджере (или запустите `uninstall.bat`).

---

## Этапы (Roadmap)

| Этап | Модуль (`addons.json`) | Статус | Что даёт |
| --- | --- | --- | --- |
| **1** | `sdcpp` | **Готово** | Ноды `SD.cpp (C API v2) / PyTorch Kandinsky + LoRA + Qwen-Image-2.1` |
| 2 | `spandrel_custom_arches` | Планируется | Регистрация `LAWFFT`, `GateRv2`, `ConverseDnCNN`, `UNet`, `SRResNet`, `SwinUNet` через `spandrel.MAIN_REGISTRY` |
| 3 | `trt_fft_engine` | Планируется | Нода `Build FFT Engine` + `trt_dft_plugins.dll` + runtime-хук на `drft.load_plugins()` |
| 4 | `save_video_nvenc` | Планируется | Отдельная pure-Python нода `Save Video (NVENC)` через `ffmpeg` без правки `chainner_ext.pyd` |
| 5 | `rfmsr` | Планируется | Нода `RFMSR 1.4B` |

Новые этапы добавляются в `addons.json` и автоматически появляются новыми галочками в `chaiNNer-C-Addons-Manager`.

---

## Этап 1: `sdcpp` (SD.cpp C API v2 + PyTorch Kandinsky + LoRA + Qwen-Image-2.1)

### Ноды (категория `SD.cpp` внутри `chaiNNer_pytorch`)

1. **`Load Generative Model (SD.cpp / PyTorch)`** (`chainner:sdcpp:load_model`)
   - **Умный автопоиск через [`spandrel_diff` (nnmgrp/LazySD-Models)](https://github.com/nnmgrp/LazySD-Models)** — достаточно указать папку модели (`Model Directory`):
     - Автоматически поднимается к корню модели, если случайно выбрана подпапка `transformer/` или `vae/` (как у Kandinsky ImageSR).
     - Сопоставляет папку/GGUF с карточкой модели из `LazySD-Models` (поддерживаются `Kandinsky ImageSR 2.0`, `Qwen-Image-2.1` / `Qwen-Image-2.1-SR`, `SeedVR2`, `FLUX`, `SDXL`, `SD3` и др.).
     - Автоматически находит `VAE`, `CLIP-L`, `T5 / LLM`, `MMProj` рядом с моделью или в общих папках энкодеров (`Shared Models / Encoders Dir`, переменная окружения `SPANDREL_DIFF_SHARED_DIRS` / `CHAINNER_SDCPP_SHARED_DIR`, а также `models/` у `LazySD-UI`).
     - По умолчанию поля ручного переопределения скрыты для компактного вида ноды — включите галочку **`Manual Component Overrides`**, если нужно вручную подменить компонент или задать общую папку энкодеров.
     - Файлы с `lora` в имени/папке `loras/` пропускаются при поиске базы, чтобы подключать их через `Apply LoRA`.
   - Также доступен режим `Single File`.
   - **Выходы:** `Model` (`DiffusionModel`), `Directory`, `Name`, `Architecture`.
2. **`Apply LoRA (SD.cpp)`** (`chainner:sdcpp:apply_lora`)
   - Иммутабельный стек LoRA-адаптеров (`Load Model -> Apply LoRA -> Apply LoRA -> Process Image`).
   - Поддерживает SR-адаптеры, включая `sr_lora.safetensors` для `Qwen-Image-2.1-SR`.
   - **Выходы:** `Model`, `Directory`, `Name` (прокидываются дальше по цепи).
3. **`Process Image (SD.cpp / PyTorch)`** (`chainner:sdcpp:process_image`)
   - Переключатель `Backend`: `Auto` / `SD.cpp (C API v2)` / `PyTorch`. Если `stable-diffusion.dll` (C API v2) отсутствует или обнаружена старая v1-DLL, пункт `SD.cpp` скрывается.
   - Компактный **`Preset`**: `Model Card (Auto)` / `Qwen SR (20 steps, CFG 2.0)` / `Fast LoRA / Restore (8 steps, CFG 1.0)` / `Turbo / DMD2 / Klein (4 steps, CFG 1.0)` / `Custom (Manual Controls)` (разворачивает `Steps`, `CFG Scale`, `Denoise Strength`, `Sampler`, `Creativity`).
   - Компактный **`Prompt Preset`**: `Custom` (показывает `Prompt` / `Negative Prompt`), `Qwen-Image-2.1-SR (Official Restore)`, `General SR (Crisp Details)`, `Empty (Prompt-Free / Kandinsky)`.
   - `Image Input Mode (SD.cpp)`: `Auto` (учитывает `input_mode` из карточки модели: для `qwen_image` / `qwen_image_2_1` подаёт исходник через `ref_images` + `sd_opt_set_tensors`, для остальных — через `init_image`), `Init Image (img2img)`, `Ref Image (Qwen-Image / Edit / SR)`.
   - Поддерживаются LLM-энкодеры (`llm_path`) как для `Qwen-Image-2.1`, так и для `FLUX.2 Klein 9B` (`Qwen3-8B`).
   - Тайлинг с перекрытием и окном Ханна (`Tile Size = 0` — кадр целиком), отмена, прогресс и подробное логирование параметров запуска.

### Как разложить папку для `Qwen-Image-2.1` / `Qwen-Image-2.1-SR`

Положите в одну папку (например, `D:\Models\Qwen-Image-2.1\`):
- `qwen-image-2.1-Q4_K_M.gguf` (или `.safetensors` DiT)
- `qwen_image_vae.safetensors` (VAE)
- `Qwen3-VL-8B-Instruct-Q4_K_M.gguf` (LLM text encoder → `llm_path`)
- `mmproj-Qwen3-VL-8B-F16.gguf` (Vision projector → `llm_vision_path`)

Затем выберите эту папку в `Load Generative Model`, подключите `Apply LoRA` с `sr_lora.safetensors` (из [DiffSynth-Studio/Qwen-Image-2.1-SR](https://modelscope.ai/models/DiffSynth-Studio/Qwen-Image-2.1-SR)) и передайте в `Process Image`.

> **Куда класть LoRA-адаптеры?** Можно сложить их в подпапку `loras\` прямо внутри папки модели (например, `Qwen-Image-2.1-GGUF\loras\sr_lora.safetensors`) или в общую папку `models\loras\`. `Load Generative Model` (`spandrel_diff`) автоматически игнорирует папку `loras\` и файлы с `lora` в имени при поиске базовой модели, а подключаете нужный адаптер вы через ноду `Apply LoRA (SD.cpp)`.

> Примечание: `Template-DetailScale` из `DiffSynth-Studio` — отдельный PyTorch-механизм `TemplatePipeline` и не поддерживается в `stable-diffusion.cpp`. В `SD.cpp` работает связка базовой `Qwen-Image-2.1` + `mmproj` + `ref_images` + `sr_lora.safetensors`.

---

## CLI-установка (для продвинутых / скриптов)

```powershell
# Предпросмотр
.\install.ps1 -Target "C:\path\to\chaiNNer-C" -DryRun

# Установка с авто-pip и smoke-test
.\install.ps1 -Target "C:\path\to\chaiNNer-C" -InstallPip -DownloadBinaries -SmokeTest

# Dev-режим (junction вместо копирования)
.\install.ps1 -Target "C:\path\to\chaiNNer-C" -Mode junction

# Проверка уже установленных аддонов
.\install.ps1 -Target "C:\path\to\chaiNNer-C" -VerifyOnly

# Полное удаление
.\install.ps1 -Target "C:\path\to\chaiNNer-C" -Uninstall
```

---

## Тесты

```powershell
$env:PYTHONPATH = "F:\Downloads\chaiNNer-C-Addons\addons\sdcpp;F:\Downloads\chaiNNer_C_git\backend\src"
& "F:\Downloads\chaiNNer-C-v0.3.4-win-x64\python\python\python.exe" -m pytest tests -v
```
