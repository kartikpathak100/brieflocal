# Third-Party Open-Source & Model Weight Notices

BriefLocal incorporates or derives local model weights from the following open-source projects:

---

## 1. Qwen2.5-0.5B-Instruct (Quantized Derivative Weights)
- **Upstream Source:** `https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct`
- **Copyright:** Copyright (c) 2024 Alibaba Cloud. All rights reserved.
- **License:** Apache License, Version 2.0 (`http://www.apache.org/licenses/LICENSE-2.0`)
- **Apache-2.0 §4(b) Modification Notice:** When `src/brieflocal/quantize.py` is executed, BF16 weights are modified into **4-bit and 8-bit affine-quantized (`group_size=64`) Apple MLX weights** by BriefLocal.

---

## 2. Faster-Whisper, CTranslate2, ONNX Runtime & PyAV
- **`faster-whisper`:** Copyright (c) SYSTRAN — **MIT License**
- **`ctranslate2`:** Copyright (c) OpenNMT / SYSTRAN — **MIT License**
- **`onnxruntime`:** Copyright (c) Microsoft Corporation — **MIT License**
- **`av` (PyAV):** **BSD-3-Clause License**
- **Whisper Model Weights (`whisper-tiny.en` / `base.en`):** Copyright (c) OpenAI — **MIT License**

---

## 3. Apple MLX & MLX-LM
- **Packages:** `mlx`, `mlx-metal`, `mlx-lm`
- **Copyright:** Copyright (c) 2023–2024 Apple Inc.
- **License:** MIT License

---

## 4. Flet & Flutter Engine
- **Packages:** `flet`, `flet-cli`, `flet-web`, `flet-desktop`
- **License:** Flet (`Apache-2.0`, Appveyor Systems Inc.) · Flutter (`BSD-3-Clause`, The Flutter Authors)

---

## 5. Hugging Face Libraries & Unmodified MPL-2.0 Components
- **`transformers`, `huggingface-hub`, `tokenizers`, `safetensors`, `kernels`, `hf-xet`:** Apache-2.0
- **`sentencepiece`:** Apache-2.0 (Google Inc.) · **`numpy`:** BSD-3-Clause · **`pydantic`, `anyio`, `rich`, `typer`:** MIT
- **`certifi` & `tqdm` (unmodified MPL-2.0 §3.2 disclosure):** Upstream sources at `https://github.com/certifi/python-certifi` and `https://github.com/tqdm/tqdm`.
