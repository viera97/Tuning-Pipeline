#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print("[cmd]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_sentencepiece() -> None:
    try:
        import sentencepiece  # noqa: F401
    except ImportError:
        print("[info] Instalando dependencia faltante: sentencepiece")
        run([sys.executable, "-m", "pip", "install", "sentencepiece"])


def ensure_llama_cpp(llama_cpp_dir: Path) -> None:
    if llama_cpp_dir.is_dir():
        print(f"[ok] llama.cpp encontrado en: {llama_cpp_dir}")
        return
    print(f"[info] Clonando llama.cpp en: {llama_cpp_dir}")
    run(["git", "clone", "https://github.com/ggerganov/llama.cpp.git", str(llama_cpp_dir)])


def detect_base_model_from_adapter(adapter_dir: Path) -> str:
    adapter_cfg = adapter_dir / "adapter_config.json"
    if not adapter_cfg.is_file():
        raise FileNotFoundError(f"No existe {adapter_cfg}")
    data = json.loads(adapter_cfg.read_text(encoding="utf-8"))
    base = str(data.get("base_model_name_or_path", "")).strip()
    if not base:
        raise ValueError("adapter_config.json no contiene base_model_name_or_path")
    return base


def merge_lora_if_needed(merged_dir: Path, adapter_dir: Path, cache_dir: Path) -> None:
    model_file = merged_dir / "model.safetensors"
    if model_file.is_file():
        print(f"[ok] Modelo fusionado ya existe en: {merged_dir}")
        return

    print("[info] No se encontró modelo fusionado. Fusionando LoRA...")
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import PreTrainedModel
    import torch

    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de adaptadores: {adapter_dir}")

    base_model_id = detect_base_model_from_adapter(adapter_dir)
    print(f"[info] Modelo base detectado: {base_model_id}")

    use_gpu = torch.cuda.is_available()
    dtype = torch.float16 if use_gpu else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        cache_dir=str(cache_dir),
        device_map="auto" if use_gpu else "cpu",
        low_cpu_mem_usage=True,
        dtype=dtype,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))

    merge_and_unload = getattr(peft_model, "merge_and_unload", None)
    if not callable(merge_and_unload):
        raise RuntimeError("El modelo cargado no soporta merge_and_unload()")

    merged_model = cast(PreTrainedModel, merge_and_unload())
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_dir))

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, cache_dir=str(cache_dir))
    tokenizer.save_pretrained(str(merged_dir))
    print(f"[ok] Modelo fusionado guardado en: {merged_dir}")


def convert_to_gguf(merged_dir: Path, llama_cpp_dir: Path, output_file: Path, outtype: str) -> None:
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(f"No existe el convertidor: {converter}")

    output_file.parent.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable,
            str(converter),
            str(merged_dir),
            "--outfile",
            str(output_file),
            "--outtype",
            outtype,
        ]
    )


def maybe_quantize(llama_cpp_dir: Path, input_gguf: Path, quantized_gguf: Path, quant: str) -> None:
    # Soporta builds nuevas y antiguas.
    candidates = [
        llama_cpp_dir / "build" / "bin" / "llama-quantize",
        llama_cpp_dir / "build" / "bin" / "quantize",
        llama_cpp_dir / "llama-quantize",
        llama_cpp_dir / "quantize",
    ]
    quant_bin = next((p for p in candidates if p.is_file()), None)

    if quant_bin is None:
        if shutil.which("cmake") is None:
            raise RuntimeError(
                "No encontré binario de cuantización y cmake no está disponible para compilar llama.cpp"
            )

        print("[info] Compilando llama.cpp para habilitar cuantización...")
        build_dir = llama_cpp_dir / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        run(["cmake", "-S", str(llama_cpp_dir), "-B", str(build_dir)])
        run(["cmake", "--build", str(build_dir), "-j"])

        quant_bin = next((p for p in candidates if p.is_file()), None)
        if quant_bin is None:
            raise RuntimeError("No se pudo encontrar el binario de cuantización tras compilar llama.cpp")

    print(f"[info] Cuantizando a {quant}...")
    run([str(quant_bin), str(input_gguf), str(quantized_gguf), quant])
    print(f"[ok] Modelo cuantizado guardado en: {quantized_gguf}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fusiona LoRA (si hace falta) y convierte un modelo a GGUF para LM Studio"
    )
    parser.add_argument("--workspace", default=".", help="Ruta raíz del proyecto")
    parser.add_argument("--adapter-dir", default="modelo-negocio-finetuned", help="Carpeta con adaptadores LoRA")
    parser.add_argument("--merged-dir", default="modelo-fusionado", help="Carpeta del modelo fusionado")
    parser.add_argument("--cache-dir", default="modelos_cache", help="Carpeta cache de HF")
    parser.add_argument("--llama-cpp-dir", default="llama.cpp", help="Carpeta de llama.cpp")
    parser.add_argument("--output", default="modelo-fusionado-f16.gguf", help="Ruta del GGUF de salida")
    parser.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0", "tq1_0", "tq2_0", "auto"], help="Tipo de salida GGUF")
    parser.add_argument("--skip-merge", action="store_true", help="No intentar fusionar LoRA")
    parser.add_argument("--quantize", default="", help="Cuantización opcional (ej: Q4_K_M)")
    parser.add_argument("--quantized-output", default="", help="Salida GGUF cuantizada")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    workspace = Path(args.workspace).resolve()
    adapter_dir = (workspace / args.adapter_dir).resolve()
    merged_dir = (workspace / args.merged_dir).resolve()
    cache_dir = (workspace / args.cache_dir).resolve()
    llama_cpp_dir = (workspace / args.llama_cpp_dir).resolve()
    output_file = (workspace / args.output).resolve()

    print(f"[info] Workspace: {workspace}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_merge:
        merge_lora_if_needed(merged_dir, adapter_dir, cache_dir)

    if not merged_dir.is_dir():
        raise FileNotFoundError(
            f"No existe el modelo fusionado en {merged_dir}. Ejecuta sin --skip-merge o crea el modelo antes."
        )

    ensure_llama_cpp(llama_cpp_dir)
    ensure_sentencepiece()
    convert_to_gguf(merged_dir, llama_cpp_dir, output_file, args.outtype)
    print(f"[ok] GGUF generado en: {output_file}")

    if args.quantize:
        quantized_output = args.quantized_output.strip()
        if not quantized_output:
            quantized_output = output_file.with_name(
                output_file.stem + f"-{args.quantize.lower()}" + output_file.suffix
            ).as_posix()
        quantized_path = Path(quantized_output)
        if not quantized_path.is_absolute():
            quantized_path = (workspace / quantized_path).resolve()
        maybe_quantize(llama_cpp_dir, output_file, quantized_path, args.quantize)


if __name__ == "__main__":
    main()
