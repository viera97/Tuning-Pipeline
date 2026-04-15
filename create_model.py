import json
import os
import subprocess
from typing import cast

from dotenv import load_dotenv
load_dotenv()

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel
from peft import PeftModel
import torch

training_path = "./modelo-negocio-finetuned"
output_path = "./fusioned_model"
cache_path = "./models_cache"
ollama_model_name = "My Bot"
quantize_ollama = os.getenv("OLLAMA_QUANTIZE", "").strip()

use_gpu = torch.cuda.is_available()
load_dtype = torch.float16 if use_gpu else torch.float32

checkpoint = os.getenv("ADAPTER_CHECKPOINT", "").strip()
if checkpoint:
    adapters_path = os.path.join(training_path, checkpoint)
else:
    adapters_path = training_path

if not os.path.isdir(adapters_path):
    raise FileNotFoundError(f"Adapters path does not exist: {adapters_path}")

adapter_config_path = os.path.join(adapters_path, "adapter_config.json")
if not os.path.isfile(adapter_config_path):
    raise FileNotFoundError(f"adapter_config.json was not found in: {adapters_path}")

with open(adapter_config_path, "r", encoding="utf-8") as f:
    adapter_config = json.load(f)

base_path = adapter_config.get("base_model_name_or_path", "").strip()
if not base_path:
    raise ValueError("adapter_config.json does not include base_model_name_or_path")

print(f"Source adapters: {adapters_path}")
print(f"Detected base model: {base_path}")

print("Loading base model...")
# Load using the same model family used in train.py.
base_model = AutoModelForCausalLM.from_pretrained(
    base_path,
    low_cpu_mem_usage=True,
    dtype=load_dtype,
    device_map="auto" if use_gpu else "cpu",
    cache_dir=cache_path,
)

print("Loading adapters...")
peft_model = PeftModel.from_pretrained(base_model, adapters_path)

print("Merging...")
merge_and_unload = getattr(peft_model, "merge_and_unload", None)
if not callable(merge_and_unload):
    raise RuntimeError("The loaded model does not support merge_and_unload().")
merged_model = cast(PreTrainedModel, merge_and_unload())

print("Saving full model...")
merged_model.save_pretrained(output_path)
tokenizer = AutoTokenizer.from_pretrained(base_path, cache_dir=cache_path)
tokenizer.save_pretrained(output_path)

print("Done! Merged model saved in folder:", output_path)

print("Creating Ollama model from Safetensors...")
modelfile_path = os.path.join(output_path, "Modelfile")
output_path_abs = os.path.abspath(output_path)
with open(modelfile_path, "w", encoding="utf-8") as f:
    f.write(f"FROM {output_path_abs}\n")

create_cmd = [
    "ollama",
    "create",
    ollama_model_name,
    "-f",
    modelfile_path,
    "--experimental",
]
if quantize_ollama:
    create_cmd.extend(["--quantize", quantize_ollama])

subprocess.run(create_cmd, check=True)
print("Done! Model created in Ollama:", ollama_model_name)
