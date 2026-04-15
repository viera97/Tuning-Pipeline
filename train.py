import os
from typing import Any

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from peft import LoraConfig
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

from dotenv import load_dotenv
load_dotenv()

# Initial Configuration

#model_id = "Qwen/Qwen2.5-1.5B-Instruct"
model_id = "HuggingFaceTB/SmolLM2-135M"

#dataset_route = "datos_clientes.jsonl"
dataset_route = "Datasets/data.jsonl"
output_dir = "./finetunned_model"

# Cache route for models (to avoid re-downloading every time)
cache_route = "./models_cache"
os.makedirs(cache_route, exist_ok=True)

# Load Dataset
dataset = load_dataset("json", data_files=dataset_route, split="train")

print(dataset)

def convert_chat_to_text(row: dict[str, Any]) -> dict[str, str]:
    messages = row.get("messages", [])
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().capitalize()
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")
    return {"text": "\n".join(lines)}

dataset = dataset.map(
    convert_chat_to_text,
    remove_columns=dataset.column_names,
)


#print(dataset[0])

dataset = dataset.filter(lambda row: bool(row["text"].strip()))

use_gpu = torch.cuda.is_available()
support_bf16 = use_gpu and torch.cuda.is_bf16_supported()

# Config cuantization (loads the model in 4-bits to avoid saturating RAM/VRAM)
bnb_config = None
if use_gpu:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16 if support_bf16 else torch.float16,
    )

# Load tokenizer and model (uses local cache to avoid re-downloading)
_cache_model_dir = os.path.join(cache_route, model_id.replace("/", "--"))
_checked = os.path.isdir(_cache_model_dir) and any(f.endswith(".safetensors") or f.endswith(".bin") for f in os.listdir(_cache_model_dir))
print(f"[cache] Model {'found in local cache' if _checked else 'NOT found, downloading...'}: {_cache_model_dir}")

tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_route)
# Necessary adjustment for some models that do not have a default padding token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Fallback template to avoid failures if any internal code path still calls apply_chat_template.
if tokenizer.chat_template is None:
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "{{ message['role'] }}: {{ message['content'] }}\n"
        "{% endfor %}"
    )

model_kwargs: dict[str, Any] = {
    "cache_dir": cache_route,
    "device_map": "auto" if use_gpu else "cpu",
}
if bnb_config is not None:
    model_kwargs["quantization_config"] = bnb_config

model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

# Configuring LoRA (Low-Rank Adaptation)
peft_config = LoraConfig(
    #r=50,
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"] # target training
)

# Training arguments
training_args = SFTConfig(
    output_dir=output_dir,
    per_device_train_batch_size=2, # Adjust according to your VRAM memory
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    max_steps=200, # Adjust according to the size of your dataset (or use num_train_epochs)
    save_steps=50,
    fp16=False,
    bf16=support_bf16,
    use_cpu=not use_gpu,
    optim="paged_adamw_8bit" if use_gpu else "adamw_torch",
    dataset_text_field="text",
    max_length=1024,
)


# 7. Initialize the Trainer (SFTTrainer facilitates chat formatting)
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    args=training_args,
)


# 8. Start training!
print("Starting training...")
trainer.train()

# 9. Save the final model (LoRA Adapters + base model if not using 4-bit quantization)
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
print(f"Model saved in {output_dir}")