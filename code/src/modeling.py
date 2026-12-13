"""Load the text part of Gemma 3 4B in 4-bit so that it fits (and trains) on a 4 GB GPU.

Embeddings stay on the CPU (bf16), decoder layers and lm_head are NF4 on the GPU, the vision
tower is not loaded. Needs about 2.1 GB of VRAM before the KV cache.
"""
import time
from pathlib import Path

import bitsandbytes as bnb
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoTokenizer, Gemma3ForCausalLM

MODELS = {
    # ungated mirror of google/gemma-3-4b-it with identical weights
    "gemma": "unsloth/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}


def compute_dtype():
    """bf16 where supported; on a T4 use float32 compute, because Gemma 3 overflows in fp16."""
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32


class CpuEmbedding(nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.table, self.scale = weight, scale  # plain attribute: never moved to the GPU

    def forward(self, ids):
        return nn.functional.embedding(ids.cpu(), self.table).to("cuda", compute_dtype()) * self.scale


def _quantize(weight):
    layer = bnb.nn.Linear4bit(weight.shape[1], weight.shape[0], bias=False, compute_dtype=compute_dtype(),
                              quant_type="nf4")
    layer.weight = bnb.nn.Params4bit(weight, requires_grad=False, quant_type="nf4")
    return layer.to("cuda")


def load(model_key, adapter=None, trainable=False):
    path = snapshot_download(MODELS[model_key], allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"])
    config = AutoConfig.from_pretrained(path).text_config
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Gemma3ForCausalLM(config)
    linear = {n for n, m in model.named_modules() if isinstance(m, nn.Linear)}

    for file in sorted(Path(path).glob("*.safetensors")):
        with safe_open(file, "pt") as f:
            for key in f.keys():
                if "language_model." not in key:
                    continue
                name = key.replace("language_model.", "", 1) if key.startswith("language_model.") \
                    else key.replace("model.language_model.", "model.", 1)
                weight, module = f.get_tensor(key), name.rsplit(".", 1)[0]
                if module == "model.embed_tokens":
                    model.lm_head = _quantize(weight)  # tied weights: the head gets a quantised copy
                    scale = torch.tensor(config.hidden_size ** 0.5, dtype=torch.bfloat16).item()
                    model.model.embed_tokens = CpuEmbedding(weight.clone(), scale)
                elif module in linear:
                    model.set_submodule(module, _quantize(weight))
                else:
                    param = nn.Parameter(weight.to("cuda", compute_dtype()), requires_grad=False)
                    setattr(model.get_submodule(module), "weight", param)
    for attr in ("rotary_emb", "rotary_emb_local"):
        if hasattr(model.model, attr):
            old = getattr(model.model, attr)
            setattr(model.model, attr, type(old)(config=old.config).to("cuda"))
    left = [n for n, p in model.named_parameters() if p.is_meta] + [n for n, b in model.named_buffers() if b.is_meta]
    assert not left, f"weights not loaded: {left[:5]}"
    model.is_loaded_in_4bit = True
    torch.cuda.empty_cache()  # drop the buffers used for quantisation, they do not fit next to the KV cache
    torch.cuda.reset_peak_memory_stats()
    if not trainable:  # Windows silently spills to slow shared memory instead of raising an OOM error
        torch.cuda.set_per_process_memory_fraction(0.84)
    print(f"{model_key} loaded, {torch.cuda.memory_allocated() / 2**30:.2f} GB on the GPU", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=trainable)
    return model if trainable else model.eval(), tokenizer


@torch.inference_mode()
def generate(model, tokenizer, conversations, max_new_tokens, token_budget=9000, temperature=0.0, num_return=1,
             on_batch=None):
    """Batched generation, longest prompts first; batch size follows from a KV-cache token budget."""
    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in conversations]
    ids = [tokenizer(t, add_special_tokens=False).input_ids for t in texts]
    order, out, i, t0 = sorted(range(len(ids)), key=lambda k: -len(ids[k])), [None] * len(ids), 0, time.time()
    stop = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<end_of_turn>")]
    sampling = dict(do_sample=True, temperature=temperature, top_p=0.95, top_k=64) if temperature else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    shrink = 1.0  # temporary reduction for a batch that did not fit
    while i < len(order):
        size = max(1, int(shrink * token_budget) // ((len(ids[order[i]]) + max_new_tokens) * num_return))
        batch = order[i:i + size]
        enc = tokenizer.pad({"input_ids": [ids[k] for k in batch]}, return_tensors="pt").to("cuda")
        try:
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, num_return_sequences=num_return,
                                 pad_token_id=tokenizer.pad_token_id, eos_token_id=stop, **sampling)
        except torch.OutOfMemoryError:
            if size == 1:
                raise
            shrink *= 0.85
            torch.cuda.empty_cache()
            continue
        dec = tokenizer.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        for j, k in enumerate(batch):
            out[k] = dec[j * num_return:(j + 1) * num_return]
        i, shrink = i + size, 1.0
        if on_batch:
            on_batch({k: out[k] for k in batch})
        print(f"{min(i, len(order))}/{len(order)} {time.time() - t0:.0f}s batch={size}", flush=True)
    return out
