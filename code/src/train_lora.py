"""QLoRA SFT on verified programs (training part of train.csv only). Fits on a 4 GB GPU.

  python src/train_lora.py --model mamay --data results/sft_tool_mamay.jsonl --out outputs/lora
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

from data import load_split
from modeling import compute_dtype, load
from prompts import build_messages


def load_examples(paths, max_per_problem, seed):
    train, val = load_split()
    by_id, val_ids = {}, set(val.id)
    for path in paths:
        for line in Path(path).read_text(encoding="utf8").splitlines():
            s = json.loads(line)
            assert s["id"] not in val_ids, "validation leak"
            by_id.setdefault(s["id"], {})[s["solution"]] = s
    rng, out = random.Random(seed), []
    for sols in by_id.values():
        sols = list(sols.values())
        out += rng.sample(sols, min(max_per_problem, len(sols)))
    print(f"{len(out)} solutions of {len(by_id)}/{len(train)} training problems")
    return out


def encode(tok, ex, strategy):
    prompt = tok.apply_chat_template(build_messages(ex, strategy), tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False).input_ids
    c = tok(ex["solution"] + "<end_of_turn>", add_special_tokens=False).input_ids
    return p, c


def batch_loss(model, tok, batch):
    """Cross-entropy on the solution tokens only; logits are computed just for them to save memory."""
    width = max(len(p) + len(c) for p, c in batch)
    ids = torch.full((len(batch), width), tok.pad_token_id)
    mask, target = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for i, (p, c) in enumerate(batch):
        n = len(p) + len(c)
        ids[i, :n], mask[i, :n] = torch.tensor(p + c), 1
        target[i, len(p):n] = True
    ids, mask, target = ids.cuda(), mask.cuda(), target.cuda()
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    logits = base.lm_head(hidden[:, :-1][target[:, 1:]])
    return torch.nn.functional.cross_entropy(logits.float(), ids[:, 1:][target[:, 1:]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gemma", "mamay"], default="mamay")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--strategy", default="tool_sft")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-per-problem", type=int, default=2)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    model, tok = load(a.model, trainable=True)
    data = [encode(tok, ex, a.strategy) for ex in load_examples(a.data, a.max_per_problem, a.seed)]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    model.train()
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    steps = math.ceil(len(data) * a.epochs / (a.batch * a.accum))
    warmup = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * max(0, s - warmup) / max(1, steps - warmup)))))

    order, log, t0 = [], [], time.time()
    for step in range(steps):
        total = 0.0
        for _ in range(a.accum):
            if len(order) < a.batch:
                order = random.sample(range(len(data)), len(data)) + order
            batch = [data[order.pop()] for _ in range(a.batch)]
            with torch.autocast("cuda", dtype=compute_dtype(), enabled=compute_dtype() != torch.float32):
                loss = batch_loss(model, tok, batch) / a.accum
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        log.append({"step": step + 1, "loss": round(total, 4)})
        if (step + 1) % 10 == 0 or step == 0:
            print(f"step {step + 1}/{steps} loss {total:.4f} {time.time() - t0:.0f}s "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps({"args": vars(a), "examples": len(data), "log": log}, indent=1))


if __name__ == "__main__":
    main()
