"""Новый запуск Inkling 2 Mini через Tinker. Для точного повтора используйте run.py без флагов."""

import asyncio
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import tinker
from tml_renderers import chat, renderers

from price_parser import extract_candidates

root = Path(__file__).resolve().parent
prompts = {p.stem: p.read_text().strip() for p in (root / "prompts").glob("*.txt")}
model = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
renderer = renderers.Inkling2(effort=0.0)
system = prompts["services"]


def rows(split):
    with open(
        root.parent / "data" / (split + ".csv"), encoding="utf8", newline=""
    ) as f:
        return [r for r in csv.DictReader(f) if r["vertical"] == "Services"]


def msgs(r, train=False):
    d = [
        {"Продавец" if m["side"] else "Покупатель": m["text"]}
        for m in json.loads(r["payload"])
    ]
    a = [
        dict(role="system", content=system),
        dict(role="user", content="Services\n" + json.dumps(d, ensure_ascii=False)),
    ]
    if train:
        a.append(dict(role="assistant", content=r["target"]))
    return chat.OpenAIMessage.from_openai_chat_dicts(a)


def datum(r):
    (ex,) = renderer.render_for_sft(msgs(r, True))
    t = [int(i) for s in ex.input_token_spans for i in s.span.tokens]
    w = list(ex.per_token_loss_weight_unshifted)
    assert len(t) == len(w) and sum(w) > 0
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(t[:-1]),
        loss_fn_inputs={"target_tokens": t[1:], "weights": w[1:]},
    )


def training(out):
    train = rows("train")
    cnt = Counter(r["chat_id"] for r in train)
    hard = []
    easy = []
    pos = []
    for r in train:
        if cnt[r["chat_id"]] > 1:
            continue
        buyer = [m["text"] for m in json.loads(r["payload"]) if not m["side"]]
        text = "\n".join(buyer)
        if r["target"] != "NONE":
            if any(r["target"] in m for m in buyer):
                pos.append(r)
        elif re.search(
            r"бюджет|выкуп|продам|отдам|\d\s*(руб|₽|тыс|т\b|к\b|р\b)|\bза\s*\d|\d{3,}|^\s*\d+[? ]*$",
            text,
            re.IGNORECASE | re.MULTILINE,
        ):
            hard.append(r)
        else:
            easy.append(r)
    rng = random.Random(42)
    subset = pos + hard + rng.sample(easy, min(300, len(easy)))
    rng.shuffle(subset)
    print("subset", len(pos), len(hard), len(subset), flush=True)
    (out / "train_ids.json").write_text(json.dumps([r["chat_id"] for r in subset]))
    return subset


async def train(tr, out):
    data = training(out)
    (out / "prompt.txt").write_text(system)
    for i in range(0, len(data), 32):
        batch = [datum(r) for r in data[i : i + 32]]
        lr = 0.00054 * min(1, (i // 32 + 1) / 4) * (1 - 0.8 * i / len(data))
        fw = tr.forward_backward(batch, "cross_entropy")
        opt = tr.optim_step(tinker.AdamParams(learning_rate=lr))
        await fw
        await opt
        print("trained", i + len(batch), flush=True)
    saved = await tr.save_weights_for_sampler(name="services-r16-seed-42")
    (out / "model_path.txt").write_text(saved.path)
    return saved.path


async def ask(client, instruction, content, attempts=5):
    messages = chat.OpenAIMessage.from_openai_chat_dicts(
        [dict(role="system", content=instruction), dict(role="user", content=content)]
    )
    spans, parser = renderer.render_for_completion(messages)
    prompt = tinker.types.ModelInput.from_ints(
        [int(t) for span in spans for t in span.span.tokens]
    )
    for seed in range(42, 42 + attempts):
        params = tinker.types.SamplingParams(
            max_tokens=4096 if seed == 42 else 16384,
            temperature=1.0,
            seed=seed,
            stop=renderer.stop(),
        )
        seq = (
            await client.sample(prompt=prompt, num_samples=1, sampling_params=params)
        ).sequences[0]
        if seq.stop_reason == "length":
            continue
        tokens = list(seq.tokens)
        if tokens[-1:] != renderer.stop():
            tokens.extend(renderer.stop())
        try:
            response = chat.OpenAIMessage.to_openai_chat_dicts(
                chat.OpenAIMessage.from_messages(parser.parse_tokens(tokens).messages)
            )
            text = response[-1]["content"].strip()
            if text:
                return text
        except (ValueError, IndexError, AttributeError):
            continue
    raise ValueError("Нет полного ответа")


async def predict(rows, split, out):
    log = out / (split + ".jsonl")
    results = (
        {x["chat_id"]: x for x in map(json.loads, log.read_text().splitlines())}
        if log.exists()
        else {}
    )
    if results.keys() == rows.keys():
        return results
    service = tinker.ServiceClient()
    client = await service.create_sampling_client(base_model=model)
    path = out / "model_path.txt"
    if not path.exists():
        tr = await service.create_lora_training_client(
            base_model=model, rank=16, seed=42
        )
        await train(tr, out)
    adapter = await service.create_sampling_client(model_path=path.read_text().strip())

    async def process(k, r):
        g = r["vertical"]
        dialogue = [
            {"Продавец" if m["side"] else "Покупатель": m["text"]}
            for m in json.loads(r["payload"])
        ]
        text = g + "\n" + json.dumps(dialogue, ensure_ascii=False)
        base = await ask(client, prompts["base"], text)
        v = dict(chat_id=k, base=base, special="", roles="", choice="", lora="")
        candidates = list(dict.fromkeys(extract_candidates(r["payload"])))
        if g in ("Goods", "Transport") and (candidates or base != "NONE"):
            query = text + "\nВарианты: " + json.dumps(candidates, ensure_ascii=False)
            try:
                price = await asyncio.wait_for(ask(client, prompts[g], query, 1), 100)
                if len(price) <= 100:
                    v["special"] = price
            except (TimeoutError, ValueError):
                print(k, "использован базовый ответ")
        if g == "Services":
            opts = {f"C{i}": x for i, x in enumerate(candidates, 1)}

            async def choose(prompt, context):
                if not opts:
                    return "NONE"
                raw = await ask(
                    client,
                    prompts[prompt],
                    context + "\nВарианты: " + json.dumps(opts, ensure_ascii=False),
                )
                return opts.get(raw, raw if raw in candidates else "NONE")

            v["roles"] = "NONE"
            if base != "NONE" and opts:
                roles = await ask(client, prompts["roles"], text)
                v["roles"] = await choose("choice", text + "\nРазбор ролей: " + roles)
            v["choice"] = await choose("direct", text)
            if v["choice"] != v["roles"]:
                v["lora"] = await ask(adapter, system, text)
        with log.open("a", encoding="utf8") as f:
            print(json.dumps(v, ensure_ascii=False), file=f)
        results[k] = v
        if len(results) % 100 == 0:
            print(split, len(results), flush=True)

    pending = [k for k in rows if k not in results]

    async def worker():
        while pending:
            k = pending.pop()
            await process(k, rows[k])

    await asyncio.gather(*(worker() for _ in range(32)))
    return results
