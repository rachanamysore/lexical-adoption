from pathlib import Path
from collections import Counter, defaultdict
import json
import hashlib
import os
import re
import gc
import time

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]

REPO = Path(
    os.environ.get(
        "SOURCE_REPO",
        str(Path.home() / "lexical-adoption")
    )
).resolve()

DATA = ROOT / "data"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

RESULTS.mkdir(exist_ok=True)
PROTOCOLS.mkdir(exist_ok=True)

MANIFEST = (
    PROTOCOLS / "matched_comparison_manifest.json"
)

manifest = json.loads(MANIFEST.read_text())

MODEL = manifest["base_model"]

CONDITIONS = manifest["conditions"]

PILOT_WORDS = {
    "pircabard",
    "terbormia"
}

started = time.time()

def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def read_jsonl(name):

    return [
        json.loads(line)
        for line in (DATA / name).read_text().splitlines()
        if line.strip()
    ]

def adopted(response, word):

    return bool(re.search(
        r"\b" + re.escape(word) + r"\b",
        response,
        flags=re.IGNORECASE
    ))

def make_prompt(tokenizer, job, icl=False):

    messages = []

    if icl:

        for demo in job["demonstrations"]:

            messages.extend([
                {
                    "role": "user",
                    "content": demo["user"]
                },
                {
                    "role": "assistant",
                    "content": demo["assistant"]
                }
            ])

    messages.append({
        "role": "user",
        "content": job["prompt"]
    })

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

sampler = make_sampler(temp=0)

def run_generation(model, tokenizer, job, icl=False):

    prompt = make_prompt(
        tokenizer,
        job,
        icl=icl
    )

    token_count = len(
        tokenizer.encode(
            prompt,
            add_special_tokens=False
        )
    )

    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=100,
        sampler=sampler,
        verbose=False
    )

    assert isinstance(response, str)

    return {
        "comparison_prompt_id": (
            job["comparison_prompt_id"]
        ),
        "word": job["word"],
        "meaning": job["meaning"],
        "context": job["context"],
        "model_condition": (
            job["model_condition"]
        ),
        "prompt": job["prompt"],
        "method": (
            "ICL"
            if icl
            else (
                "BASE"
                if job["model_condition"] == "BASE"
                else "LoRA"
            )
        ),
        "demonstration_count": (
            job.get("demonstration_count", 0)
            if icl else 0
        ),
        "input_tokens": token_count,
        "prompt_sha256": hashlib.sha256(
            prompt.encode()
        ).hexdigest(),
        "response": response,
        "adopted": adopted(
            response,
            job["word"]
        ),
        "decoding": "greedy",
        "temperature": 0,
        "max_tokens": 100
    }

print("=" * 75)
print("STEP 167 — MATCHED INFERENCE PILOT")
print("=" * 75)

print("\nDATASET CHECKSUM VERIFICATION")

for name, digest in manifest[
    "output_checksums"
].items():

    assert sha256(DATA / name) == digest, name

    print(name, "| PASSED")

icl_jobs = read_jsonl(
    "matched_icl_jobs.jsonl"
)

lora_jobs = read_jsonl(
    "matched_new_lora_jobs.jsonl"
)

existing = read_jsonl(
    "existing_shipping_responses.jsonl"
)

assert len(icl_jobs) == 720
assert len(lora_jobs) == 450
assert len(existing) == 450

pilot_icl = [
    r for r in icl_jobs
    if r["word"] in PILOT_WORDS
]

pilot_new = [
    r for r in lora_jobs
    if r["word"] in PILOT_WORDS
]

pilot_existing = [
    r for r in existing
    if r["word"] in PILOT_WORDS
]

assert len(pilot_icl) == 16
assert len(pilot_new) == 10
assert len(pilot_existing) == 10

records = []
reproduction = []
token_lengths = defaultdict(list)
adapter_checksums = {}

for condition in ["BASE"] + CONDITIONS:

    print("\n" + "-" * 75)
    print("LOADING:", condition)

    if condition == "BASE":

        model, tokenizer = load(MODEL)

        print("\nVALIDATING ALL ICL PROMPT LENGTHS")

        for job in icl_jobs:

            prompt = make_prompt(
                tokenizer,
                job,
                icl=True
            )

            token_count = len(
                tokenizer.encode(
                    prompt,
                    add_special_tokens=False
                )
            )

            token_lengths[
                job["model_condition"]
            ].append(token_count)

            assert token_count + 100 <= 2048, (
                job["job_id"],
                token_count,
                "Prompt exceeds pilot token budget"
            )

        for name, lengths in token_lengths.items():

            print(
                name,
                "| minimum:", min(lengths),
                "| maximum:", max(lengths),
                "| mean:", round(
                    sum(lengths) / len(lengths), 2
                )
            )

        assert sum(
            len(v) for v in token_lengths.values()
        ) == 720

        print("Prompt length checks: 720/720")

    else:

        adapter = (
            REPO / "adapters_v3" / condition
        )

        assert adapter.exists(), adapter

        config = adapter / "adapter_config.json"
        weights = adapter / "adapters.safetensors"

        assert config.exists(), config
        assert weights.exists(), weights

        adapter_checksums[condition] = {
            "configuration_sha256": sha256(config),
            "weights_sha256": sha256(weights)
        }

        model, tokenizer = load(
            MODEL,
            adapter_path=str(adapter)
        )

    print("\nORIGINAL SHIPPING RESPONSE REPRODUCTION")

    for row in pilot_existing:

        if row["model_condition"] != condition:
            continue

        result = run_generation(
            model,
            tokenizer,
            row
        )

        exact = (
            result["response"] == row["response"]
        )

        adoption_match = (
            result["adopted"] == bool(row["adopted"])
        )

        reproduction.append({
            **result,
            "original_response": row["response"],
            "exact_response_match": exact,
            "adoption_match": adoption_match
        })

        print(
            row["word"],
            "| exact match:", exact,
            "| adoption match:", adoption_match
        )

        if not exact:

            print("EXPECTED:", repr(row["response"]))
            print("OBSERVED:", repr(result["response"]))

    print("\nNEW COMMUNITY-CONTEXT GENERATION")

    for job in pilot_new:

        if job["model_condition"] != condition:
            continue

        result = run_generation(
            model,
            tokenizer,
            job
        )

        records.append(result)

        print(
            result["word"],
            "| adopted:", result["adopted"],
            "| response:", result["response"]
        )

    if condition == "BASE":

        print("\nICL EXPOSURE PILOT")

        for job in pilot_icl:

            result = run_generation(
                model,
                tokenizer,
                job,
                icl=True
            )

            records.append(result)

            print(
                result["model_condition"],
                "|", result["word"],
                "|", result["context"],
                "| demos:",
                result["demonstration_count"],
                "| adopted:",
                result["adopted"]
            )

            print(
                "Response:",
                result["response"]
            )

    del model, tokenizer
    gc.collect()

    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

assert len(records) == 26
assert len(reproduction) == 10

exact_count = sum(
    r["exact_response_match"]
    for r in reproduction
)

adoption_count = sum(
    r["adoption_match"]
    for r in reproduction
)

pilot_path = (
    RESULTS / "matched_inference_pilot.jsonl"
)

reproduction_path = (
    RESULTS / "matched_pilot_reproduction.jsonl"
)

for path, rows in [
    (pilot_path, records),
    (reproduction_path, reproduction)
]:

    with path.open("w", encoding="utf-8") as f:

        for row in rows:

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False
                ) + "\n"
            )

audit = {
    "step": 167,
    "model": MODEL,
    "pilot_words": sorted(PILOT_WORDS),
    "prompt_length_checks": 720,
    "token_length_summary": {
        k: {
            "minimum": min(v),
            "maximum": max(v),
            "mean": sum(v) / len(v)
        }
        for k, v in token_lengths.items()
    },
    "icl_generations": 16,
    "new_lora_generations": 8,
    "new_base_generations": 2,
    "reproduction_checks": 10,
    "exact_response_matches": exact_count,
    "adoption_matches": adoption_count,
    "adapter_checksums": adapter_checksums,
    "output_checksums": {
        pilot_path.name: sha256(pilot_path),
        reproduction_path.name: sha256(
            reproduction_path
        )
    },
    "dataset_manifest_sha256": sha256(MANIFEST),
    "new_training_performed": False,
    "runtime_seconds": round(
        time.time() - started, 2
    ),
    "status": (
        "pilot_passed"
        if exact_count == 10 and adoption_count == 10
        else "reproduction_review_required"
    )
}

audit_path = (
    PROTOCOLS / "matched_inference_pilot_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 75)
print("FINAL PILOT VALIDATION")
print("=" * 75)

print("Dataset checksums: PASSED")
print("Model conditions loaded: 5")
print("ICL prompt lengths validated: 720/720")
print("ICL pilot generations: 16/16")
print("New LoRA/BASE generations: 10/10")
print("Original response matches:", exact_count, "/ 10")
print("Original adoption matches:", adoption_count, "/ 10")

print(
    "Pilot method distribution:",
    dict(Counter(
        r["method"] for r in records
    ))
)

print("Adapter fingerprints saved: 4")
print("New training performed: False")
print("Git commit performed: False")
print("Git push performed: False")
print("Runtime seconds:", audit["runtime_seconds"])
print("Audit:", audit_path)

if exact_count != 10 or adoption_count != 10:

    raise SystemExit(
        "STEP 167 REQUIRES REPRODUCTION REVIEW"
    )

print("\nSTEP 167 COMPLETE")
