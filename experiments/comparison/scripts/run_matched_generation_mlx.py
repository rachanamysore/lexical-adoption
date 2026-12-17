from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import re
import os
import time
import gc

import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get(
    "SOURCE_REPO",
    str(Path.home() / "lexical-adoption")
))

DATA = ROOT / "data"
RESULTS = ROOT / "results"
PROTOCOLS = ROOT / "protocols"

started = time.time()

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()

def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(
                row, ensure_ascii=False
            ) + "\n")

def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

def adopted(response, word):
    return bool(re.search(
        r"\b" + re.escape(word) + r"\b",
        response,
        flags=re.IGNORECASE
    ))

def key(row):
    return (
        row["method"],
        row["model_condition"],
        row["comparison_prompt_id"]
    )

manifest_path = (
    PROTOCOLS / "matched_comparison_manifest.json"
)

pilot_audit_path = (
    PROTOCOLS / "matched_inference_pilot_audit.json"
)

manifest = json.loads(manifest_path.read_text())
pilot_audit = json.loads(pilot_audit_path.read_text())

MODEL = manifest["base_model"]
CONDITIONS = manifest["conditions"]

print("=" * 75)
print("STEP 168 — FULL MATCHED GENERATION")
print("=" * 75)

assert pilot_audit["status"] == "pilot_passed"

assert pilot_audit[
    "dataset_manifest_sha256"
] == sha256(manifest_path)

for name, expected in manifest["output_checksums"].items():
    assert sha256(DATA / name) == expected, name

print("Dataset checksums: PASSED")

for name, expected in pilot_audit["output_checksums"].items():
    assert sha256(RESULTS / name) == expected, name

print("Pilot checksums: PASSED")

for condition in CONDITIONS:

    adapter = REPO / "adapters_v3" / condition

    fingerprints = pilot_audit[
        "adapter_checksums"
    ][condition]

    assert sha256(
        adapter / "adapter_config.json"
    ) == fingerprints["configuration_sha256"]

    assert sha256(
        adapter / "adapters.safetensors"
    ) == fingerprints["weights_sha256"]

print("Adapter checksums: 4/4 PASSED")

icl = read_jsonl(DATA / "matched_icl_jobs.jsonl")

lora = read_jsonl(DATA / "matched_new_lora_jobs.jsonl")

existing = read_jsonl(
    DATA / "existing_shipping_responses.jsonl"
)

pilot = read_jsonl(
    RESULTS / "matched_inference_pilot.jsonl"
)

assert len(icl) == 720
assert len(lora) == 450
assert len(existing) == 450
assert len(pilot) == 26

jobs = icl + lora

job_lookup = {key(r): r for r in jobs}
assert len(job_lookup) == 1170

pilot_lookup = {key(r): r for r in pilot}
assert len(pilot_lookup) == 26

protocol_fingerprint = digest({
    "manifest": sha256(manifest_path),
    "pilot_audit": sha256(pilot_audit_path),
    "script": sha256(Path(__file__))
})

checkpoint = RESULTS / "matched_generation_checkpoint.jsonl"

completed = {}

if checkpoint.exists():

    for row in read_jsonl(checkpoint):

        k = key(row)

        assert k in job_lookup
        assert k not in completed

        assert row["job_sha256"] == digest(job_lookup[k])
        assert row["protocol_fingerprint"] == protocol_fingerprint
        assert row["adopted"] == adopted(
            row["response"], row["word"]
        )

        completed[k] = row

print("Previously completed:", len(completed))
print("Remaining generations:", 1170 - len(completed))

sampler = make_sampler(temp=0)

def generate_response(model, tokenizer, job):

    messages = []

    if job["method"] == "ICL":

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

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    tokens = len(tokenizer.encode(
        prompt,
        add_special_tokens=False
    ))

    assert tokens + 100 <= 2048

    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=100,
        sampler=sampler,
        verbose=False
    )

    assert isinstance(response, str)

    record = {
        k: v for k, v in job.items()
        if k != "demonstrations"
    }

    record.update({
        "run_id": job["method"] + "::" + job["job_id"],
        "job_sha256": digest(job),
        "protocol_fingerprint": protocol_fingerprint,
        "input_tokens": tokens,
        "prompt_sha256": hashlib.sha256(
            prompt.encode()
        ).hexdigest(),
        "response": response,
        "adopted": adopted(response, job["word"]),
        "semantic_label": None,
        "decoding": "greedy",
        "temperature": 0,
        "max_tokens": 100,
        "comparison_source": "new_matched_generation"
    })

    prior = pilot_lookup.get(key(record))

    if prior:

        assert record["response"] == prior["response"]
        assert record["prompt_sha256"] == prior["prompt_sha256"]
        assert record["adopted"] == prior["adopted"]

    return record

for condition in ["BASE"] + CONDITIONS:

    if condition == "BASE":

        subset = icl + [
            r for r in lora
            if r["model_condition"] == "BASE"
        ]

    else:

        subset = [
            r for r in lora
            if r["model_condition"] == condition
        ]

    pending = [
        r for r in subset
        if key(r) not in completed
    ]

    print("\n" + "-" * 75)
    print("MODEL:", condition)
    print("Pending:", len(pending))

    if not pending:
        continue

    if condition == "BASE":

        model, tokenizer = load(MODEL)

    else:

        model, tokenizer = load(
            MODEL,
            adapter_path=str(
                REPO / "adapters_v3" / condition
            )
        )

    with checkpoint.open("a", encoding="utf-8") as f:

        for i, job in enumerate(pending, 1):

            row = generate_response(
                model, tokenizer, job
            )

            f.write(json.dumps(
                row, ensure_ascii=False
            ) + "\n")

            f.flush()
            os.fsync(f.fileno())

            completed[key(job)] = row

            if i % 20 == 0 or i == len(pending):

                print(
                    f"Progress: {i}/{len(pending)} | "
                    f"Overall: {len(completed)}/1170",
                    flush=True
                )

    del model, tokenizer
    gc.collect()

    if hasattr(mx, "clear_cache"):
        mx.clear_cache()

assert len(completed) == 1170

generated = [
    completed[key(job)]
    for job in jobs
]

for row in pilot:

    result = completed[key(row)]

    assert result["response"] == row["response"]
    assert result["prompt_sha256"] == row["prompt_sha256"]

print("\nPilot reproduction: 26/26 PASSED")

reused = []

for row in existing:

    record = dict(row)

    record["method"] = (
        "BASE"
        if row["model_condition"] == "BASE"
        else "LoRA"
    )

    record["analysis_role"] = "primary"

    record["semantic_label"] = None

    record["comparison_source"] = (
        "frozen_original_lora_generation"
    )

    record["run_id"] = (
        "historical::"
        + row["model_condition"]
        + "::"
        + row["comparison_prompt_id"]
    )

    assert record["adopted"] == adopted(
        record["response"],
        record["word"]
    )

    reused.append(record)

merged = reused + generated

assert len(merged) == 1620

assert len({
    key(row) for row in merged
}) == 1620

assert len({
    row["word"] for row in merged
}) == 90

assert Counter(
    row["method"] for row in merged
) == {
    "BASE": 180,
    "LoRA": 720,
    "ICL": 720
}

print("\n" + "=" * 75)
print("MATCHED BEHAVIORAL RESULTS")
print("=" * 75)

overall = []
by_context = []

for method in ["BASE", "LoRA", "ICL"]:

    conditions = (
        ["BASE"]
        if method == "BASE"
        else CONDITIONS
    )

    for condition in conditions:

        for context in [
            "all",
            "shipping",
            "community events"
        ]:

            subset = [
                r for r in merged
                if r["method"] == method
                and r["model_condition"] == condition
                and (
                    context == "all"
                    or r["context"] == context
                )
            ]

            n = len(subset)

            assert n == (
                180 if context == "all" else 90
            )

            assert len({
                r["word"] for r in subset
            }) == 90

            adoptions = sum(
                r["adopted"] for r in subset
            )

            result = {
                "method": method,
                "model_condition": condition,
                "context": context,
                "responses": n,
                "unique_words": 90,
                "lexical_adoptions": adoptions,
                "lexical_adoption_rate": adoptions / n,
                "lexical_adoption_pct": 100 * adoptions / n
            }

            if context == "all":
                overall.append(result)
            else:
                by_context.append(result)

            print(
                f"{method:5s} | "
                f"{condition:20s} | "
                f"{context:17s} | "
                f"{adoptions}/{n} | "
                f"{100 * adoptions / n:.2f}%"
            )

assert len(overall) == 9
assert len(by_context) == 18

generated_path = (
    RESULTS / "matched_new_generation_scores.jsonl"
)

merged_path = (
    RESULTS / "matched_behavioral_scores.jsonl"
)

overall_path = (
    RESULTS / "matched_behavioral_summary.csv"
)

context_path = (
    RESULTS / "matched_behavioral_by_context.csv"
)

write_jsonl(generated_path, generated)
write_jsonl(merged_path, merged)
write_csv(overall_path, overall)
write_csv(context_path, by_context)

outputs = [
    generated_path,
    merged_path,
    overall_path,
    context_path
]

audit = {
    "step": 168,
    "model": MODEL,
    "dataset_manifest_sha256": sha256(manifest_path),
    "pilot_audit_sha256": sha256(pilot_audit_path),
    "protocol_fingerprint": protocol_fingerprint,
    "unique_words": 90,
    "evaluation_prompts": 180,
    "new_generations": 1170,
    "reused_original_responses": 450,
    "complete_behavioral_records": 1620,
    "pilot_response_matches": 26,
    "duplicate_outcomes": 0,
    "overall_summaries": 9,
    "context_summaries": 18,
    "checkpoint_sha256": sha256(checkpoint),
    "output_checksums": {
        path.name: sha256(path)
        for path in outputs
    },
    "semantic_adjudication_performed": False,
    "statistical_tests_performed": False,
    "new_training_performed": False,
    "runtime_seconds": round(
        time.time() - started, 2
    ),
    "status": "matched_behavioral_generation_complete"
}

audit_path = (
    PROTOCOLS / "matched_behavioral_generation_audit.json"
)

audit_path.write_text(
    json.dumps(audit, indent=2) + "\n"
)

print("\n" + "=" * 75)
print("FINAL VALIDATION")
print("=" * 75)

print("Dataset checksums: PASSED")
print("Adapter fingerprints: 4/4 PASSED")
print("Pilot reproduction: 26/26")
print("New ICL generations: 720")
print("New LoRA/BASE generations: 450")
print("Original responses reused: 450")
print("Total matched records: 1620")
print("Unique invented words: 90")
print("Duplicate outcomes: 0")
print("New training performed: False")
print("Git commit performed: False")
print("Git push performed: False")
print("Runtime seconds:", audit["runtime_seconds"])
print("Results:", RESULTS)
print("Audit:", audit_path)
print("\nSTEP 168 COMPLETE")
