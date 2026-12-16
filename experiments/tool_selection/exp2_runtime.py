"""Frozen held-out agent pilot with the published StableToolBench simulator/FAC judge.

No external inference APIs are called. ``prepare`` freezes tasks before predictions
are opened, ``bind`` attaches validation-selected retrieval results. ``run`` uses
local FP16 Transformers inference, executing the upstream MirrorAPI-Cache and
FAC prompts and parsers without importing the upstream server.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import gc
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace
import weakref
import zipfile

from experiments.tool_selection.core.corpus import _slug

REVISION = "aa4ed9f4737ad98bd706663f01d63623c3427812"
MODELS = {
    "agent": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "simulator": ("stabletoolbench/MirrorAPI-Cache", "df8f586d0f8d17bcbbaee11f1e8f9dd178a28c68"),
    "judge": ("stabletoolbench/Evaluator", "228c3bf20640ce6712c978bd9e574ae183fedef7"),
}
KS = (3, 5, 10, 20)
METHODS = ("oracle", "semantic", "hybrid")
LIMITS = {"seed": 42, "temperature": 0, "max_calls": 6,
          "agent_output_tokens_per_turn": 512, "agent_output_tokens_total": 4096,
          "context_tokens": 8192, "observation_truncation": "none",
          "simulator_output_tokens": 2048, "judge_output_tokens": 512}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def upstream_symbols(path, names):
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
        elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id in names for t in node.targets):
            selected.append(node)
    namespace = {"json": json, "re": re}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    missing = set(names) - namespace.keys()
    if missing:
        raise ValueError(f"Upstream symbols missing: {missing}")
    return namespace

def stage(args):
    from concurrent.futures import ThreadPoolExecutor
    import urllib.request
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HOME"] = str(args.raw.resolve() / "hf-home")
    from huggingface_hub import snapshot_download
    args.raw.mkdir(parents=True, exist_ok=True)

    def download(url, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as f:
            while chunk := response.read(8 * 1024 * 1024):
                f.write(chunk)
        temporary.replace(path)

    tree_path = args.raw / "upstream_tree.json"
    download(f"https://api.github.com/repos/THUNLP-MT/StableToolBench/git/trees/{REVISION}?recursive=1", tree_path)
    tree = load(tree_path)
    if tree["sha"] != REVISION:
        raise ValueError("StableToolBench revision mismatch")
    for item in tree["tree"]:
        name = item["path"]
        if item["type"] == "blob" and (name.startswith(("server/", "solvable_queries/")) or name in (
                "README.md", "requirements.txt", "run_fac_eval.sh", "toolbench/tooleval/fac_eval.py")):
            download(f"https://raw.githubusercontent.com/THUNLP-MT/StableToolBench/{REVISION}/{name}",
                     args.raw / "source" / name)

    def model(item):
        role, (repo, revision) = item
        snapshot_download(repo, revision=revision, local_dir=args.model_root / role,
                          cache_dir=args.raw / "hf-home/hub",
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"], max_workers=2)
        return role, {"repository": repo, "revision": revision}

    with ThreadPoolExecutor(max_workers=3) as pool:
        save(args.raw / "models.json", dict(pool.map(model, MODELS.items())))
    cache = args.raw / "server_cache.zip"
    if not cache.exists():
        download("https://huggingface.co/datasets/stabletoolbench/Cache/resolve/"
                 "c6aca0c1cda74d54915eccabb60984dc083fb14c/server_cache.zip", cache)
    if digest(cache) != "a3ed72052c2dc961d8e9b71860374d90ded6d475ca6f6449c78fb248cb82a5b2":
        raise ValueError("Published cache checksum mismatch")
    print("Pinned public models, cache and upstream source staged", flush=True)



def prepare(args):
    out, raw = args.output, args.raw
    if (out / "tasks.json").exists():
        raise ValueError("Frozen tasks already exist; use a distinct pilot directory")
    queries = {q["id"]: q for q in rows(args.data / "queries.jsonl")}
    known, membership = {}, Counter()
    for path in sorted((raw / "source/solvable_queries/test_instruction").glob("G[23]*.json")):
        group = path.stem.split("_")[0]
        for row in load(path):
            qid = f"{group}:{row['query_id']}"
            query = queries.get(qid)
            if query is None:
                membership["missing_prepared_id"] += 1
            elif row["query"] != query["text"]:
                membership["text_mismatch"] += 1
            else:
                membership[query["split"]] += 1
                known.setdefault(qid, []).append(path.stem)
    heldout = [q for q in queries.values() if q["split"] == "test" and q["group"] in ("G2", "G3")]
    certified = sorted((q for q in heldout if q["id"] in known), key=lambda q: q["id"])
    rest = sorted((q for q in heldout if q["id"] not in known), key=lambda q: q["id"])
    random.Random(42).shuffle(rest)
    if args.count < len(certified) or args.count > len(heldout):
        raise ValueError("Requested task count cannot preserve all certified held-out tasks")
    selected = certified + rest[:args.count - len(certified)]
    random.Random(42).shuffle(selected)
    tasks = [{**q, "known_solvable": q["id"] in known,
              "solvable_source_groups": known.get(q["id"], []),
              "oracle_capacity": {str(k): len(q["relevant"]) <= k for k in KS}}
             for q in selected]
    assert all(q["relevant"] for q in tasks)
    protocol = {
        "requested_count": args.count, "actual_count": len(tasks),
        "sampling": {"seed": 42, "split": "test", "groups": ["G2", "G3"]},
        "known_solvable_membership": dict(membership),
        "selected_strata": dict(Counter(f"{q['group']}:known_solvable={q['known_solvable']}" for q in tasks)),
        "methods": list(METHODS), "k": list(KS), "limits": LIMITS,
        "oracle": "full-gold",
        "data_sha256": {p: digest(args.data / p) for p in ("corpus.jsonl", "queries.jsonl")},
        "source_revision": REVISION, "models": {k: {"repository": v[0], "revision": v[1]} for k, v in MODELS.items()},
    }
    save(out / "tasks.json", {"protocol": protocol, "tasks": tasks})
    save(out / "preparation.json", {"tasks_sha256": digest(out / "tasks.json"),
                                   "implementation_sha256": digest(__file__), "calls_enabled": False})
    print(json.dumps({"tasks": len(tasks), "strata": protocol["selected_strata"]}), flush=True)

def amend(args):
    path = args.output / "tasks.json"
    frozen = load(path)
    before = digest(path)
    if list((args.output / "records").glob("*.judged.json")) or (args.output / "smoke.json").exists():
        raise ValueError("Protocol amendment must precede variant/proof execution")
    frozen["protocol"]["oracle"] = "full-gold"
    frozen["protocol"]["limits"] = LIMITS
    save(path, frozen)
    save(args.output / "protocol_amendment.json", {"previous_tasks_sha256": before,
         "tasks_sha256": digest(path), "task_ids_unchanged": True,
         "implementation_sha256": digest(__file__)})



def bind(args):
    frozen = load(args.output / "tasks.json")
    results = load(args.retrieval_results)
    for name, checksum in frozen["protocol"]["data_sha256"].items():
        if results["data_sha256"][name] != checksum:
            raise ValueError(f"Retrieval data mismatch: {name}")
    history = next(h for h in results["history_fractions"] if h["fraction"] == 1.0)
    wanted = {q["id"] for q in frozen["tasks"]}
    predictions, sources = {}, {}
    for method, retrieval_method in (("semantic", "bge"), ("hybrid", "hybrid")):
        item = history["methods"][retrieval_method]
        path = args.retrieval_results.parent / item["predictions"]
        sources[method] = {"sha256": digest(path), "parameters": item["parameters"]}
        predictions[method] = {}
        with gzip.open(path, "rt") as f:
            for line in f:
                row = json.loads(line)
                if row["id"] in wanted:
                    ranking = [r["id"] for r in row["ranking"]]
                    if len(ranking) < 20 or len(set(ranking)) != len(ranking):
                        raise ValueError("Incomplete or duplicate retrieval ranking")
                    predictions[method][row["id"]] = ranking
        if set(predictions[method]) != wanted:
            raise ValueError("Retrieval predictions do not cover all frozen tasks")
    save(args.output / ("proof-candidates.json" if args.proof else "candidates.json"), {
        "tasks_sha256": digest(args.output / "tasks.json"),
        "retrieval_results_sha256": digest(args.retrieval_results),
        "sources": sources, "rankings": predictions})
    endpoint_ids = {i for method in predictions.values() for ranking in method.values() for i in ranking}
    endpoint_ids.update(i for q in frozen["tasks"] for i in q["relevant"])
    catalog = {r["id"]: r for r in rows(args.data / "corpus.jsonl")}
    save(args.output / ("proof-endpoints.json" if args.proof else "endpoints.json"), {
        i: {"identity": catalog[i]["identity"], "schema": json.loads(catalog[i]["text"]),
            "function_name": tool_name(i, json.loads(catalog[i]["text"]))}
        for i in sorted(endpoint_ids)})
    print("Bound frozen candidate rankings", flush=True)


def audit(args):
    raw = args.raw
    evidence = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "source_revision": load(raw / "upstream_tree.json")["sha"],
                "env_key_presence": {k: bool(os.getenv(k)) for k in ("OPENAI_API_KEY", "OPENAI_KEY", "TOOLBENCH_KEY", "OPENAI_API_BASE", "OPENAI_BASE_URL")},
                "modules": {k: importlib.util.find_spec(k) is not None for k in ("vllm", "transformers", "openai", "accelerate", "fastapi", "slowapi")},
                "models": {}, "external_calls_permitted": False,
                "simulator": "MirrorAPI-Cache", "judge": "FAC",
                "upstream_sha256": {str(p.relative_to(raw / "source")): digest(p) for p in sorted((raw / "source").rglob("*")) if p.is_file()},
                "calls_enabled": False, "pilot_complete": False}
    for role, (repo, revision) in MODELS.items():
        p = args.model_root / role
        index = p / "model.safetensors.index.json"
        shards = sorted(set(load(index)["weight_map"].values())) if index.exists() else []
        evidence["models"][role] = {"repository": repo, "revision": revision,
                                    "complete_weights_present": bool(shards) and all((p / s).exists() for s in shards),
                                    "weight_bytes": sum(f.stat().st_size for f in p.glob("*.safetensors"))}
    cache = raw / "server_cache.zip"
    if cache.exists():
        checksum = digest(cache)
        expected = "a3ed72052c2dc961d8e9b71860374d90ded6d475ca6f6449c78fb248cb82a5b2"
        if checksum != expected:
            raise ValueError("Published cache SHA256 mismatch")
        with zipfile.ZipFile(cache) as z:
            names = z.namelist()
            evidence["published_cache"] = {"revision": "c6aca0c1cda74d54915eccabb60984dc083fb14c",
                                           "sha256": checksum, "archive_bytes": cache.stat().st_size,
                                           "entries": len(names), "response_files": sum("tool_response_cache/" in n and n.endswith(".json") for n in names),
                                           "tool_files": sum((n.startswith("tools/") or "/tools/" in n) and n.endswith(".json") for n in names)}
            if (args.output / "tasks.json").exists():
                catalog = {r["id"]: json.loads(r["text"]) for r in rows(args.data / "corpus.jsonl")}
                gold = {i for q in load(args.output / "tasks.json")["tasks"] for i in q["relevant"]}
                coverage = {}
                for endpoint in sorted(gold):
                    doc = catalog[endpoint]
                    category = doc["category_name"].replace(" ", "_").replace(",", "_").replace("/", "_").replace("__", "_")
                    tool = _slug(doc["tool_name"])
                    api = _slug(doc["api_name"], api=True)
                    name = f"tool_response_cache/{category}/{tool}_for_{category}/{api}.json"
                    coverage[endpoint] = {"lookup_path": name, "present": name in names,
                                          "cached_argument_sets": len(json.loads(z.read(name))) if name in names else 0}
                evidence["published_cache"]["gold_endpoint_coverage"] = coverage
                evidence["published_cache"]["gold_endpoints_with_cache"] = sum(c["present"] for c in coverage.values())
                evidence["published_cache"]["gold_endpoints_total"] = len(coverage)
    else:
        evidence["published_cache"] = {"present": False}
    if (args.output / "tasks.json").exists():
        evidence["tasks_sha256"] = digest(args.output / "tasks.json")
        evidence["task_protocol"] = load(args.output / "tasks.json")["protocol"]
    evidence["blockers"] = [f"missing_complete_{role}_snapshot" for role, model in evidence["models"].items()
                            if not model["complete_weights_present"]]
    if not (args.output / "candidates.json").exists():
        evidence["blockers"].append("validation_selected_candidates_not_bound")
    smoke = args.output / "smoke.json"
    if not smoke.exists() or not load(smoke)["full_stack_executed"]:
        evidence["blockers"].append("full_stack_cuda_proof_not_completed")
    evidence["calls_enabled"] = not evidence["blockers"]
    save(args.output / "readiness.json", evidence)
    print(json.dumps({"models": evidence["models"], "cache": evidence["published_cache"]}), flush=True)


class LocalModel:
    """Run a pinned local causal language model for chat generation.

    The constructor loads the ``tokenizer`` and FP16 ``model`` from a local
    checkpoint path, initially keeping the model on CPU. The class attribute
    ``_active`` weakly references the instance currently resident on GPU.
    ``activate`` moves the previous model to CPU before loading this one on GPU.
    ``generate`` renders messages and optional tools as a chat prompt, checks
    the context budget, and returns the generated text and both token counts.
    """

    _active = None

    def activate(self):
        import torch
        previous = LocalModel._active() if LocalModel._active is not None else None
        if previous is self:
            return
        if previous is not None:
            previous.model.to("cpu")
            previous.model.hf_device_map = {"": "cpu"}
        torch.cuda.empty_cache()
        self.model.to("cuda")
        self.model.hf_device_map = {"": str(next(self.model.parameters()).device)}
        LocalModel._active = weakref.ref(self)

    def __init__(self, path):
        import torch
        from experiments.tool_selection.exp2_attention import install_bounded_sdpa
        install_bounded_sdpa()
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype=torch.float16,
            attn_implementation="sdpa", device_map="cpu")
        self.model.eval()

    def generate(self, messages, max_tokens, tools=None):
        import torch
        prompt = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        count = inputs["input_ids"].shape[1]
        if count + max_tokens > LIMITS["context_tokens"]:
            raise ValueError(f"context_limit:{count}+{max_tokens}")
        self.activate()
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            result = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                         use_cache=True, pad_token_id=self.tokenizer.eos_token_id)
        tokens = result[0, count:]
        return self.tokenizer.decode(tokens, skip_special_tokens=True), count, len(tokens)


def memory_stress(agent, simulator, output):
    import torch
    from experiments.tool_selection.exp2_attention import QUERY_BLOCK

    torch.cuda.reset_peak_memory_stats()
    observations = []
    for role, model in (("agent", agent), ("simulator", simulator), ("agent", agent)):
        ids = model.tokenizer.encode("context " * 9000, add_special_tokens=False)[:7500]
        content = model.tokenizer.decode(ids)
        _, inputs, generated = model.generate([{"role": "user", "content": content}], 8)
        if inputs < 7000 or generated < 1:
            raise RuntimeError("Long-context GPU proof did not execute the requested prefill")
        observations.append({"role": role, "input_tokens": inputs, "output_tokens": generated})
    save(output / "memory-smoke.json", {
        "attention_query_block": QUERY_BLOCK,
        "observations": observations, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "source_sha256": digest(__file__),
    })


def tool_name(endpoint_id, doc):
    readable = re.sub(r"[^a-zA-Z0-9_]", "_", f"{_slug(doc['api_name'], api=True)}_for_{_slug(doc['tool_name'])}")
    return readable[:55] + "_" + endpoint_id[:8]


def function_schema(endpoint_id, doc):
    properties = {}
    type_map = {"number": "number", "integer": "integer", "boolean": "boolean", "object": "object", "array": "array"}
    for p in doc.get("required_parameters", []) + doc.get("optional_parameters", []):
        properties[p["name"]] = {"type": type_map.get(str(p.get("type", "string")).lower(), "string"),
                                   "description": p.get("description", "")}
    return {"type": "function", "function": {"name": tool_name(endpoint_id, doc),
            "description": f"{doc['tool_name']} / {doc['api_name']}: {doc.get('api_description', '')}",
            "parameters": {"type": "object", "properties": properties,
                           "required": [p["name"] for p in doc.get("required_parameters", [])]}}}


def simulator_bridge(raw, model):
    namespace = upstream_symbols(raw / "source/server/main_mirrorapi_cache.py",
                                 {"extract_attributes_json", "fake_response_function_with_trained_simulator"})
    sys.path.insert(0, str(raw / "source/server"))
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def create(**kwargs):
        text, inputs, outputs = model.generate(kwargs["messages"], kwargs["max_tokens"])
        usage["prompt_tokens"] += inputs
        usage["completion_tokens"] += outputs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    namespace.update({"CONFIG": {"temperature": 0, "model": "MirrorAPI-Cache"},
                      "OPENAI_API_BASE": "local-in-process:no-network", "OPENAI_API_KEY": "EMPTY",
                      "openai": SimpleNamespace(OpenAI=lambda **kwargs: client)})

    def call(doc, arguments):
        category = doc["category_name"].replace(" ", "_").replace(",", "_").replace("/", "_")
        category = category.replace("__", "_")
        api_doc = {"tool_description": doc.get("tool_description", ""), "api_info": [{
            "description": doc.get("api_description", ""),
            "required_parameters": doc.get("required_parameters", []),
            "optional_parameters": doc.get("optional_parameters", [])}]}
        return json.loads(namespace["fake_response_function_with_trained_simulator"](
            arguments, {"tool_name": _slug(doc["tool_name"]), "category": category}, api_doc,
            _slug(doc["api_name"], api=True)))
    return call, usage


def run_task(task, candidates, docs, agent, simulate, simulator_usage, method, k):
    start = time.monotonic()
    messages = [{"role": "system", "content": "You are a helpful assistant. Use the supplied tools to answer every part of the user request. Do not invent tool results. When finished provide your final answer."},
                {"role": "user", "content": task["text"]}]
    tools = [function_schema(i, docs[i]) for i in candidates]
    known_names = {tool_name(i, docs[i]): i for i in candidates}
    result = {"id": task["id"], "method": method, "k": k, "known_solvable": task["known_solvable"],
              "candidates": candidates, "candidate_count": len(candidates), "oracle_over_k": method == "oracle" and len(task["relevant"]) > k,
              "calls": 0, "agent_prompt_tokens": 0, "agent_completion_tokens": 0,
              "observation_truncation": "none", "context_limit_tokens": LIMITS["context_tokens"],
              "final_answer": "", "status": "running", "trajectory": []}
    previous = dict(simulator_usage)
    while True:
        remaining = LIMITS["agent_output_tokens_total"] - result["agent_completion_tokens"]
        if remaining <= 0:
            result["status"] = "token_limit"
            break
        try:
            text, inputs, outputs = agent.generate(messages, min(remaining, LIMITS["agent_output_tokens_per_turn"]), tools)
        except ValueError as e:
            if not str(e).startswith("context_limit:"):
                raise
            result["status"] = str(e)
            break
        result["agent_prompt_tokens"] += inputs
        result["agent_completion_tokens"] += outputs
        messages.append({"role": "assistant", "content": text})
        result["trajectory"].append({"role": "assistant", "content": text})
        raw_calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)
        if not raw_calls:
            if "<tool_call>" in text:
                result["status"] = "malformed_tool_call"
            else:
                result["final_answer"], result["status"] = text, "answered"
            break
        exhausted = False
        for raw_call in raw_calls:
            if result["calls"] >= LIMITS["max_calls"]:
                exhausted = True
                break
            result["calls"] += 1
            try:
                parsed = json.loads(raw_call)
                endpoint = known_names[parsed["name"]]
                arguments = parsed["arguments"]
                if not isinstance(arguments, dict):
                    raise ValueError("Arguments must be an object")
            except (ValueError, KeyError, TypeError) as e:
                observation = {"error": f"Invalid tool call: {e}", "response": ""}
            else:
                observation = simulate(docs[endpoint], arguments)
            content = json.dumps(observation, ensure_ascii=False)
            messages.append({"role": "tool", "content": content})
            result["trajectory"].append({"role": "tool", "call": raw_call, "content": content})
        if exhausted or result["calls"] >= LIMITS["max_calls"]:
            messages.append({"role": "user", "content": "Tool call limit reached. Give your final answer now without further tool calls."})
            tools = None
    result.update({"simulator_prompt_tokens": simulator_usage["prompt_tokens"] - previous["prompt_tokens"],
                   "simulator_completion_tokens": simulator_usage["completion_tokens"] - previous["completion_tokens"],
                   "seconds": time.monotonic() - start})
    return result


def run(args):
    import torch
    torch.manual_seed(42)
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    task_path = args.output / "tasks.json"
    frozen = load(task_path)
    candidate_path = args.output / ("proof-candidates.json" if args.smoke else "candidates.json")
    bound = load(candidate_path)
    provenance = {"tasks_sha256": digest(task_path), "candidates_sha256": digest(candidate_path),
                  "source_sha256": digest(__file__)}
    if bound["tasks_sha256"] != provenance["tasks_sha256"]:
        raise ValueError("Bound candidates refer to different task manifest")
    if not args.smoke and not (args.output / "smoke.json").exists():
        raise ValueError("Real full-stack proof required before the pilot")
    if not args.smoke and not load(args.output / "smoke.json")["full_stack_executed"]:
        raise ValueError("Full-stack proof failed")
    documents = {r["id"]: json.loads(r["text"]) for r in rows(args.data / "corpus.jsonl")}
    aliases = [tool_name(i, doc) for i, doc in documents.items()]
    if len(aliases) != len(set(aliases)):
        raise ValueError("Readable tool aliases collide in the full catalog")
    if digest(args.data / "corpus.jsonl") != frozen["protocol"]["data_sha256"]["corpus.jsonl"]:
        raise ValueError("Endpoint schemas changed since task selection")
    conditions = [(m, k) for m in METHODS for k in KS]
    if args.smoke:
        method, k = "oracle", 20
        tasks = [q for q in frozen["tasks"] if q["known_solvable"]][:1]
        path = args.output / "smoke-records.jsonl"
    else:
        method, k = conditions[args.condition]
        tasks = frozen["tasks"][args.shard::args.shards]
        path = args.output / f"records/{method}-k{k}-shard{args.shard}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    judged_path = path.with_suffix(".judged.json")
    if judged_path.exists() and not args.smoke:
        existing = load(judged_path)
        if any(existing[key] != value for key, value in provenance.items()):
            raise ValueError("Completed shard belongs to different frozen inputs or source")
        print("Already complete: " + str(judged_path), flush=True)
        return
    checkpoint_dir = args.output / ".checkpoints" / path.stem
    checkpoint_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    checkpoints = {q["id"]: checkpoint_dir / (q["id"].replace(":", "_") + ".json") for q in tasks}
    completed = {qid: load(p) for qid, p in checkpoints.items() if p.exists()}
    if any(any(record[key] != value for key, value in provenance.items())
           for record in completed.values()):
        raise ValueError("Task checkpoint belongs to different frozen inputs or source")
    todo = [q for q in tasks if q["id"] not in completed]
    if todo:
        agent = LocalModel(args.model_root / "agent")
        simulator = LocalModel(args.model_root / "simulator")
        if args.smoke:
            memory_stress(agent, simulator, args.output)
        simulate, usage = simulator_bridge(args.raw, simulator)
        for task in todo:
            semantic = bound["rankings"]["semantic"][task["id"]]
            if method == "oracle":
                candidates = sorted(task["relevant"])
                candidates += [i for i in semantic if i not in task["relevant"]][:max(0, k - len(candidates))]
            else:
                candidates = bound["rankings"][method][task["id"]][:k]
            record = run_task(task, candidates, documents, agent, simulate, usage, method, k)
            record.update(provenance)
            save(checkpoints[task["id"]], record)
            completed[task["id"]] = record
            print(json.dumps({"id": task["id"], "method": method, "k": k, "status": record["status"], "calls": record["calls"]}), flush=True)
        del simulate, agent, simulator
        gc.collect(); torch.cuda.empty_cache()
    judge = None
    published_fields = (
        "id", "method", "k", "known_solvable", "candidates", "candidate_count", "oracle_over_k",
        "status", "observation_truncation", "context_limit_tokens", "calls",
        "agent_prompt_tokens", "agent_completion_tokens", "simulator_prompt_tokens",
        "simulator_completion_tokens", "judge_prompt_tokens", "judge_completion_tokens",
        "seconds", "tasks_sha256", "candidates_sha256", "fac_success",
    )
    judged = []
    for task in tasks:
        record = completed[task["id"]]
        if "fac_success" not in record:
            final = record["final_answer"]
            if final:
                if judge is None:
                    judge = LocalModel(args.model_root / "judge")
                    official = upstream_symbols(args.raw / "source/toolbench/tooleval/fac_eval.py",
                                                {"PROMPT", "get_response"})
                prompt = official["PROMPT"].format(query=task["text"], answer=final)
                text, inputs, outputs = judge.generate([{"role": "user", "content": prompt}],
                                                       LIMITS["judge_output_tokens"])
                success = official["get_response"](text)
            else:
                text, inputs, outputs, success = "Answer Status: \nUnsolved\nReason: No final answer", 0, 0, 0
            record.update(fac_success=success, fac_judgment=text,
                          judge_prompt_tokens=inputs, judge_completion_tokens=outputs)
            save(checkpoints[task["id"]], record)
        judged.append({key: record[key] for key in published_fields})
    save(judged_path, {**provenance, "versions": {"torch": torch.__version__}, "records": judged})
    if args.smoke:
        executed = bool(judged and judged[0]["calls"] > 0 and judged[0].get("simulator_completion_tokens", 0) > 0
                        and judged[0].get("judge_completion_tokens", 0) > 0)
        save(args.output / "smoke.json", {"full_stack_executed": executed,
                                           "artifact": judged_path.name, "pilot_complete": False})
        if not executed:
            raise RuntimeError("Proof did not exercise agent, real MirrorAPI generation, and official FAC judge")
    print("Saved " + str(judged_path), flush=True)


def summarize(args):
    import numpy as np
    frozen = load(args.output / "tasks.json")
    expected = {q["id"] for q in frozen["tasks"]}
    conditions = {}
    for method in METHODS:
        for k in KS:
            items = [r for p in sorted((args.output / "records").glob(f"{method}-k{k}-shard*.judged.json")) for r in load(p)["records"]]
            ids = [r["id"] for r in items]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate shard task records")
            conditions[method, k] = {r["id"]: r for r in items}
    summary = {"pilot_complete": all(set(c) == expected for c in conditions.values()),
               "expected_tasks": len(expected), "conditions": {}, "paired": {},
               "metric": "FAC"}
    for (method, k), records in conditions.items():
        applicable = [r for r in records.values() if r["fac_success"] is not None]
        report = {"tasks_received": len(records), "missing": sorted(expected - records.keys()),
                  "oracle_over_k": sum(r.get("oracle_over_k", False) for r in records.values()),
                  "fac_success_received": sum(r["fac_success"] for r in applicable) / len(applicable) if applicable else None,
                  "fac_success_all_tasks": sum(r["fac_success"] for r in applicable) / len(expected) if len(applicable) == len(expected) else None,
                  "totals": {key: sum(r.get(key, 0) for r in records.values()) for key in (
                      "calls", "agent_prompt_tokens", "agent_completion_tokens", "simulator_prompt_tokens", "simulator_completion_tokens", "judge_prompt_tokens", "judge_completion_tokens")},
                  "strata": {}}
        if applicable:
            values = np.array([r["fac_success"] for r in applicable])
            rng = np.random.default_rng(42)
            estimates = values[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
            report["fac_success_applicable_ci95"] = np.quantile(estimates, [.025, .975]).tolist()
        for certified in (False, True):
            subset = [r for r in applicable if r["known_solvable"] == certified]
            report["strata"][str(certified)] = {"tasks": len(subset), "fac_success": sum(r["fac_success"] for r in subset) / len(subset) if subset else None}
        over_k = [r for r in applicable if r.get("oracle_over_k", False)]
        report["oracle_over_k_stratum"] = {"tasks": len(over_k), "fac_success": sum(r["fac_success"] for r in over_k) / len(over_k) if over_k else None}
        summary["conditions"][f"{method}@{k}"] = report
    for k in KS:
        for left, right in (("hybrid", "semantic"), ("oracle", "semantic"), ("oracle", "hybrid")):
            a, b = conditions[left, k], conditions[right, k]
            if set(a) != expected or set(b) != expected:
                continue
            common = sorted(i for i in expected if a[i]["fac_success"] is not None and b[i]["fac_success"] is not None)
            if not common:
                continue
            comparison = {"tasks": len(common), "capacity_excluded": len(expected) - len(common), "metrics": {}}
            for metric, keys in (("fac_success", ("fac_success",)), ("calls", ("calls",)),
                                 ("agent_tokens", ("agent_prompt_tokens", "agent_completion_tokens")),
                                 ("simulator_tokens", ("simulator_prompt_tokens", "simulator_completion_tokens"))):
                diff = np.array([sum(a[i].get(key, 0) - b[i].get(key, 0) for key in keys) for i in common])
                rng = np.random.default_rng(42)
                estimates = diff[rng.integers(len(diff), size=(1000, len(diff)))].mean(axis=1)
                comparison["metrics"][metric] = {"difference": float(diff.mean()),
                                                   "ci95": np.quantile(estimates, [.025, .975]).tolist(),
                                                   "resamples": 1000}
            summary["paired"][f"{left}-{right}@{k}"] = comparison
    save(args.output / "summary.json", summary)
    print(json.dumps({"pilot_complete": summary["pilot_complete"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("stage", "prepare", "amend", "bind", "audit", "run", "summarize"))
    parser.add_argument("--data", type=Path, default=Path("data/tool_selection/prepared/toolbench"))
    parser.add_argument("--raw", type=Path, default=Path("data/tool_selection/raw/stabletoolbench"))
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("output/tool_selection/reproduction/agent_pilot"))
    parser.add_argument("--threads", type=int, help="Set PyTorch CPU threads instead of its environment default")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--retrieval-results", type=Path)
    parser.add_argument("--condition", type=int, choices=range(12), default=0)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=10)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--proof", action="store_true", help="Bind readiness-proof rankings separately; never pilot results")
    args = parser.parse_args()
    if args.model_root is None:
        args.model_root = Path(os.getenv("CFTS_AGENT_MODEL_ROOT") or args.raw / "models")
    if args.threads is not None and args.threads < 1:
        parser.error("threads must be positive")
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("shard must satisfy 0 <= shard < shards")
    globals()[args.action](args)


if __name__ == "__main__":
    main()
