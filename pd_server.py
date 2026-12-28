"""Single-host 1P1D HTTP service; see --help for configurable policy parameters."""
import argparse
import json
import math
import os
import time
import uuid
from contextlib import asynccontextmanager, aclosing
from dataclasses import fields
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

from pd.config import COST_POLICIES, KERNEL_FLAGS, PDConfig, PREFILL_POLICIES
from pd.runtime import PDRuntime
from serve import Detokenizer


def create_app(cfg, trace_path=None, runtime_factory=PDRuntime):
    tokenizer = AutoTokenizer.from_pretrained(cfg.model)
    holder = {}

    @asynccontextmanager
    async def lifespan(app):
        runtime = runtime_factory(cfg, trace_path)
        holder["runtime"] = runtime
        try:
            yield
        finally:
            runtime.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        runtime = holder["runtime"]
        return JSONResponse({"status": "error" if runtime.fatal else "ok"},
                            status_code=503 if runtime.fatal else 200)

    @app.get("/metrics")
    async def metrics():
        r = holder["runtime"]
        active = getattr(r, "config", cfg)
        return {"workers": r.metrics, "inflight_requests": len(r.streams), "transport": cfg.transport,
                "variant": getattr(active, "variant", "V1"),
                "overlap_schedule": getattr(active, "overlap_schedule", 0),
                "history_batch_pages": getattr(active, "history_batch_pages", 1),
                "directory": r.directory.stats() if getattr(r, "directory", None) else None}

    if getattr(cfg, "experiment_reset", 0) and cfg.variant != "V1":
        @app.post("/v2/reset")
        async def reset(request: Request):
            if not request.client or request.client.host not in ("127.0.0.1", "::1"):
                return JSONResponse({"error": "loopback only"}, status_code=403)
            try:
                return await holder["runtime"].reset_experiment(await request.json())
            except (ValueError, TypeError, RuntimeError) as exc:
                return JSONResponse({"error": str(exc)}, status_code=409)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": cfg.model, "object": "model"}]}

    async def respond(request, chat):
        handler_start = time.monotonic()
        try:
            body = await request.json()
            metadata = {}
            if getattr(cfg, "variant", "V1") != "V1":
                metadata = dict(session=str(body.get("x_session_id", "")),
                                turn=int(body.get("x_turn", 0)),
                                client_id=str(body.get("x_request_id", "")))
            if chat:
                prompt = tokenizer.apply_chat_template(body["messages"], tokenize=False,
                    add_generation_prompt=True, **body.get("chat_template_kwargs", {}))
                ids = tokenizer.encode(prompt)
            else:
                prompt = body["prompt"]
                if isinstance(prompt, str):
                    ids = tokenizer.encode(prompt)
                elif isinstance(prompt, list):
                    # Some tokenizers cross the Python/Rust boundary for len().
                    # Do it once per request, not once per ID on the HTTP loop.
                    vocab_size = len(tokenizer)
                    if not all(type(t) is int and 0 <= t < vocab_size for t in prompt):
                        raise ValueError("prompt must be text or token IDs")
                    ids = prompt
                else:
                    raise ValueError("prompt must be text or token IDs")
            if not 0 < len(ids) < cfg.max_model_len:
                raise ValueError("prompt exceeds the configured context window")
            max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 64))
            if type(max_tokens) is not int or max_tokens < 1:
                raise ValueError("max_tokens must be a positive integer")
            params = dict(temperature=float(body.get("temperature", 1)),
                          top_p=float(body.get("top_p", 1)), top_k=int(body.get("top_k", -1)),
                          max_tokens=min(max_tokens, cfg.max_model_len - len(ids)),
                          ignore_eos=bool(body.get("ignore_eos", False)))
            if (not math.isfinite(params["temperature"]) or params["temperature"] < 0
                    or not 0 < params["top_p"] <= 1 or params["top_k"] == 0 or params["top_k"] < -1):
                raise ValueError("Invalid sampling parameters")
        except (ValueError, KeyError, TypeError) as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=400)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex
        created, out_ids = int(time.time()), []
        detok = Detokenizer(tokenizer)
        runtime = holder["runtime"]
        diagnostic = getattr(runtime, "record_phase", None)
        if diagnostic:
            diagnostic(rid, "http_received", at=handler_start, prompt_tokens=len(ids))

        def format_result(event, streaming):
            token = event["token_id"]
            out_ids.append(token)
            if "decoded_text" in event:
                # The upstream mixed engine already detokenizes its outputs.
                text = event["decoded_delta"] if streaming else event["decoded_text"]
            else:
                delta = detok.update(out_ids, event["finished"])
                text = delta if streaming else detok.text
            choice = {"index": 0, "finish_reason": event["finish_reason"]}
            if chat:
                choice["delta" if streaming else "message"] = {"role": "assistant", "content": text}
            else:
                choice["text"] = text
            result = {"id": rid, "created": created, "model": cfg.model,
                      "object": "chat.completion.chunk" if chat and streaming else "chat.completion" if chat else "text_completion",
                      "choices": [choice]}
            if streaming:
                result["x_token_id"] = token
            if event["finished"]:
                result["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(out_ids),
                    "total_tokens": len(ids) + len(out_ids),
                    "prompt_tokens_details": {"cached_tokens": event["cached_tokens"]}}
                if body.get("return_token_ids"):
                    result["token_ids"] = out_ids.copy()
            return result

        if body.get("stream", False):
            async def events():
                try:
                    async with aclosing(runtime.generate(ids, params, rid, **metadata)) as stream:
                        async for event in stream:
                            if await request.is_disconnected():
                                return
                            payload = "data: " + json.dumps(format_result(event, True)) + "\n\n"
                            if diagnostic and len(out_ids) == 1:
                                diagnostic(rid, "first_sse_yield")
                            yield payload
                except (RuntimeError, TimeoutError) as exc:
                    yield "data: " + json.dumps({"error": {"message": str(exc)}}) + "\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(events(), media_type="text/event-stream")
        try:
            final = None
            async with aclosing(runtime.generate(ids, params, rid, **metadata)) as stream:
                async for event in stream:
                    if await request.is_disconnected():
                        return JSONResponse({"error": {"message": "client_cancelled"}}, status_code=499)
                    final = format_result(event, False)
            return JSONResponse(final)
        except (RuntimeError, TimeoutError) as exc:
            return JSONResponse({"error": {"message": str(exc)}}, status_code=503)

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await respond(request, False)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await respond(request, True)

    return app


def build_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default=os.environ.get("MODEL"), required=not os.environ.get("MODEL"))
    parser.add_argument("--devices", default="0,1", help="P,D GPU indices; 0,0 with gloo is functional testing only")
    parser.add_argument("--transport", choices=["nccl", "gloo"], default="nccl")
    parser.add_argument("--attention-backend", choices=["triton", "triton_split_decode", "torch", "flash_attn"], default="triton")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--trace", help="Append detailed worker events as JSONL")
    defaults = PDConfig(model="placeholder")
    parser.add_argument("--prefill-policy", choices=PREFILL_POLICIES, default=defaults.prefill_policy,
                        help="Prefill scheduling mode; cost-based FIFO modes require --prefill-cost-model")
    parser.add_argument("--decode-execution", choices=("eager", "graph"), default=defaults.decode_execution,
                        help="D-only model forward execution; P always runs eager")
    parser.add_argument("--overlap-schedule", type=int, choices=(0, 1), default=defaults.overlap_schedule,
                        help="Overlap V2 D scheduling with CUDA graph execution (incompatible with --profile-dir)")
    parser.add_argument("--history-batch-pages", type=int, metavar="N", default=defaults.history_batch_pages,
                        help="Maximum V2 D history pages per transfer task (default 1 disables batching)")
    parser.add_argument("--input-staging", choices=("legacy", "prefill", "decode", "both"),
                        default=defaults.input_staging, help="V2 packed prefill / persistent graph inputs")
    parser.add_argument("--l2-recency", type=int, choices=(0, 1), default=defaults.l2_recency,
                        help="V2.3 only: limit reused L2 eviction scores by leaf age (default: 0)")
    parser.add_argument("--l2-lru", type=int, choices=(0, 1), default=defaults.l2_lru,
                        help="Keep V2.3 scoring on GPU and use leaf LRU in host memory (default: 0)")
    parser.add_argument("--cap-headroom", type=int, choices=(0, 1), default=defaults.cap_headroom,
                        help="Limit V2 decode headroom to max_tokens minus one (default: 0)")
    parser.add_argument("--prefill-history-progress", type=int, choices=(0, 1),
                        default=defaults.prefill_history_progress,
                        help="Poll an active P history drain during eager prefill (V2 only, default: 0)")
    parser.add_argument("--prefill-chunk-recheck", type=int, choices=(0, 1),
                        default=defaults.prefill_chunk_recheck,
                        help="Recheck full P chunks before forwarding (B0 through D, default: 0)")
    parser.add_argument("--reuse-staged-prefix", type=int, choices=(0, 1),
                        default=defaults.reuse_staged_prefix,
                        help="Reuse a validated D prefix for staged KV (B/C/D, default: 0)")
    tile_help = {"prefill_tiles": "Use wider Triton prefill tiles on P for long queries (default: 0)",
                 "prefill_history_mask": "Skip masks on fully visible P history tiles (requires prefill_tiles)",
                 "decode_tiles": "Use page-aligned split Decode on D, fixed at launch (default: 0)",
                 "history_scatter4": "Scatter each full four-page D history upload in one launch (default: 0)",
                 "decode_qkv": "Pack Qwen2 QKV for 2/4-row D graphs with fused RoPE (default: 0)"}
    for name in KERNEL_FLAGS:
        parser.add_argument("--" + name.replace("_", "-"), type=int, choices=(0, 1),
                            default=getattr(defaults, name),
                            help=tile_help.get(name, "V2 CUDA kernel on P and D, fixed at launch"))
    excluded = {*KERNEL_FLAGS, "model", "devices", "transport", "attention_backend", "prefill_policy", "decode_execution",
                "overlap_schedule", "history_batch_pages", "input_staging", "cap_headroom", "l2_recency", "l2_lru",
                "prefill_history_progress", "prefill_chunk_recheck", "reuse_staged_prefix"}
    for field in fields(PDConfig):
        if field.name not in excluded:
            value = getattr(defaults, field.name)
            parser.add_argument("--" + field.name.replace("_", "-"), type=type(value), default=value)
    return parser


def config_from_args(parser, args):
    if args.experiment_reset and args.host not in ("127.0.0.1", "::1"):
        parser.error("--experiment-reset requires a loopback listener")
    values = {f.name: getattr(args, f.name) for f in fields(PDConfig)}
    try:
        values["devices"] = tuple(int(v) for v in args.devices.split(","))
        if Path(values["model"]).is_dir():
            values["model"] = str(Path(values["model"]).resolve())
        if values["prefill_policy"] in COST_POLICIES and values["prefill_cost_model"]:
            location = Path(values["prefill_cost_model"]).expanduser().resolve()
            if not location.is_file():
                parser.error(f"Prefill cost calibration file does not exist: {location}")
            values["prefill_cost_model"] = str(location)
        cfg = PDConfig(**values)
    except ValueError as exc:
        parser.error(str(exc))
    if max(cfg.devices) >= torch.cuda.device_count():
        parser.error(f"Requested GPUs {cfg.devices}, found {torch.cuda.device_count()} GPU(s)")
    if args.trace:
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
    if cfg.profile_dir:
        # Both independent launchers must write into the same absolute directory.
        from dataclasses import replace
        cfg = replace(cfg, profile_dir=str(Path(cfg.profile_dir).resolve()))
    return cfg


def main():
    parser = build_parser()
    args = parser.parse_args()
    cfg = config_from_args(parser, args)
    uvicorn.run(create_app(cfg, args.trace), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
