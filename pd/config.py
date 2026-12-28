from dataclasses import dataclass
import math


COST_POLICIES = ("fifo_cost", "fifo_wait_cost")
PREFILL_POLICIES = ("mixed", "fifo", "adaptive", "fifo_slack", *COST_POLICIES)
KERNEL_FLAGS = ("fused_rope", "fused_rms", "prefill_tiles", "decode_tiles", "decode_qkv", "history_scatter4",
                "prefill_history_mask")


@dataclass(frozen=True)
class PDConfig:
    model: str
    devices: tuple[int, int] = (0, 1)
    transport: str = "nccl"
    attention_backend: str = "triton"
    block_size: int = 256
    prefill_chunk_tokens: int = 512
    max_batched_tokens: int = 1024
    long_active_limit: int = 4
    max_num_seqs: int = 16
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.80
    headroom_tokens: int = 256
    efloor_blocks: int = 2
    pending_kv_bytes: int = 256 * 1024 * 1024
    resume_kv_bytes: int = 128 * 1024 * 1024
    expand_priority_ms: int = 100
    expand_timeout_ms: int = 5000
    request_timeout_s: float = 120
    startup_timeout_s: float = 300
    communication_timeout_s: float = 60
    max_queued_requests: int = 256
    profile_dir: str = ""
    profile_sample_every: int = 20
    profile_trace_steps: int = 0
    profile_trace_after_s: float = 60.0
    profile_trace_role: str = "D"
    reserve_timing: str = "after_first_prefill"
    long_compute_chunk_tokens: int = 0  # 0 inherits prefill_chunk_tokens
    p_send_done_queue_size: int = 2   # P receipts only, never D payloads
    p_send_done_batch: int = 2        # nonblocking receipt limit per P iteration
    prefill_policy: str = "mixed"
    kv_page_copy: str = "layer"
    prefill_cost_model: str = ""
    prefill_cost_max_extra_ms: float = 0.0
    decode_execution: str = "eager"
    variant: str = "V1"
    experiment_reset: int = 0
    gpu_pages_p: int = 0
    gpu_pages_d: int = 0
    cpu_pages: int = 512
    gpu_high: float = 0.95
    gpu_low: float = 0.80
    cpu_high: float = 0.95
    cpu_low: float = 0.80
    prefetch_k: int = 2
    prefetch_guard: int = 0  # D: account for the foreground head before speculative promotion
    pressure_factor: float = 1.5
    recovery_slots: int = 1  # 0 logs stalls but disables protection in C1/C/D controls
    cost_reference: int = 256
    cost_weight: float = 1.0
    recovery_wait_weight: float = 0.0
    decision_budget_ms: float = 4.0
    revisit_epsilon: float = 1.0
    cache_event_batch: int = 1  # V2 worker -> runtime IPC, fixed for the service lifetime
    history_warmup_pages: int = 0
    async_history: int = 0  # D-only submission thread for already reserved history pages
    retain_warm_pages: int = 0  # Reuse idle history buffers inside the shared host budget
    reuse_evicted_pages: int = 0  # D-only validated reuse of an untouched physical slot
    prefill_history_progress: int = 0  # P: progress an active writeback drain during eager forward
    prefill_chunk_recheck: int = 0  # Layered P only: recheck whole chunks before forwarding
    reuse_staged_prefix: int = 0  # D: reuse a validated prefix when promoting staged KV
    reuse_staging_refusal: int = 0
    overlap_schedule: int = 0  # V2 D controller overlaps scheduling with graph execution
    history_scatter4: int = 0  # D H2D only, one scatter per full four-page task
    history_batch_pages: int = 1  # Maximum D history pages per transfer task
    input_staging: str = "legacy"  # Controls input assembly only, independent of PD scheduling
    cap_headroom: int = 0  # 1 limits reservation to the declared output's KV requirements

    l2_recency: int = 0  # V2.3 only, limit L2 eviction scores by leaf recency
    fused_rope: int = 0  # Graph capture-time choice on both workers
    l2_lru: int = 0  # V2.3 only, retain weighted L1 and use leaf LRU on L2
    prefill_tiles: int = 0  # P only, fixed at launch
    prefill_history_mask: int = 0  # P only, skip masks on fully visible history tiles
    fused_rms: int = 0  # Fixed at launch on both workers, like fused_rope
    decode_tiles: int = 0  # D only, fixed before graph capture
    decode_qkv: int = 0  # D only, Qwen2 graphs with 2 or 4 rows

    def __post_init__(self):
        if self.variant not in ("V1", "A", "B0", "B", "C1", "C", "D"):
            raise ValueError("Unknown V2 experiment variant")
        if type(self.p_send_done_queue_size) is not int or self.p_send_done_queue_size < 1:
            raise ValueError("p_send_done_queue_size must be a positive integer")
        if (type(self.p_send_done_batch) is not int or self.p_send_done_batch not in (2, 32)
                or (self.p_send_done_batch != 2 and
                    (self.variant == "V1" or self.p_send_done_queue_size < self.p_send_done_batch))):
            raise ValueError("p_send_done_batch=32 requires V2 and at least 32 P receipt slots, default is 2")
        if type(self.cache_event_batch) is not int or self.cache_event_batch < 1:
            raise ValueError("cache_event_batch must be a positive integer")
        if self.variant == "V1" and self.cache_event_batch != 1:
            raise ValueError("Cache event batching requires V2")
        if type(self.history_batch_pages) is not int or self.history_batch_pages < 1:
            raise ValueError("history_batch_pages must be a positive integer")
        if self.variant == "V1" and self.history_batch_pages != 1:
            raise ValueError("history_batch_pages > 1 requires V2")
        if (type(self.prefetch_guard) is not int or self.prefetch_guard not in (0, 1)
                or (self.variant == "V1" and self.prefetch_guard)):
            raise ValueError("prefetch_guard must be 0 or 1 and requires V2")
        if self.variant != "V1":
            object.__setattr__(self, "reserve_timing", "admission")
        if not (0 <= self.gpu_low < self.gpu_high <= 1 and 0 <= self.cpu_low < self.cpu_high <= 1):
            raise ValueError("Require 0 <= low < high <= 1 for each cache")
        if min(self.gpu_pages_p, self.gpu_pages_d, self.cpu_pages, self.prefetch_k) < 0:
            raise ValueError("Invalid page limits or prefetch count")
        if type(self.recovery_slots) is not int or self.recovery_slots < 0:
            raise ValueError("recovery_slots must be a nonnegative integer")
        if type(self.history_warmup_pages) is not int or not 0 <= self.history_warmup_pages <= self.cpu_pages:
            raise ValueError("history_warmup_pages must fit the CPU page budget")
        for name in ("async_history", "retain_warm_pages", "reuse_evicted_pages", "overlap_schedule",
                     "prefill_history_progress", "prefill_chunk_recheck", "reuse_staged_prefix"):
            flag = getattr(self, name)
            if type(flag) is not int or flag not in (0, 1) or flag and self.variant == "V1":
                raise ValueError(f"{name} must be 0 or 1 and requires V2")
        if self.prefill_chunk_recheck and self.variant == "A":
            raise ValueError("prefill_chunk_recheck requires layered P history (B0 through D)")
        if self.prefill_chunk_recheck and self.prefill_policy in ("fifo_slack", *COST_POLICIES):
            raise ValueError("prefill_chunk_recheck is incompatible with slack and cost-based FIFO")
        if type(self.reuse_staging_refusal) is not int or self.reuse_staging_refusal not in (0, 1):
            raise ValueError("reuse_staging_refusal must be 0 or 1")
        if self.variant == "V1" and (self.history_warmup_pages or self.reuse_staging_refusal):
            raise ValueError("History warmup and staging retry controls require V2")
        if not all(math.isfinite(v) and v > 0 for v in (
                self.cost_reference, self.decision_budget_ms, self.revisit_epsilon,
                self.pressure_factor)) or not all(math.isfinite(v) and v >= 0 for v in (
                    self.cost_weight, self.recovery_wait_weight)):
            raise ValueError("Invalid V2 policy parameters")
        for name in KERNEL_FLAGS:
            flag = getattr(self, name)
            if (type(flag) is not int or flag not in (0, 1)
                    or flag and (self.variant == "V1" or self.attention_backend == "torch")):
                raise ValueError(f"{name} must be 0 or 1 and requires V2 CUDA attention when enabled")
        if self.history_scatter4 and (self.history_batch_pages != 4 or
                                      self.kv_page_copy not in ("triton", "triton_cached")):
            raise ValueError("history_scatter4 requires four-page history batches and Triton page copies")
        if self.prefill_tiles and self.attention_backend not in ("triton", "triton_split_decode"):
            raise ValueError("prefill_tiles requires Triton paged attention")
        if self.prefill_history_mask and (not self.prefill_tiles or self.block_size % 64):
            raise ValueError("prefill_history_mask requires prefill_tiles and 64-aligned pages")
        if self.decode_tiles and (self.attention_backend != "triton_split_decode" or self.block_size % 64):
            raise ValueError("decode_tiles requires triton_split_decode with pages aligned to 64 tokens")
        if self.decode_qkv and (self.decode_execution != "graph" or
                                self.attention_backend != "triton_split_decode" or not self.fused_rope):
            raise ValueError("decode_qkv requires graph decode, triton_split_decode and fused_rope")
        if (type(self.l2_recency) is not int or self.l2_recency not in (0, 1)
                or (self.variant != "D" and self.l2_recency)):
            raise ValueError("l2_recency must be 0 or 1 and requires V2.3 (variant D) when enabled")
        if (type(self.l2_lru) is not int or self.l2_lru not in (0, 1)
                or (self.variant != "D" and self.l2_lru)):
            raise ValueError("l2_lru must be 0 or 1 and requires V2.3 (variant D) when enabled")
        if self.l2_lru and self.l2_recency:
            raise ValueError("l2_lru and l2_recency are mutually exclusive")
        if (type(self.cap_headroom) is not int or self.cap_headroom not in (0, 1)
                or (self.variant == "V1" and self.cap_headroom)):
            raise ValueError("cap_headroom must be 0 or 1 and requires V2 when enabled")
        if self.input_staging not in ("legacy", "prefill", "decode", "both"):
            raise ValueError("input_staging must be legacy, prefill, decode or both")
        if self.input_staging != "legacy" and self.variant == "V1":
            raise ValueError("Optimized input_staging requires V2")
        if self.input_staging in ("decode", "both") and self.decode_execution != "graph":
            raise ValueError("Persistent decode inputs require graph decode")
        if self.decode_execution not in ("eager", "graph"):
            raise ValueError("decode_execution must be eager or graph")
        if self.overlap_schedule:
            if self.decode_execution != "graph" or self.attention_backend == "torch":
                raise ValueError("overlap_schedule requires graph decode and graph-compatible attention")
            if self.profile_dir:
                raise ValueError("overlap_schedule is incompatible with the forward profiler (--profile-dir)")
        if self.decode_execution == "graph" and self.attention_backend == "torch":
            raise ValueError("Graph decode requires a graph-compatible attention backend")
        if self.kv_page_copy not in ("layer", "triton", "triton_cached"):
            raise ValueError("kv_page_copy must be layer, triton or triton_cached")
        if self.variant == "V1" and self.kv_page_copy == "triton_cached":
            raise ValueError("kv_page_copy=triton_cached requires V2")
        if self.prefill_policy not in PREFILL_POLICIES:
            raise ValueError(f"prefill_policy must be one of {PREFILL_POLICIES}")
        if self.prefill_policy in COST_POLICIES:
            if not self.prefill_cost_model:
                raise ValueError(f"{self.prefill_policy} requires --prefill-cost-model")
            if self.prefill_policy == "fifo_cost" and not math.isfinite(self.prefill_cost_max_extra_ms):
                raise ValueError("prefill_cost_max_extra_ms must be finite")
        if self.reserve_timing not in ("after_first_prefill", "admission"):
            raise ValueError("reserve_timing must be after_first_prefill or admission")
        if self.profile_trace_role not in ("P", "D", "both"):
            raise ValueError("profile_trace_role must be P, D, or both")
        if self.profile_sample_every < 1 or self.profile_trace_steps < 0 or self.profile_trace_after_s < 0:
            raise ValueError("Invalid profiling sampling/window settings")
        if self.profile_trace_steps and not self.profile_dir:
            raise ValueError("profile_trace_steps requires profile_dir")
        if self.block_size != 256:
            raise ValueError("This version uses 256-token KV pages.")
        if self.transport not in ("nccl", "gloo"):
            raise ValueError("transport must be nccl or gloo (CPU staging)")
        if len(self.devices) != 2 or min(self.devices) < 0:
            raise ValueError("Exactly two nonnegative device indices are required")
        if self.transport == "nccl" and self.devices[0] == self.devices[1]:
            raise ValueError("NCCL workers require distinct GPUs; use gloo for single-GPU functional testing")
        if self.attention_backend not in ("triton", "triton_split_decode", "torch", "flash_attn"):
            raise ValueError("Unsupported attention backend")
        for name in ("prefill_chunk_tokens", "max_batched_tokens"):
            value = getattr(self, name)
            if value < self.block_size or value % self.block_size:
                raise ValueError(f"{name} must be a positive multiple of block_size")
        if self.prefill_chunk_tokens > self.max_batched_tokens:
            raise ValueError("prefill_chunk_tokens cannot exceed max_batched_tokens")
        if not 0 <= self.long_compute_chunk_tokens <= self.max_batched_tokens or self.long_compute_chunk_tokens % self.block_size:
            raise ValueError("long_compute_chunk_tokens must be 0 or a whole-page size within max_batched_tokens")
        if min(self.max_num_seqs, self.long_active_limit, self.max_queued_requests) < 1:
            raise ValueError("Queue/sequence limits must be positive")
        if self.max_model_len < self.block_size or min(self.headroom_tokens, self.efloor_blocks) < 0:
            raise ValueError("Invalid context or reservation limits")
        if not 0 < self.gpu_memory_utilization < 1:
            raise ValueError("gpu_memory_utilization must lie in (0, 1)")
        if not 0 <= self.resume_kv_bytes < self.pending_kv_bytes:
            raise ValueError("Require 0 <= resume_kv_bytes < pending_kv_bytes")
        if not 0 <= self.expand_priority_ms < self.expand_timeout_ms:
            raise ValueError("Expansion priority threshold must precede failure timeout")
        if min(self.request_timeout_s, self.startup_timeout_s, self.communication_timeout_s) <= 0:
            raise ValueError("Timeouts must be positive")
