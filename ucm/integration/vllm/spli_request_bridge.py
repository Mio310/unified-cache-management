"""Request facts and execution lifecycle; algorithm state remains in C++."""

from dataclasses import asdict, dataclass
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class BlockGeometry:
    native_tokens: int
    logical_tokens: int

    def __post_init__(self):
        if (
            type(self.native_tokens) is not int
            or type(self.logical_tokens) is not int
            or self.native_tokens <= 0
            or self.logical_tokens < self.native_tokens
            or self.logical_tokens % self.native_tokens
        ):
            raise ValueError(
                "Logical block size must be a positive multiple of native size"
            )

    @property
    def physical_per_logical(self) -> int:
        return self.logical_tokens // self.native_tokens

    def cacheable_blocks(self, prompt_tokens: int) -> int:
        return prompt_tokens // self.logical_tokens * self.physical_per_logical

    def dump_span(
        self, processed_tokens: int, scheduled_tokens: int, prompt_tokens: int
    ) -> tuple[int, int]:
        """Native block indices, including HBM-only members of the first group.

        A scheduled prefill may stop inside a logical group. On the next step
        gather the entire group from the request's HBM block table, instead of
        persisting an incomplete prefix or dropping its earlier members.
        """
        start = self.cacheable_blocks(processed_tokens)
        end = self.cacheable_blocks(
            min(processed_tokens + scheduled_tokens, prompt_tokens)
        )
        return start, max(start, end)


@dataclass(frozen=True)
class LogicalBlock:
    # The final native prefix hash identifies the full logical prefix. This is
    # an algorithm identity, never a substitute key passed to native Store I/O.
    identity: bytes
    physical_ids: tuple[bytes, ...]


def group_blocks(
    native_ids: Sequence[bytes], geometry: BlockGeometry, hasher: Callable
) -> tuple[LogicalBlock, ...]:
    """Namespace each physical member by its complete logical prefix.

    Two logical branches can share one native 64-token hash. Re-keying prevents
    that native object from aliasing two logical objects in the original policy.
    The returned physical IDs are the actual keys used for Store operations.
    """
    width = geometry.physical_per_logical
    return tuple(
        LogicalBlock(
            native_ids[end - 1],
            tuple(
                hasher(
                    (
                        "UCM_SPLI_GROUP_V1",
                        geometry.native_tokens,
                        geometry.logical_tokens,
                        native_ids[end - 1],
                        member,
                    )
                )
                for member in range(width)
            ),
        )
        for end in range(width, len(native_ids) + 1, width)
    )


@dataclass(frozen=True)
class RequestContext:
    """Business context from vLLM's request, independent of KV transfer options."""

    session_id: str
    close_event: bool = False
    client_request_id: str | None = None  # Optional correlation, never algorithm input.


def request_options(request) -> Mapping:
    params = getattr(request, "sampling_params", None)
    options = getattr(params, "extra_args", None)
    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise ValueError("Request sampling_params.extra_args must be a mapping")
    return options


def _optional_flag(options, name):
    value = options.get(name, False)
    # vLLM's flat vllm_xargs schema may normalize a JSON boolean to an integer.
    if type(value) not in (bool, int) or value not in (0, 1):
        raise ValueError(f"Request {name} must be a boolean or 0/1")
    return bool(value)


def is_cache_warmup(request) -> bool:
    return _optional_flag(request_options(request), "cache_warmup")


def request_context(request) -> RequestContext:
    options = request_options(request)
    session_id = getattr(request, "session_id", None)
    extra_session = options.get("session_id")
    if (
        session_id is not None
        and extra_session is not None
        and session_id != extra_session
    ):
        raise ValueError(
            "Conflicting session_id in Request and sampling_params.extra_args"
        )
    if session_id is None:
        session_id = extra_session
    if not isinstance(session_id, str) or not session_id:
        raise ValueError(
            "Session-aware cache control requires vLLM Request.session_id "
            "or request sampling_params.extra_args.session_id"
        )
    client_id = options.get("client_request_id")
    if client_id is not None and (not isinstance(client_id, str) or not client_id):
        raise ValueError("Optional client_request_id must be a nonempty string")
    return RequestContext(session_id, _optional_flag(options, "close_event"), client_id)


@dataclass(frozen=True)
class RequestObservation:
    """Native-derived state plus Python-only audit context."""

    dataset_request_id: str | None
    engine_request_id: str
    session_id: str
    lifecycle_id: str
    round_index: int
    sequence: int
    before_bytes: int
    after_bytes: int
    close_event: bool
    namespace: str
    full_path: tuple[LogicalBlock, ...]
    tail_ids: tuple[bytes, ...]


def build_prompt_path(
    *,
    namespace: str,
    full_block_ids: Sequence[bytes],
    prompt_tokens: int,
    geometry: BlockGeometry,
) -> tuple[tuple[LogicalBlock, ...], tuple[bytes, ...]]:
    """Map the actual full prompt, including HBM hits, without client lengths."""
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("Missing or invalid cache namespace")
    if type(prompt_tokens) is not int or prompt_tokens < 0:
        raise ValueError("Invalid actual prompt length")
    complete = geometry.cacheable_blocks(prompt_tokens)
    if len(full_block_ids) != prompt_tokens // geometry.native_tokens:
        raise ValueError(
            "Expected full native hash path, including HBM hits and the tail"
        )
    if any(not isinstance(key, bytes) or len(key) != 16 for key in full_block_ids):
        raise ValueError("Expected actual 16-byte UCM block hashes")
    from ucm.integration.vllm.request_hasher import RequestHasher

    return (
        group_blocks(full_block_ids, geometry, RequestHasher(namespace)),
        tuple(full_block_ids[complete:]),
    )


@dataclass(frozen=True)
class PreparedRequest:
    engine_request_id: str
    context: RequestContext
    native_ids: tuple[bytes, ...]
    prompt_tokens: int
    hbm_hit_tokens: int


class SchedulerBridge:
    """Lookup only records facts. Actual dispatch creates Begin messages."""

    def __init__(self):
        self.prepared = {}
        self.started = set()
        self.terminals = {}
        self.warmups = set()
        self.measurement_started = False

    def warmup(self, request_id):
        if self.measurement_started:
            raise ValueError("Cache-free warmup must precede measured requests")
        self.warmups.add(request_id)

    def capture(self, request, native_ids, hbm_hit_tokens):
        self.measurement_started = True
        if not isinstance(request.request_id, str) or not request.request_id:
            raise ValueError("Missing real engine request ID")
        context = request_context(request)
        prepared = PreparedRequest(
            request.request_id,
            context,
            tuple(native_ids),
            len(request.prompt_token_ids),
            hbm_hit_tokens,
        )
        previous = self.prepared.get(request.request_id)
        if previous and (
            previous.context != prepared.context
            or previous.native_ids != prepared.native_ids
            or previous.prompt_tokens != prepared.prompt_tokens
        ):
            raise ValueError("Request facts changed after lookup")
        self.prepared[request.request_id] = prepared

    def finish(self, request_id, succeeded):
        if request_id in self.warmups and not succeeded:
            raise RuntimeError("Cache-free warmup failed")
        if request_id in self.started:
            previous = self.terminals.setdefault(request_id, succeeded)
            if previous != succeeded:
                raise ValueError("Conflicting request terminal results")

    def dispatch(self, request_ids, finished_ids):
        ends = dict(self.terminals)
        self.terminals.clear()
        for request_id in finished_ids:
            self.warmups.discard(request_id)
            if request_id in self.started and request_id not in ends:
                raise ValueError("Finished request has no explicit terminal result")
            self.prepared.pop(request_id, None)
            self.started.discard(request_id)
        begins = []
        for request_id in request_ids:
            if request_id in self.warmups:
                continue
            if request_id not in self.started:
                if request_id not in self.prepared:
                    raise ValueError("Dispatched request has no SPLI metadata")
                begins.append(self.prepared[request_id])
                self.started.add(request_id)
        return begins, ends


class WorkerBridge:
    """One active request, immutable task correlation, and optional JSONL evidence."""

    def __init__(
        self,
        store,
        geometry,
        namespace,
        kv_bytes_per_token,
        audit_path=None,
        *,
        summary_path=None,
        expected_policy=None,
        shard_sizes=None,
        key_transform=None,
        tp_rank=0,
        tp_size=1,
    ):
        if not store.has_policy_control():
            raise RuntimeError("Store does not expose SPLI lifecycle control")
        self.store, self.geometry, self.namespace = store, geometry, namespace
        if type(kv_bytes_per_token) is not int or kv_bytes_per_token <= 0:
            raise ValueError("Invalid actual KV bytes per token")
        self.kv_bytes_per_token = kv_bytes_per_token
        self.layerwise = shard_sizes is not None
        self.shard_sizes = (
            dict(shard_sizes)
            if self.layerwise
            else {0: kv_bytes_per_token * geometry.native_tokens}
        )
        if not self.shard_sizes or any(
            type(index) is not int
            or not 0 <= index <= 0xFFFFFFFF
            or type(size) is not int
            or size <= 0
            or size % geometry.native_tokens
            for index, size in self.shard_sizes.items()
        ):
            raise ValueError("Invalid native shard indices or effective KV sizes")
        from pathlib import Path

        def rank_path(path):
            if path is None or tp_size == 1:
                return path
            path = Path(path)
            return str(path.with_name(f"{path.stem}.tp{tp_rank}{path.suffix}"))

        self.audit_path = rank_path(audit_path)
        self.summary_path = rank_path(summary_path)
        self.key_transform = key_transform
        self.tp_rank, self.tp_size = tp_rank, tp_size
        self.active = None
        self.sequence = self.operation = 0
        self.finished = {}
        self.failed = set()
        self.members = set()
        if expected_policy is not None:
            actual = self.store.policy_audit(False)
            if actual["eviction_policy"] != expected_policy:
                raise RuntimeError("Requested eviction policy is not active")
            if self.summary_path:
                self.record(
                    "setup",
                    _path=self.summary_path,
                    audit=actual,
                    kv_bytes_per_token=kv_bytes_per_token,
                    native_block_tokens=geometry.native_tokens,
                    logical_block_tokens=geometry.logical_tokens,
                    shard_sizes=self.shard_sizes,
                    layerwise=self.layerwise,
                )

    def record(self, event, *, _path=None, **fields):
        path = _path or self.audit_path
        if path:
            import json
            import time

            def encode(value):
                if isinstance(value, bytes):
                    return value.hex()
                raise TypeError(type(value).__name__)

            with open(path, "a") as stream:
                stream.write(
                    json.dumps(
                        dict(
                            event=event,
                            monotonic_ns=time.monotonic_ns(),
                            tp_rank=self.tp_rank,
                            tp_size=self.tp_size,
                            **fields,
                        ),
                        default=encode,
                    )
                    + "\n"
                )

    def begin(self, prepared):
        if prepared.engine_request_id in self.finished:
            raise ValueError("Cannot begin a finished request again")
        if self.active:
            raise ValueError(
                "Cannot replace an active request before End and settled IO"
            )
        path, tail_ids = build_prompt_path(
            namespace=self.namespace,
            full_block_ids=prepared.native_ids,
            prompt_tokens=prepared.prompt_tokens,
            geometry=self.geometry,
        )
        if self.key_transform:
            path = tuple(
                LogicalBlock(
                    block.identity, tuple(map(self.key_transform, block.physical_ids))
                )
                for block in path
            )
            tail_ids = tuple(map(self.key_transform, tail_ids))
        self.service_load_keys = {shard: set() for shard in self.shard_sizes}
        if self.summary_path:
            self.service_before = self.store.policy_audit(False)
            self.service_prompt = prepared.prompt_tokens
            self.service_hbm = prepared.hbm_hit_tokens
            if self.sequence == 0:
                self.record(
                    "measurement_start",
                    _path=self.summary_path,
                    audit=self.service_before,
                )
        request = dict(
            engine_request_id=prepared.engine_request_id,
            session_id=prepared.context.session_id,
            full_path=[asdict(block) for block in path],
        )
        if self.layerwise:
            request["shard_indices"] = list(self.shard_sizes)
        derived = self.store.policy_begin(request)
        if (
            derived["after_bytes"]
            != len(path) * self.geometry.logical_tokens * self.kv_bytes_per_token
        ):
            raise RuntimeError(
                "Native logical block size disagrees with actual KV layout"
            )
        observation = RequestObservation(
            **derived,
            dataset_request_id=prepared.context.client_request_id,
            close_event=prepared.context.close_event,
            namespace=self.namespace,
            full_path=path,
            tail_ids=tail_ids,
        )
        self.sequence = observation.sequence
        self.active = observation
        self.members = {
            key for block in observation.full_path for key in block.physical_ids
        }
        if self.audit_path:
            self.record(
                "begin",
                sequence=self.sequence,
                observation=asdict(observation),
                native_ids=prepared.native_ids,
                prompt_tokens=prepared.prompt_tokens,
                hbm_hit_tokens=prepared.hbm_hit_tokens,
                shard_indices=list(self.shard_sizes),
                kv_bytes_per_token=self.kv_bytes_per_token,
            )

    def context(self, request_id, block_ids, kind, shard_index=0):
        if not self.active or self.active.engine_request_id != request_id:
            raise ValueError("I/O does not belong to the active SPLI request")
        keys = set(block_ids)
        if shard_index not in self.shard_sizes or not keys <= self.members:
            raise ValueError("I/O keys are absent from the actual full request path")
        if (self.summary_path or self.layerwise) and kind == "load":
            loaded = self.service_load_keys[shard_index]
            if not loaded.isdisjoint(keys) or len(keys) != len(block_ids):
                raise ValueError(
                    "Duplicate physical load would invalidate exclusive service accounting"
                )
            loaded.update(keys)
        self.operation += 1
        self.record(
            "io_submit",
            engine_request_id=request_id,
            operation=self.operation,
            kind=kind,
            physical_ids=block_ids,
            shard_index=shard_index,
        )
        return request_id, self.operation

    def _loaded_blocks(self):
        keys_by_shard = list(self.service_load_keys.values())
        if any(keys != keys_by_shard[0] for keys in keys_by_shard):
            raise RuntimeError(
                "Request ended before every loaded block completed all layers"
            )
        return len(keys_by_shard[0])

    def _layerwise_service(self, audit):
        """Weight successful per-layer receipts by effective KV bytes, excluding padding."""
        blocks = self._loaded_blocks()
        external_tokens = blocks * self.geometry.native_tokens
        recompute_last = bool(
            blocks and self.service_hbm + external_tokens == self.service_prompt
        )
        dram_bytes = 0
        for shard, size in self.shard_sizes.items():
            before = self.service_before["load_shards_by_index"].get(shard, (0, 0, 0))
            after = audit["load_shards_by_index"].get(shard, (0, 0, 0))
            dram, posix = after[0] - before[0], after[1] - before[1]
            if min(dram, posix) < 0 or dram + posix != blocks:
                raise RuntimeError(
                    "Native layer receipts disagree with dispatched blocks"
                )
            dram_bytes += dram * size
            if recompute_last and not after[2]:
                dram_bytes -= size // self.geometry.native_tokens
        external_tokens -= recompute_last
        bytes_per_token = sum(self.shard_sizes.values()) // self.geometry.native_tokens
        dram_tokens = dram_bytes / bytes_per_token
        return dict(
            hbm_tokens=self.service_hbm,
            dram_tokens=dram_tokens,
            posix_tokens=external_tokens - dram_tokens,
            recompute_tokens=self.service_prompt - self.service_hbm - external_tokens,
        )

    def prepare_end(self, request_id, succeeded):
        """Validate local completion before any TP rank commits its request."""
        if not succeeded or request_id in self.failed:
            raise RuntimeError("SPLI request failed or was cancelled")
        if not self.active or self.active.engine_request_id != request_id:
            raise ValueError("Terminal does not match the active SPLI request")
        audit = self.store.policy_audit(False)
        if audit["pending_tasks"] or audit["failed"]:
            raise RuntimeError("SPLI request has pending or failed native tasks")
        if self.layerwise:
            if self.summary_path:
                self._layerwise_service(audit)
            else:
                self._loaded_blocks()
        elif self.summary_path:
            loads = sum(
                audit[key] - self.service_before[key]
                for key in ("dram_load_shards", "posix_load_shards")
            )
            if loads != len(self.service_load_keys[0]):
                raise RuntimeError(
                    "Native load receipts disagree with dispatched blocks"
                )

    def end(self, request_id, succeeded):
        succeeded = succeeded and request_id not in self.failed
        if request_id in self.finished:
            if self.finished[request_id] != succeeded:
                raise ValueError("Conflicting request terminal results")
            return
        if not self.active or self.active.engine_request_id != request_id:
            raise ValueError("Terminal does not match the active SPLI request")
        observation = self.active
        layerwise_service = None
        if succeeded and self.layerwise:
            try:
                if self.summary_path:
                    layerwise_service = self._layerwise_service(
                        self.store.policy_audit(False)
                    )
                else:
                    self._loaded_blocks()
            except RuntimeError:
                self.failed.add(request_id)
                succeeded = False
        self.store.policy_end(request_id, succeeded)
        if self.audit_path:
            self.record(
                "end",
                engine_request_id=request_id,
                succeeded=succeeded,
                audit=self.store.policy_audit(),
            )
        if succeeded and observation.close_event:
            candidates = self.store.policy_close(
                observation.session_id, observation.lifecycle_id
            )
            if self.audit_path:
                self.record(
                    "close",
                    engine_request_id=request_id,
                    session_id=observation.session_id,
                    candidates=candidates,
                    audit=self.store.policy_audit(),
                )
        if self.summary_path:
            audit = self.store.policy_audit(False)
            dram = audit["dram_load_shards"] - self.service_before["dram_load_shards"]
            posix = (
                audit["posix_load_shards"] - self.service_before["posix_load_shards"]
            )
            service = dict(
                hbm_tokens=self.service_hbm,
                dram_tokens=dram * self.geometry.native_tokens,
                posix_tokens=posix * self.geometry.native_tokens,
            )
            if succeeded and self.layerwise:
                service = layerwise_service
                if min(service.values()) < 0:
                    raise RuntimeError(
                        "Overlapping or excessive cache service accounting"
                    )
            elif succeeded:
                if dram + posix != len(self.service_load_keys[0]):
                    raise RuntimeError(
                        "Successful native load receipts do not match dispatched blocks"
                    )
                if sum(service.values()) == self.service_prompt and dram + posix:
                    # Direct mode loads the final block but recomputes its final token.
                    field = (
                        "posix_tokens"
                        if audit["last_load_from_posix"]
                        else "dram_tokens"
                    )
                    service[field] -= 1
                service["recompute_tokens"] = self.service_prompt - sum(
                    service.values()
                )
                if min(service.values()) < 0:
                    raise RuntimeError(
                        "Overlapping or excessive cache service accounting"
                    )
            if (
                not audit.get("history_observed")
                or audit["history_request_id"] != request_id
            ):
                raise RuntimeError("Missing request-start DRAM history observation")
            target_bytes = audit["history_target_bytes"]
            resident_bytes = audit["dram_history_resident_bytes"]
            if (
                target_bytes % self.kv_bytes_per_token
                or resident_bytes % self.kv_bytes_per_token
            ):
                raise RuntimeError("History observation is not token aligned")
            target = target_bytes // self.kv_bytes_per_token
            history = dict(
                history_target_tokens=target,
                dram_history_resident_tokens=resident_bytes // self.kv_bytes_per_token,
                history_hit_tokens=min(
                    self.service_prompt
                    - service.get("recompute_tokens", self.service_prompt),
                    target,
                ),
                first_measured_request=audit["history_first_request"],
            )
            self.record(
                "settled",
                _path=self.summary_path,
                dataset_request_id=observation.dataset_request_id,
                engine_request_id=request_id,
                sequence=self.sequence,
                session_id=observation.session_id,
                lifecycle_id=observation.lifecycle_id,
                round_index=observation.round_index,
                before_bytes=observation.before_bytes,
                after_bytes=observation.after_bytes,
                close_event=observation.close_event,
                succeeded=succeeded,
                service_accounting=(
                    "kv_byte_weighted_token_equivalents"
                    if self.layerwise
                    else "disjoint_tokens"
                ),
                prompt_tokens=self.service_prompt,
                service=service,
                history=history,
                audit=audit,
            )
        self.finished[request_id] = succeeded
        self.active = None
        self.members.clear()
        if not succeeded:
            raise RuntimeError(
                "SPLI experiment failed/cancelled; terminal recorded after settled IO"
            )
