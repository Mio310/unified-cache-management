"""Map vLLM business sessions to epochs allocated by the local Cache Store."""

from dataclasses import dataclass


@dataclass
class _Session:
    token: int
    requests: int = 0
    closing: bool = False


class CacheSessions:
    """Owned by the scheduler. Workers receive only the shared Cache epoch."""

    def __init__(self):
        self._names: dict[str, _Session] = {}
        self._requests: dict[str, tuple[str, bool]] = {}

    def admit(self, request, store) -> int | None:
        params = getattr(request, "kv_transfer_params", None)
        if params is None:
            extra = getattr(getattr(request, "sampling_params", None), "extra_args", None) or {}
            params = extra.get("kv_transfer_params") or {}
        token = params.get("ucm_session_token")
        name = params.get("ucm_session_id")
        closing = params.get("ucm_session_complete", False)
        if type(closing) is not bool:
            raise ValueError("ucm_session_complete must be a boolean")
        rid = request.request_id
        if rid in self._requests and self._requests[rid] != (name, closing):
            raise ValueError("session metadata changed for an in-flight request")
        if name is None:
            if closing:
                raise ValueError("ucm_session_complete requires ucm_session_id")
            if token is not None and (type(token) is not int or not 0 < token < 2**64):
                raise ValueError("ucm_session_token must be a positive uint64")
            return token
        if not isinstance(name, str) or not name or token is not None:
            raise ValueError("use a nonempty ucm_session_id or a Cache-issued ucm_session_token")

        if rid in self._requests:
            return self._names[name].token
        session = self._names.get(name)
        if session is None:
            session = self._names[name] = _Session(store.open_session())
        elif session.closing:
            raise ValueError("the final request of this cache session has already been admitted")
        session.requests += 1
        session.closing = closing
        self._requests[rid] = (name, closing)
        return session.token

    def finish(self, rid, store) -> None:
        binding = self._requests.get(rid)
        if binding is None:
            return
        name, _ = binding
        session = self._names[name]
        if session.closing and session.requests == 1:
            # Preserve the binding if the native completion fails so it can be retried.
            store.complete_session(session.token)
            del self._names[name]
        session.requests -= 1
        del self._requests[rid]
