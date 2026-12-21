"""Request-boundary agreement using vLLM's existing TP CPU process group."""


class TPRequestCoordinator:
    def __init__(self, group=None):
        self.group = group

    def run(self, phase, operation):
        # TP=1 needs neither distributed initialization nor serialization.
        if self.group is None:
            return operation()
        import torch.distributed as dist

        error = None
        result = None
        try:
            result = operation()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        reports = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(reports, (phase, error), group=self.group)
        failures = [
            f"rank {rank}: {message or 'request phase mismatch'}"
            for rank, (peer_phase, message) in enumerate(reports)
            if message or peer_phase != phase
        ]
        if failures:
            raise RuntimeError(f"SPLI TP {phase} failed: {'; '.join(failures)}")
        return result
