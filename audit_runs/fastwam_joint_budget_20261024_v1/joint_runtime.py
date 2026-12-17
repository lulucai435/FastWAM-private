"""Own cached video tensors: CUDA Graph outputs are overwritten on every replay."""
from legacy_runtime import clone_tree


class HoldVideo:
    def __init__(self, fresh, period):
        assert period in (1, 2, 3, 4)
        self.fresh, self.period = fresh, period
        self.reset()

    def reset(self):
        self.index = 0
        self.cached = None
        self.last_refresh = None
        self.info = None

    def __call__(self, **kwargs):
        i = self.index
        refresh = i < 2 or i % self.period == 0
        if refresh:
            result = self.fresh(**kwargs)
            # Include ownership copies in timed inference, not hidden setup.
            if self.period > 1:
                self.cached = clone_tree(result)
                result = self.cached
            self.last_refresh = i
        else:
            assert self.cached is not None
            result = self.cached
        self.info = dict(sequence_index=i, refresh=refresh,
                         cache_age=i-self.last_refresh,
                         last_refresh_index=self.last_refresh)
        self.index += 1
        return result
