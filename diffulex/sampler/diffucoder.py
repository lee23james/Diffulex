from diffulex.sampler.auto_sampler import AutoSampler
from diffulex.sampler.dream import DreamSampler


@AutoSampler.register("diffucoder")
class DiffuCoderSampler(DreamSampler):
    """DiffuCoder reuses Dream's D2F token acceptance policy."""

    pass
