from diffulex.model.auto_model import AutoModelForDiffusionLM
from diffulex.model.dream import DreamForDiffusionLM


@AutoModelForDiffusionLM.register("diffucoder")
class DiffuCoderForDiffusionLM(DreamForDiffusionLM):
    """DiffuCoder uses the Dream-family architecture inside the engine."""

    pass
