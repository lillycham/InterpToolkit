"""Built-in and local-repo model adapters."""
from .hf import HFAdapter
from .ilo_toki_lili import TokiLlamaAdapter
from .looped_lm import LoopedLMAdapter

__all__ = ["HFAdapter", "LoopedLMAdapter", "TokiLlamaAdapter"]
