"""ELM (ExpertLayerModel): Hierarchical Funnel Mixture-of-Experts Language Model.

Routing topology per Transformer block:
    Input token
      -> Layer 1 Router selects 4 Layer-1 experts
      -> Each Layer-1 expert's sub-router selects 4 Layer-2 child experts (4 x 4 = 16)
      -> Progressive Narrowing Tournament (16 -> 8 -> 4 -> 2 -> 1) selects the single best expert
"""

from elm.config import ELMConfig
from elm.model import ELMForCausalLM, ELMHierarchicalMoE, ELMOutput
from elm.tokenizer import ELMTokenizer
from elm.gguf_io import GGUF_ARCH_NAME, save_gguf, load_gguf, inspect_gguf

__all__ = [
    "ELMConfig",
    "ELMForCausalLM",
    "ELMHierarchicalMoE",
    "ELMOutput",
    "ELMTokenizer",
    "GGUF_ARCH_NAME",
    "save_gguf",
    "load_gguf",
    "inspect_gguf",
]

__version__ = "0.1.0"
