from llm_inference.models.gpt2 import GPT2Model
from llm_inference.models.llama import LLaMAModel

MODEL_REGISTRY = {
    "gpt2": {"model_cls": GPT2Model},
    "llama": {"model_cls": LLaMAModel},
}
