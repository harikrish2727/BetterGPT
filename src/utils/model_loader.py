import torch

from src.models.modeling_bettergpt import BetterGPTForCausalLM
from configs.configuration_bettergpt import BetterGPTConfig as ModelConfig
from src.utils.logger import get_logger


logger = get_logger(__name__)

# Keys that may legitimately be absent from a checkpoint: lm_head is tied to
# the embedding, and the RoPE tables are runtime-only buffers.
_OPTIONAL_KEYS = {"lm_head.weight"}


def clean_state_dict(state_dict):
    """Strip the `_orig_mod.` prefix torch.compile adds to parameter names."""
    return {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}


def load_model(saved_model_path, tokenizer):
    ckpt = torch.load(saved_model_path, map_location="cpu", weights_only=True)
    config = ModelConfig(**ckpt["model_config"]) if "model_config" in ckpt else ModelConfig()
    model = BetterGPTForCausalLM(config)

    state_dict = clean_state_dict(ckpt["model_state"])
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if k not in _OPTIONAL_KEYS]
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint does not match the model. missing={missing} unexpected={unexpected}"
        )
    model.tie_weights()

    logger.info("Pretrained weights loaded successfully!")

    model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
    logger.info("Resized token embeddings to match tokenizer size.")
    assert model.lm_head.weight.data_ptr() == model.model.emb_layer.weight.data_ptr(), (
        "tie broke after resize"
    )
    logger.info(f"vocab: {model.lm_head.weight.shape[0]} == {len(tokenizer)}")
    return model
