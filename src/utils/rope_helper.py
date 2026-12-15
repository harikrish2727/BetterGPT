import torch


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Apply split-half rotation used by LLaMA-style RoPE."""
    if x.shape[-1] % 2 != 0:
        raise ValueError(
            f"RoPE requires an even head dimension, got {x.shape[-1]}"
        )

    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply split-half RoPE to query and key tensors.

    Args:
        q: Query tensor with shape (B, H, T, D).
        k: Key tensor with shape (B, H, T, D).
        cos: Cosine tensor with shape (B, T, D) or (T, D).
        sin: Sine tensor with shape (B, T, D) or (T, D).

    Returns:
        Rotated query and key tensors.
    """
    if q.shape != k.shape:
        raise ValueError(
            f"q and k must have the same shape, got {q.shape} and {k.shape}"
        )

    if cos.ndim == 2:
        # (T, D) -> (1, 1, T, D)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
    elif cos.ndim == 3:
        # (B, T, D) -> (B, 1, T, D)
        cos = cos[:, None, :, :]
        sin = sin[:, None, :, :]
    else:
        raise ValueError(
            "cos and sin must have shape (T, D) or (B, T, D), "
            f"got cos={cos.shape}, sin={sin.shape}"
        )

    # Rotate in float32: bf16 has ~8 mantissa bits, which is too coarse for
    # the rotation angles at large positions. Cast back afterwards.
    cos = cos.to(device=q.device, dtype=torch.float32)
    sin = sin.to(device=q.device, dtype=torch.float32)

    q_float = q.float()
    k_float = k.float()

    q_rotated = (q_float * cos) + (rotate_half(q_float) * sin)
    k_rotated = (k_float * cos) + (rotate_half(k_float) * sin)

    return q_rotated.to(q.dtype), k_rotated.to(k.dtype)
