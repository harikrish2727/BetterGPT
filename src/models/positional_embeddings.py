import torch
import torch.nn as nn


class RoPESplitHalf(nn.Module):
    """LLaMA-style split-half Rotary Position Embedding.

    The cos/sin tables are recomputed in float32 on every forward call. This
    costs one (T x head_dim/2) outer product per model forward (not per layer),
    keeps the module free of Python-side cache state (which torch.compile
    handles poorly), and stays in float32 even when the model is cast to
    bf16/fp16, where low-precision angles would lose positional resolution.
    """

    def __init__(self, head_dim: int, base: float = 10_000.0):
        super().__init__()

        if head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {head_dim}")

        if head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires an even head_dim, got {head_dim}"
            )

        if base <= 0:
            raise ValueError(f"base must be positive, got {base}")

        self.head_dim = head_dim
        self.base = float(base)

        # Kept only so existing checkpoints load without missing/unexpected
        # keys. The forward pass recomputes frequencies in float32 instead,
        # because this buffer is cast along with the model (e.g. to bf16).
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, head_dim, 2, dtype=torch.float32)
                / head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def forward(
        self,
        x: torch.Tensor,
        seq_len: int,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get float32 RoPE values for the specified token positions.

        Args:
            x:
                Tensor used to determine the device.

            seq_len:
                Number of positions to return when position_ids is omitted.

            position_ids:
                Optional positions with shape (B, T). If omitted,
                positions 0 through seq_len - 1 are returned.

        Returns:
            If position_ids is provided:
                cos and sin with shape (B, T, head_dim).

            Otherwise:
                cos and sin with shape (seq_len, head_dim).

            Both are float32; apply_rotary_pos_emb casts the result back.
        """
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")

        device = x.device
        inv_freq = 1.0 / (
            self.base
            ** (
                torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32)
                / self.head_dim
            )
        )

        if position_ids is None:
            positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        else:
            if position_ids.ndim != 2:
                raise ValueError(
                    "position_ids must have shape (B, T), "
                    f"got {position_ids.shape}"
                )
            positions = position_ids.to(device=device, dtype=torch.float32)

        # (..., T, head_dim/2), then split-half layout [f0..fN, f0..fN]
        frequencies = positions[..., None] * inv_freq
        embeddings = torch.cat((frequencies, frequencies), dim=-1)

        return embeddings.cos(), embeddings.sin()
