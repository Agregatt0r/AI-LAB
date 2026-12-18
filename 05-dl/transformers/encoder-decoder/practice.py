# Practice: minimal encoder block and decoder block in PyTorch.

import torch
import torch.nn as nn
import torch.nn.functional as F


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


class EncoderBlock(nn.Module):
    """Single-head encoder block: self-attention + FFN, pre-norm residuals."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model)
        )

    def attention(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        out = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
        return self.proj(out)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """Single-head decoder block: masked self-attn + cross-attn + FFN."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_proj = nn.Linear(d_model, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model)
        )

    def forward(self, y, enc):
        # masked self-attention
        q, k, v = self.qkv(self.norm1(y)).chunk(3, dim=-1)
        attn = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        y = y + self.proj(attn)
        # cross-attention: Q from decoder, K/V from encoder
        q = self.cross_q(self.norm2(y))
        k, v = self.cross_kv(enc).chunk(2, dim=-1)
        cross = F.scaled_dot_product_attention(q[None], k[None], v[None])[0]
        y = y + self.cross_proj(cross)
        # FFN
        y = y + self.ffn(self.norm3(y))
        return y


def main() -> None:
    torch.manual_seed(0)
    d_model, d_ff = 16, 64
    n_src, n_tgt = 5, 4
    src = torch.randn(n_src, d_model)
    tgt = torch.randn(n_tgt, d_model)

    section("1. Encoder block")
    enc_block = EncoderBlock(d_model, d_ff).eval()
    with torch.inference_mode():
        enc_out = enc_block(src)
    print("source:", tuple(src.shape), "-> encoder:", tuple(enc_out.shape))
    assert enc_out.shape == src.shape

    section("2. Decoder block with cross-attention")
    dec_block = DecoderBlock(d_model, d_ff).eval()
    with torch.inference_mode():
        dec_out = dec_block(tgt, enc_out)
    print("target:", tuple(tgt.shape), "| encoder:", tuple(enc_out.shape),
          "-> decoder:", tuple(dec_out.shape))
    assert dec_out.shape == tgt.shape

    section("3. Decoder causality: future targets cannot affect earlier outputs")
    tgt2 = tgt.clone()
    tgt2[-1] += torch.randn(d_model)  # change only the last target position
    with torch.inference_mode():
        out2 = dec_block(tgt2, enc_out)
    diff_past = (out2[:-1] - dec_out[:-1]).abs().max().item()
    diff_last = (out2[-1] - dec_out[-1]).abs().max().item()
    print(f"max change at earlier positions  : {diff_past:.2e}")
    print(f"max change at the changed position: {diff_last:.3e}")
    assert diff_past < 1e-5
    assert diff_last > 1e-5
    print("Causal mask keeps earlier positions unaffected by future tokens.")

    section("4. Encoder is permutation equivariant without positional encoding")
    perm = torch.tensor([2, 0, 4, 1, 3])
    with torch.inference_mode():
        out_perm = enc_block(src[perm])
    err = (out_perm - enc_out[perm]).abs().max().item()
    print(f"max |enc(src[perm]) - enc(src)[perm]| = {err:.2e}")
    assert err < 1e-4
    print("Encoder/decoder practice finished.")


if __name__ == "__main__":
    main()
