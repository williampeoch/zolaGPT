import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x / rms
        return self.weight * x


class CausalGroupedQueryAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_seq_len=240, dropout=0.1):
        super().__init__()

        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads

        self.q = nn.Linear(d_model, n_heads * self.head_dim)
        self.k = nn.Linear(d_model, n_kv_heads * self.head_dim)
        self.v = nn.Linear(d_model, n_kv_heads * self.head_dim)

        self.out_proj = nn.Linear(self.d_model, self.d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        )


    def forward(self, x):
        B, T, D = x.shape

        # 1. Linear projections
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        # q : (B, T, Hq*Dh) -> (B, T, Hq, Dh) -> (B, Hq, T, Dh)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # k/v : (B, T, Hkv*Dh) -> (B, T, Hkv, Dh) -> (B, Hkv, T, Dh)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Share K/V between query heads
        # k/v : (B, Hkv, T, Dh) -> (B, Hq, T, Dh)
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        # 3. Attention scores
        # q: (B, Hq, T, Dh)
        # k.transpose: (B, Hq, Dh, T)
        # q @ k.transpose -> (B, Hq, T, T)
        scores = q @ k.transpose(-1, -2)

        # 4. Scale
        scores = scores / math.sqrt(self.head_dim)

        # 5. Causal mask
        mask = self.causal_mask[:T, :T]
        scores = scores.masked_fill(~mask, float("-inf"))

        # 6. Softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.attn_dropout(attention_weights)

        # 7. Weighted sum of values
        # (B, Hq, T, T) @ (B, Hq, T, Dh) -> (B, Hq, T, Dh)
        out = attention_weights @ v

        # 8. Concatenate the heads
        # (B, Hq, T, Dh) -> (B, T, Hq, Dh) -> (B, T, D)
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, D)

        # 9. Final projection
        out = self.out_proj(out)
        out = self.resid_dropout(out)

        return out


class SwiGLU(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        hidden_dim = round(8 * d_model / 3)

        self.gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.value = nn.Linear(d_model, hidden_dim, bias=False)
        self.out = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate = F.silu(self.gate(x))
        value = self.value(x)
        mixed = gate * value
        return self.dropout(self.out(mixed))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_seq_len=240, dropout=0.1):
        super().__init__()

        self.ln1 = RMSNorm(d_model)
        self.attn = CausalGroupedQueryAttention(d_model=d_model, n_heads=n_heads, n_kv_heads=n_kv_heads, max_seq_len=max_seq_len, dropout=dropout)

        self.ln2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, dropout)

    def forward(self, x):

        # Attention + residual
        x = x + self.attn(self.ln1(x))

        # MLP + residual
        x = x + self.mlp(self.ln2(x))

        return x


class MinitGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_kv_heads, n_layers, max_seq_len=240, dropout=0.1):
        super().__init__()

        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = nn.Embedding(max_seq_len, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, n_kv_heads, max_seq_len, dropout) for _ in range(n_layers)]
        )

        # Final normalization
        self.ln_f = RMSNorm(d_model)

        # Projection to vocabulary
        self.lm_head = nn.Linear(d_model, vocab_size)


    def forward(self, idx, targets=None):
        B, T = idx.shape

        # Token embedding
        # (B, T) -> (B, T, D)
        tok_emb = self.token_embedding(idx)

        # Positions
        positions = torch.arange(T, device=idx.device)
        pos_emb = self.positional_encoding(positions) # (T, D)

        # Broadcasting
        # (B, T, D) + (T, D) -> (B, T, D)
        x = tok_emb + pos_emb

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final normalization
        x = self.ln_f(x)

        # Predict vocabulary logits
        # (B, T, D) -> (B, T, vocab_size)
        logits = self.lm_head(x)

        # loss
        loss = None

        if targets is not None:
            # logits
            # (B, T, V) -> (B*T, V)
            logits_flat = logits.reshape(B*T, self.vocab_size)

            # targets
            # (B, T) -> (B*T,)
            targets_flat = targets.reshape(B*T)

            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss


    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            # Keep only the context of the model
            idx_cond = idx[:, -self.max_seq_len:]

            # Forward
            logits, _ = self(idx_cond)

            # Prediction after the last token
            # (B, T, V) -> (B, V)
            logits = logits[:, -1, :]

            # Temperature
            logits = logits / temperature

            # Convert logits into probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample next token
            # (B, V) -> (B, 1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append it to the sequence
            # (B, T) + (B, 1) -> (B, T+1)
            idx = torch.cat([idx, next_token], dim=1)


        return idx


