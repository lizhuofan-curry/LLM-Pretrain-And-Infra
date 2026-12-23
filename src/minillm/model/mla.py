'''
多头潜在注意力(MLA)机制最小验证
核心作用:
    1.计算同配置下 MHA/GQA/MLA 的单层 token KV cache 字节数
    2.演示单头内容分支的「重建路径」和「矩阵吸收路径」在数值上完全等价
    且吸收路径全程不生成带序列长度T的完整K/V张量
'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------------------- 组件1:KV Cache 单 token 字节数账本 ------------------
def cache_bytes_per_token(
        mode:str,
        num_heads:int,
        num_kv_heads:int,
        head_dim:int,
        latent_dim:int,
        rope_dim:int,
        dtype_bytes:int=2
) -> int:
    '''
    计算单层,单样本,单token需要保存的历史缓存字节数
    Args:
        mode:           'mha'/'gqa'/'mla'
        num_heads:       Query 头数
        num_kv_heads:    GQA 共享后的 KV 头数 (需整除 num_heads)
        head_dim:        每个头维度
        latent_dim:      MLA 低维内容潜在向量 c_t 的维度
        rope_dim:        MLA 共享 RoPE 位置分量 k_t^R 的维度
        dtype_bytes:     单个元素字节数(如BF16.FP16为2,FP32为4)
    Returns:
        单 token 缓存字节数(int)
    '''
    if min(num_heads, num_kv_heads, head_dim, latent_dim, rope_dim, dtype_bytes) <= 0:
        raise ValueError("所有维度和 dtype_bytes 必须是正整数")
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads 必须能被 num_kv_heads 整除")

    elements_by_mode = {
        'mha': 2*num_heads*head_dim,    # 全部都 K 和 V
        'gqa': 2*num_kv_heads*head_dim, # 共享 KV 头都 K 和 V
        'mla': latent_dim + rope_dim    # 低维内容状态 c_t + 位置分量
    }
    if mode not in elements_by_mode:
        raise ValueError(f"不支持的模式: {mode}")
    return elements_by_mode[mode] * dtype_bytes


# ------------------------ 组件2:单头 MLA内容分支(重建 vs 矩阵吸收) -----------------------
class SingleHeadMLAContent(nn.Module):
    '''
    对比同一组低维缓存 c_i 与投影权重下的两条等价计算路径:
    - reconstruct: 先解压 K = C @ W_UK,V = C @ W_UV,在算注意力 W_O
    - absorbed:    把 W_UK 吸收进 q,把 W_UV 吸收进 W_O,全程不物化完整 K/V
    '''
    def __init__(self,hidden_dim:int,latent_dim:int,head_dim:int):
        super().__init__()
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.w_uk = nn.Parameter(torch.randn(latent_dim, head_dim) * 0.1)    # [d_latent, d_h]
        self.w_uv = nn.Parameter(torch.randn(latent_dim, head_dim) * 0.1)    # [d_latent, d_h]
        self.w_o = nn.Parameter(torch.randn(head_dim, hidden_dim) * 0.1)     # [d_h, D]

    def forward_reconstruct(self, q_c: torch.Tensor, c_cache: torch.Tensor) -> torch.Tensor:
        '''
        重建路径：显式解压出 [B, T, d_h] 的 K 与 V。
        Args:
            q_c:     [B, 1, d_h]      当前词的内容查询
            c_cache: [B, T, d_latent] 历史低维潜在缓存 C
        Returns:
            output:  [B, 1, D]        输出向量
        '''
        k_c = c_cache @ self.w_uk                               # [B, T, d_h] 物化完整 K
        v_c = c_cache @ self.w_uv                               # [B, T, d_h] 物化完整 V
        scores = (q_c @ k_c.transpose(-1, -2)) * self.scale     # [B, 1, T]
        probs = F.softmax(scores, dim=-1)                       # [B, 1, T]
        out = probs @ v_c                                       # [B, 1, d_h]
        return out @ self.w_o                                   # [B, 1, D]

    # 吸收矩阵两次
    def forward_absorbed(self, q_c: torch.Tensor, c_cache: torch.Tensor) -> torch.Tensor:
        '''
        矩阵吸收路径：不生成完整的 K / V 张量，直接与低维缓存 c_cache 交互。
        Args:
            q_c:     [B, 1, d_h]      当前词的内容查询
            c_cache: [B, T, d_latent] 历史低维潜在缓存 C
        Returns:
            output:  [B, 1, D]        与重建路径数值等价的输出
        '''
        q_absorbed = q_c @ self.w_uk.transpose(-1, -2)          # [B, 1, d_latent] 吸收 W_UK
        scores = (q_absorbed @ c_cache.transpose(-1, -2)) * self.scale  # [B, 1, T]
        probs = F.softmax(scores, dim=-1)                       # [B, 1, T]
        latent_out = probs @ c_cache                            # [B, 1, d_latent] 先乘压缩包（消掉 T）
        w_uv_o = self.w_uv @ self.w_o                           # [d_latent, D] 可提前合并的固定权重
        return latent_out @ w_uv_o                              # [B, 1, D]

# -------------- 端到端验证 --------------
if __name__ == "__main__":
    # 1. 验证 ARCH-MLA Notebook 中的默认配置字节账本
    cfg = dict(
        num_heads=16,
        num_kv_heads=4,
        head_dim=64,
        latent_dim=256,
        rope_dim=32,
        dtype_bytes=2,
    )
    b_mha = cache_bytes_per_token("mha", **cfg)
    b_gqa = cache_bytes_per_token("gqa", **cfg)
    b_mla = cache_bytes_per_token("mla", **cfg)
    assert (b_mha, b_gqa, b_mla) == (4096, 1024, 576)

    # 2. 验证重建路径与矩阵吸收路径数值等价
    torch.manual_seed(42)
    bsz, seq_len, hidden_dim, latent_dim, head_dim = 2, 16, 128, 32, 64
    mla = SingleHeadMLAContent(hidden_dim, latent_dim, head_dim)
    q_c = torch.randn(bsz, 1, head_dim)
    c_cache = torch.randn(bsz, seq_len, latent_dim)
    y_rec = mla.forward_reconstruct(q_c, c_cache)
    y_abs = mla.forward_absorbed(q_c, c_cache)
    max_diff = (y_rec - y_abs).abs().max().item()
    assert y_rec.shape == y_abs.shape == (bsz, 1, hidden_dim)
    assert torch.allclose(y_rec, y_abs, atol=1e-6)
    print(
        f"✅ MLA 验证通过！单 token 缓存字节: MHA={b_mha}, GQA={b_gqa}, MLA={b_mla} "
        f"| 重建 vs 吸收 max_diff={max_diff:.2e}"
    )