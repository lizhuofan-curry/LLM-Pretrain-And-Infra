'''
局部滑动窗口与规则块稀疏注意力（对应 hugging-infra Task 1 §4.3)
核心内容：
1.TODO 1:构造[L,L]局部因果滑动窗口布尔掩码
2.TODO 2:构造[L,L]规则块稀疏布尔掩码(支持奇数/非整除长度截断与因果过滤)
3.TODO 3:统计掩码的允许连接数,总连接数与连接密度
4.TODO 4:计算滑动窗口下远距离信息跨层传播所需的最小层数
5.SparseMaskAttention:在显式布尔掩码下运行注意力前向,验证窗口外 token 扰动对当前输出零影响
约定: 本仓库所有布尔注意力掩码统一使用 `True` 表示允许关注，`False` 表示遮蔽
'''
import math
from typing import Dict,List,Tuple,Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------- TODO 1:构造局部因果滑动窗口掩码 -------------------------
def build_local_causal_mask(seq_len:int,window_size:int) -> torch.Tensor:
    '''
    构造局部因果滑动窗口布尔掩码(True 表示允许关注,False 表示遮蔽)
    每个位置 q 只能看到自己及前面最多 window_size - 1 个位置:
     max(0,q - window_size + 1) <= k <= q 
    Args:
        seq_len(int):序列长度 L (必须>0)
        window_size(int):窗口大小 w(包含自身,必须>0)
    Returns:
        torch.Tensor(int):形状为 [L,L]的布尔掩码 (dtype=torch.bool)
    '''
    if seq_len <= 0:
        raise ValueError(f'seq_len 必须为正整数，当前为 {seq_len}')
    if window_size <= 0:
        raise ValueError(f'window_size 必须为正整数，当前为 {window_size}')

    q_idx = torch.arange(seq_len).unsqueeze(1)      # [L,1]查询行坐标
    k_idx = torch.arange(seq_len).unsqueeze(0)      # [1,L]键列坐标

    is_causal = k_idx <= q_idx                      # [L,L]不能看未来
    in_window = (q_idx - k_idx) < window_size       # [L,L]距离在窗口内

    return is_causal & in_window                    # [L,L]

# ---------------------- TODO 2:构造规则块稀疏掩码 -----------------------
def build_block_sparse_mask(
        seq_len:int,
        block_size:int,
        active_blocks:List[Tuple[int,int]],
        causal:bool = True,
) -> torch.Tensor:
    '''
    将块级坐标 (qb,kb) 映射为 token 级 [L,L] 布尔掩码,支持非整除/奇数长度截断与因果过滤
    Args:
        seq_len(int):序列长度 L (必须 >0)
        block_size(int):每个块包含的 token 数 B(必须 > 0)
        active_blocks(List[Tuple[int,int]]):允许访问的块坐标对列表[(qb,kb),....]
        causal(bool):是否强制叠加因果下三角过滤(默认 True,防止对角块或未来泄露未来信息)
    Returns:
        torch.Tensor,形状为[L,L]的布尔掩码 (dtype = torch.bool)
    '''
    if seq_len <= 0:
        raise ValueError(f'seq_len 必须为正整数，当前为 {seq_len}')
    if block_size <= 0:
        raise ValueError(f'block_size 必须为正整数，当前为 {block_size}')

    num_blocks = math.ceil(seq_len / block_size)            # 向上取整,兼容奇数/不能整除长度
    mask = torch.zeros((seq_len,seq_len),dtype=torch.bool)  # [L,L]

    for qb,kb in active_blocks:
        if not (0 <= qb < num_blocks and 0 <= kb < num_blocks):
            raise ValueError(
                f'块坐标 ({qb}, {kb}) 越界！当前块范围应为 [0, {num_blocks - 1}]'
            )

        # 末尾不足一整块时自动截断到 seq_len
        q_start = qb * block_size
        q_end = min((qb+1)*block_size,seq_len)
        k_start = kb * block_size
        k_end = min((kb+1)* block_size,seq_len)

        mask[q_start:q_end,k_start:k_end] = True

    if causal:
        # 无论传入了哪些块（包含对角块内部或未来块），最终都不允许绕过因果过滤
        causal_tril = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))  # [L, L]
        mask = mask & causal_tril

    return mask #[L,L]

# ------------------------ TODO 3:计算连接账本与密度 --------------------------、
def summarize_access(mask:torch.Tensor) -> Dict[str,Union[int,float]]:
    '''
    统计 [L,L] 布尔注意力掩码的理论连接账本
    Args:
        mask(torch.Tensor):形状为 [L,L] 的布尔掩码(True 表示允许关注)
    Returns:
        Dict[str,Union[int,float]]:包含允许连接数,全矩阵总连接数,全矩阵密度与因果下三角内密度
    '''
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
        raise ValueError(f'mask 必须是二维方阵 [L, L]，当前形状为 {tuple(mask.shape)}')
    if mask.dtype != torch.bool:
        raise ValueError(f'mask 必须是 torch.bool 类型，当前为 {mask.dtype}')

    seq_len = mask.shape[0]
    allowed = int(mask.sum().item())       
    total = int(mask.numel())       # L * L
    causal_total = seq_len * (seq_len + 1) // 2 # 下三角连接总数

    return {
        'allowed': allowed,
        'total': total,
        'density': allowed / total,
        'causal_density': allowed / causal_total,
    }

# -------------- TODO 4:估算局部滑窗最少传播层数 ----------------------------
def min_local_propagation_layers(distance:int,window_size:int) -> Union[int,float]:
    '''
    估算局部滑动窗口下,距离为 distance 的两个 token 之间传递信息所需的最少层数

    每层最多向前多看 (window_size - 1)步,因此:
    - distance == 0 -> 0层 (自己看自己)
    - window_size == 1 且 distance > 0 -> math.inf (每层只看自己,信息无法跨位置传播)
    - 其余情况 -> ceil(distance / (window_size - 1))
    Args:
        distance(int):两个 token 的位置距离 d(必须 >= 0)
        window_size(int):滑动窗口大小 w(必须 >= 1)
    Returns:
        Union[int, float]: 最少传播层数（不可达时返回 math.inf)
    '''
    if distance < 0:
        raise ValueError(f'distance 必须 >= 0，当前为 {distance}')
    if window_size < 1:
        raise ValueError(f'window_size 必须 >= 1，当前为 {window_size}')

    if distance == 0:
        return 0
    if window_size == 1:
        return math.inf

    return math.ceil(distance / (window_size - 1))

# ------------------------ 组件5:基于显式布尔掩码的精简多头注意力 ---------------------
class SparseMaskAttention(nn.Module):
    '''
    接收显式 [L, L] 布尔访问掩码的精简多头注意力模块（教学验证版）。
    注意:显式布尔掩码在通用 SDPA / 朴素矩阵上仍会计算完整 [L,L] 分数
    主要用于验证“访问范围语义”;真正的稀疏提速依赖专用块稀疏内核(如 Flash/FlexAttention)
    '''
    def __init__(self,d_model:int,num_heads:int)->None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f'd_model({d_model}) 必须能被 num_heads({num_heads}) 整除')

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self,x:torch.Tensor,attn_mask:torch.Tensor) -> torch.Tensor:
        '''
         Args:
            x (torch.Tensor): 输入隐状态，形状 [B, L, D]。
            attn_mask (torch.Tensor): 布尔访问掩码，形状 [L, L]，True 表示允许关注。
        Returns:
            torch.Tensor: 输出隐状态，形状 [B, L, D]。
        '''
        bsz, seq_len, _ = x.shape                       # [B, L, D]
        if attn_mask.shape != (seq_len, seq_len) or attn_mask.dtype != torch.bool:
            raise ValueError(f'attn_mask 必须为形状 [{seq_len}, {seq_len}] 的 bool 张量')
        # 1. 线性投影并拆分多头: [B, L, D] -> [B, H, L, head_dim]
        q = self.w_q(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        # 2. 计算缩放点积分数: [B, H, L, L]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

         # 3. 用布尔掩码遮蔽不允许访问的位置（False -> -inf）
        scores = scores.masked_fill(~attn_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # 4. Softmax 归一化并加权求和（若整行全 False，softmax 会出 NaN，用 nan_to_num 兜底）
        weights = F.softmax(scores, dim=-1)             # [B, H, L, L]
        weights = torch.nan_to_num(weights, nan=0.0)
        out = torch.matmul(weights, v)                  # [B, H, L, head_dim]

        # 5. 合并多头并输出投影: [B, H, L, head_dim] -> [B, L, D]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.w_o(out)                            # [B, L, D]

# -------------- 端到端维度与功能验证 --------------
if __name__ == '__main__':
    torch.manual_seed(42)

    # 1. 验证 TODO 1: 局部因果滑窗掩码 (L=6, w=3)
    local_mask = build_local_causal_mask(seq_len=6, window_size=3)
    assert local_mask.shape == (6, 6) and local_mask.dtype == torch.bool
    assert bool(local_mask[0, 1]) is False              # 不能看未来
    assert bool(local_mask[5, 2]) is False              # 超出窗口 (5 - 2 = 3 >= w)
    assert bool(local_mask[5, 3]) is True               # 窗口边界内 (5 - 3 = 2 < w)

    # 2. 验证 TODO 2: 规则块稀疏掩码（含奇数长度 L=7 截断 + 拦截未来块）
    # L=7, block_size=2 -> 共 4 个块：[0,1], [2,3], [4,5], [6]
    # 故意传入未来块 (0, 2)，验证 causal=True 时绝不泄露未来
    active_blocks = [(0, 0), (1, 1), (2, 1), (2, 2), (3, 0), (3, 3), (0, 2)]
    block_mask = build_block_sparse_mask(
        seq_len=7, block_size=2, active_blocks=active_blocks, causal=True
    )
    assert block_mask.shape == (7, 7)
    assert bool(block_mask[0, 4]) is False              # 未来块 (0, 2) 被因果过滤拦截
    assert bool(block_mask[0, 1]) is False              # 对角块 (0, 0) 内右上角同样被拦截
    assert bool(block_mask[6, 0]) is True               # 远程块 (3, 0) 生效（Attention Sink 捷径）
    assert bool(block_mask[6, 6]) is True               # 奇数末尾单 token 块 (3, 3) 正确截断生效

    # 3. 验证 TODO 3: 连接账本对比（L=8）
    dense_8 = build_local_causal_mask(seq_len=8, window_size=8)
    local_8 = build_local_causal_mask(seq_len=8, window_size=3)
    block_8 = build_block_sparse_mask(
        seq_len=8,
        block_size=2,
        active_blocks=[(0, 0), (1, 1), (2, 1), (2, 2), (3, 0), (3, 3)],
        causal=True,
    )
    s_dense = summarize_access(dense_8)
    s_local = summarize_access(local_8)
    s_block = summarize_access(block_8)
    assert s_dense['allowed'] == 36                     # 8*9/2 = 36
    assert s_local['allowed'] == 21                     # 1+2+3+3+3+3+3+3 = 21
    assert s_block['allowed'] == 20                     # 3+3+7+7 = 20

    # 4. 验证 TODO 4: 局部滑窗最少传播层数
    assert min_local_propagation_layers(0, 3) == 0
    assert min_local_propagation_layers(6, 3) == 3      # 每层传 2 步，ceil(6/2) = 3
    assert math.isinf(min_local_propagation_layers(4, 1))

    # 5. 验证 SparseMaskAttention 前向 + 窗口外零泄露
    attn = SparseMaskAttention(d_model=16, num_heads=4)
    x = torch.randn(2, 6, 16)                           # [B=2, L=6, D=16]
    y1 = attn(x, local_mask)                            # [2, 6, 16]
    assert y1.shape == (2, 6, 16) and not torch.isnan(y1).any()
    # 篡改位置 0 的输入；由于 w=3，位置 5 只能看到 {3, 4, 5}，输出必须完全不受影响
    x_perturbed = x.clone()
    x_perturbed[:, 0, :] += 100.0
    y2 = attn(x_perturbed, local_mask)
    max_diff_pos5 = (y1[:, 5, :] - y2[:, 5, :]).abs().max().item()
    assert max_diff_pos5 == 0.0, f'窗口外信息发生泄露！max_diff={max_diff_pos5}'

    print(
        f'✅ 稀疏注意力验证通过！L=8 允许连接数: \n'
        f'稠密={s_dense["allowed"]}({s_dense["density"]:.1%}), \n'
        f'滑窗w=3={s_local["allowed"]}({s_local["density"]:.1%}), \n'
        f'块稀疏={s_block["allowed"]}({s_block["density"]:.1%}) | \n'
        f'窗口外扰动 diff={max_diff_pos5:.1e}'
    )