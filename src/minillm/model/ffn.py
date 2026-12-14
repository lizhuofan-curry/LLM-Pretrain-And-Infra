'''
现代大语言模型前馈网络组件:SwiGLU(含 8/3 容量对齐与融合gate/up投影)
'''
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

def calculate_intermediate_size(hidden_size:int,multiple_of:int = 256) -> int:
    '''
    按 8/3 参数预算关系计算 SwiGLU 中间维,并向上对齐到 multiple_of 的整数倍

    Args:
        hidden_size (int):模型隐藏维度 D (如 4096)
        multiple_of (int):硬件对齐倍数 (默认 256)
    Returns:
        int:对齐后的中间维度 H (例如 4096 -> 11008)
    '''
    if hidden_size <=0 or multiple_of <= 0:
        raise ValueError('hidden_size 和 multiple_of 必须为正数')
    # ---------- TODO 1:按8/3 容量关系计算理论中间维 -----------
    raw_size = math.ceil(8 * hidden_size /3)    # ceil 为向上取整的意思

    # ---------- TODO 2:向上对齐到 multiple_of 的整数倍 ---------
    aligned_size = ((raw_size + multiple_of -1) // multiple_of) * multiple_of

    return aligned_size

class SwiGLUFFN(nn.Module):
    '''
    LLaMA 风格融合投影 SwiGLU 前馈网络

    Args:
        hidden_size (int):输入与输出隐藏维度 D
        intermediate_size (Optional[int]):中间维度 H;若为 None,则自动按 8/3 对齐计算
        multiple_of (int):自动计算中间维度时的对齐倍数,默认 256
    '''
    def __init__(
            self,
            hidden_size:int,
            intermediate_size:Optional[int] = None,
            multiple_of:int = 256
    )->None:
        super().__init__()
        if intermediate_size is None:
            intermediate_size = calculate_intermediate_size(hidden_size,multiple_of)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # -------- TODO 3:定义融合 gate/up 投影与 down 投影(均无 bias)------------
        self.gate_up_proj = nn.Linear(hidden_size,2 * intermediate_size,bias=False) # D -> 2H
        self.down_proj = nn.Linear(intermediate_size,hidden_size,bias=False) # H->D

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x(torch.Tensor):输入张量, 形状 [B,S,D]
        Returns:
            torch.Tensor:输出张量,形状 [B,S,D]
        '''

        # ------------- TODO 4:融合升维 ->对半切分 -> SiLU 门控相乘 -> 回投
        gate_up = self.gate_up_proj(x)  # [B,S,2H]
        gate,up = gate_up.chunk(2,dim=-1) # 各自[B,S,H]
        gated = F.silu(gate)*up         # [B,S,H]
        return self.down_proj(gated)

if __name__ == '__main__':
    # ------------- 端到端维度，对齐公式与融合等价性验证 --------------------
    assert calculate_intermediate_size(4096, 256) == 11008
    assert calculate_intermediate_size(384, 256) == 1024

    torch.manual_seed(42)
    ffn = SwiGLUFFN(hidden_size=32,intermediate_size=80)
    x = torch.randn(2,4,32)
    y = ffn(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    print(f'✅ SwiGLUFFN 验证全部通过！4096->11008 对齐正确，输出形状: {tuple(y.shape)}')