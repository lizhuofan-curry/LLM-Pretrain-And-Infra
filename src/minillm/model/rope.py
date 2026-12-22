'''
现在大语言模型旋转位置编码组件:RoPE(Rotary Position Embedding)
约定:
1. head_dim(D)必须为正偶数,相邻两维构成一个二维旋转平面
2.内部统一升至 FP32 复数运算,输出恢复输入 dtype 与形状
3.兼容 MHA 与 GQA (允许 Q 与 K 拥有不同的注意力头数 H != H_kv)
'''
import torch

def precompute_freqs_cis(dim:int,end:int,theta:float=10000.0) -> torch.Tensor:
    '''
    预计算位置与通道对对应的单位复数旋转因子表
    Args:
        dim(int):单头特征维度 head_dim(必须为正整数)
        end(int):最大序列长度 S_max(必须为正整数)
        theta(float):基频参数,默认 10000.0
    Returns:
        torch.Tensor:复数旋转因子表,形状[end,dim//2](dtype 为 complex64)
    '''
    if dim<= 0 or dim % 2 != 0 or end <=0 or theta <= 0:
         raise ValueError('dim 必须为正偶数，end 和 theta 必须为正数')

    # ----------------- 步骤1:计算各通道对的旋转频率(高频->低频) ------------------
    pair_indices = torch.arange(0,dim,2,dtype=torch.float32) # [D/2] 如 [0,2,4,....]
    inv_freq = 1.0 / (theta ** (pair_indices / dim))         # [D/2]

    # ----------------- 步骤2:位置与频率外积得到角度表 [S,D/2] --------------------
    positions = torch.arange(end,dtype=torch.float32)   # [S]
    angles = torch.outer(positions,inv_freq)            # [S,D/2]

    # ----------------- 步骤3:转为单位模复数 e^(i*angle) = cos + i*sin ---------------------
    # 把每个旋转角度提前打包成“复数版旋转指令”，存成一张查表返回
    # torch.polar(长度, 角度) 会按极坐标生成复数，长度全部设为1，因为我们只想转方向
    return torch.polar(torch.ones_like(angles),angles) # [S,D/2]

def reshape_for_broadcast(freqs_cis:torch.Tensor,x_complex:torch.Tensor) -> torch.Tensor:
    '''
     将 [S,D/2] 频率表拓展为 [1,S,1,D/2],以广播到 [B,S,H,D/2]
     Args:
        freq_cis(torch.Tensor):复数旋转因子表,形状 [S,D/2]
        x_complex(torch.Tensor):复数形式的 Q或K,形状 [B,S,H,D/2]
    Returns:
        torch.Tensor:可广播的复数频率表,形状 [1,S,1,D/2]
    '''
    if x_complex.ndim != 4:
         raise ValueError('复数 Q/K 必须是四维张量 [B, S, H, D/2]')
    if freqs_cis.shape != (x_complex.shape[1], x_complex.shape[-1]):
        raise ValueError(
            f'频率表形状 {tuple(freqs_cis.shape)} 与 (S, D/2)={(x_complex.shape[1], x_complex.shape[-1])} 不匹配'
        )
    return freqs_cis.view(1,x_complex.shape[1],1,x_complex.shape[-1])

def apply_rotary_emb(
        xq:torch.Tensor,
        xk:torch.Tensor,
        freqs_cis:torch.Tensor
) -> tuple[torch.Tensor,torch.Tensor]:
    '''
    对 Query 与 Key 施加同一位置旋转 (兼容 GQA 允许 H_q != H_kv)
    Args:
        xq(torch.Tensor):Query 张量,形状 [B,S,H_q,D]
        xk(torch.Tensor):Key 张量,形状 [B,S,H_k,D]
        freqs_cis (torch.Tensor):复数旋转因子表,形状 [S,D/2]
    Returns:
        tuple[Tensor,Tensor]:旋转后的 (xq_out,xk_out),形状与 dtype 均与输入一致
    '''
    if xq.ndim != 4 or xk.ndim != 4:
        raise ValueError('xq 与 xk 必须是四维张量 [B, S, H, D]')
    if xq.shape[0] != xk.shape[0] or xq.shape[1] != xk.shape[1] or xq.shape[-1] != xk.shape[-1]:
        raise ValueError('xq 与 xk 的 B、S、head_dim 必须一致（允许头数 H 不同以支持 GQA）')
    if xq.shape[-1] % 2 != 0:
        raise ValueError('head_dim 必须为偶数才能两两配对旋转')

    # ---------------------- 步骤1:升 FP32 并将相邻两维转为复数 [B,S,H,D/2] -------------------
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1],-1,2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # --------------------- 步骤2:对齐设备与数据类型并广播到 [1,S,1,D/2] -----------------------
    freqs = reshape_for_broadcast(freqs_cis,xq_complex).to(device=xq_complex.device,dtype=xq_complex.dtype)

    # --------------------- 步骤3:复数乘法执行旋转,还原实数并恢复输入 dtype ------------------------
    xq_out = torch.view_as_real(xq_complex * freqs).flatten(-2).to(xq.dtype)
    xk_out = torch.view_as_real(xk_complex * freqs).flatten(-2).to(xk.dtype)
    return xq_out,xk_out

if __name__ == '__main__':
    # -------------------- 端到端旋转性质,相对位置与契约验证 ------------------------
    torch.manual_seed(42)

     # 1) 频率表形状与首位置不旋转检查
    freqs = precompute_freqs_cis(dim=8, end=12)
    assert freqs.shape == (12, 4) and freqs.is_complex()
    assert torch.allclose(freqs[0], torch.ones(4, dtype=freqs.dtype))

    # 2) MHA 旋转保模长验证
    xq = torch.randn(2, 12, 4, 8)
    xk = torch.randn(2, 12, 4, 8)
    q_rot, k_rot = apply_rotary_emb(xq, xk, freqs)
    assert q_rot.shape == xq.shape and k_rot.shape == xk.shape
    assert torch.allclose(torch.linalg.vector_norm(q_rot, dim=-1), torch.linalg.vector_norm(xq, dim=-1), atol=1e-5)
    assert torch.allclose(torch.linalg.vector_norm(k_rot, dim=-1), torch.linalg.vector_norm(xk, dim=-1), atol=1e-5)

    # 3) 相对位置不变性验证: (位置 1, 位置 3) 与 (位置 5, 位置 7) 点积应完全相等
    base_q = torch.randn(1, 1, 1, 8)
    base_k = torch.randn(1, 1, 1, 8)
    q_all = base_q.expand(1, 12, 1, 8).clone()
    k_all = base_k.expand(1, 12, 1, 8).clone()
    qa, ka = apply_rotary_emb(q_all, k_all, freqs)
    dot_1_3 = (qa[0, 1, 0] * ka[0, 3, 0]).sum()
    dot_5_7 = (qa[0, 5, 0] * ka[0, 7, 0]).sum()
    assert torch.allclose(dot_1_3, dot_5_7, atol=1e-5)

    # 4) GQA 头数不同 + FP16 dtype 保持 + 位置 0 不旋转检查
    q_gqa = torch.ones(1, 3, 4, 4, dtype=torch.float16)
    k_gqa = torch.ones(1, 3, 2, 4, dtype=torch.float16)
    freqs_small = precompute_freqs_cis(dim=4, end=3)
    qg_out, kg_out = apply_rotary_emb(q_gqa, k_gqa, freqs_small)
    assert qg_out.dtype == torch.float16 and kg_out.dtype == torch.float16
    assert torch.allclose(qg_out[:, 0], q_gqa[:, 0])
    assert not torch.allclose(qg_out[:, 1], q_gqa[:, 1])

     # 5) 奇数 head_dim 拦截验证
    try:
        apply_rotary_emb(torch.randn(1, 2, 1, 3), torch.randn(1, 2, 1, 3), freqs_small[:2])
    except ValueError:
        pass
    else:
        raise AssertionError('奇数 head_dim 应被拒绝')
    print(
        f'✅ RoPE 验证全部通过！dot(1,3)={dot_1_3.item():.6f}, dot(5,7)={dot_5_7.item():.6f}（相对距离均为 2）'
    )