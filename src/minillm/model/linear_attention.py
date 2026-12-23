'''
线性注意力与固定形状递推状态账本
核心作用:
    使用正特征映射 relu(x)+1 替代 Softmax,利用矩阵乘法结合律把历史K/V累积为固定
    形状的联合状态 state[B,D,D_v]与归一化分母 normalizer[B,1,D]
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------ 组件1:正特征映射 phi(x) ----------------------
def positive_feature_map(x:torch.Tensor) -> torch.Tensor:
    '''
    将输入特征映射为严格大于0的同形张量,避免归一化分母为0
    Args:
        x:任意形状输入张量,通常为 [B,T,D]
    Returns:
        与 x 同形且所有元素严格 >0 的张量
    '''
    if x.numel() == 0:
        raise ValueError("输入张量不能为空")
    return F.relu(x) + 1.0


# ------------------------ 组件2:因果线性注意力(递归状态形式)----------------------
class LinearAttention(nn.Module):
    '''
    使用 Pytorch 行向量约定实现因果线性注意力递推扫描:
    state_t = state_{t-1}+phi(k_t)^T @ v_t [B,D,D_v]
    normalizer_t = normalizer_{t-1} + phi(k_t) [B,1,D]
    output_t = (phi(q_t)@state_t) / (phi(q_t) @ normalizer_t ^T)
    '''

    def forward(
        self,
        queries:torch.Tensor,
        keys:torch.Tensor,
        values:torch.Tensor
    ) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        '''
        按时间步 t 递推更新固定大小状态并计算因果输出
        Args:
            queries:[B,T,D] 查询向量 (行向量约定)
            keys:   [B,T,D] 键向量(与queries形状一致)
            values: [B,T,D_v]值向量(共享 B 和 T)
        Returns:
            outputs:[B,T,D_v]每一个时间步的归一化输出
            final_state: [B,D,D_v] 最终联合状态 S_T(形状与T无关)
            final_normalizer:[B,1,D] 最终归一化分母 z_T (形状与T无关)
        '''
        # ------------------ 步骤 1:输入契约校验 ----------------------
        if queries.ndim != 3 or values.ndim != 3:
            raise ValueError("queries、keys、values 必须是三维张量 [B, T, Dim]")
        if queries.shape != keys.shape:
            raise ValueError("queries 与 keys 形状必须完全一致")
        if queries.shape[0] != values.shape[0] or queries.shape[1] != values.shape[1]:
            raise ValueError("queries/keys 与 values 的批次 B 和长度 T 必须一致")
        if queries.shape[1] == 0:
            raise ValueError("序列长度 T 必须大于 0")
        bsz,seq_len,d_k = queries.shape   # B,T,D
        d_v = values.shape[-1]            # D_v

        # ------------------ 步骤 2:正特征映射 phi(Q),phi(K) ------------------
        q_feat = positive_feature_map(queries)  # [B,T,D]
        k_feat = positive_feature_map(keys)     # [B,T,D]

        # ------------------ 步骤3:初始化固定形状的递推状态 ---------------------
        # 注意下面两个张量的形状里面完全没有 seq_len(T)
        state = torch.zeros(bsz,d_k,d_v,device=values.device,dtype=values.dtype) # [B,D,D_v]
        normalizer = torch.zeros(bsz,1,d_k,device=values.device,dtype=values.dtype) # [B,1,D]
        outputs = []

        # ------------------ 步骤4:按 token 递推更新状态并读取输出 --------------------
        for t in range(seq_len):
            q_t = q_feat[:,t:t+1,:] # [B,1,D] 当前词查询
            k_t = k_feat[:,t:t+1,:] # [B,1,D] 当前词键
            v_t = values[:,t:t+1,:] # [B,1,D_v] 当前词值

            # 外积: k_t^T @ v_t -> [B,D,T] * [B,T,D_v] = [B,D,D_v]
            state = state + k_t.transpose(-1,-2)@v_t # [B,D,D_v]

            # 累加特征键(分母账本,不含 v_t)
            normalizer = normalizer + k_t # [B,1,D]

            # 用当前行向量 q_t 去读取分子与分母 
            numerator = q_t@state                       # [B,1,D]*[B,D,D_v]=[B,1,D_v]
            denominator = q_t@normalizer.transpose(1,2) # [B,1,D]*[B,D,1] = [B,1,1]
            out_t = numerator / denominator             # [B,1,D_v] 归一化加权平均
            outputs.append(out_t)  

        return torch.cat(outputs,dim=1),state,normalizer


# -------------- 端到端验证 --------------
if __name__ == "__main__":
    torch.manual_seed(42)
    attn = LinearAttention()

    # 1.验证固定状态形状不随序列长度 T 增长
    bsz, d_k, d_v = 2, 8, 4
    out_short, s_short, z_short = attn(
        torch.randn(bsz, 6, d_k),
        torch.randn(bsz, 6, d_k),
        torch.randn(bsz, 6, d_v),
    )
    out_long, s_long, z_long = attn(
        torch.randn(bsz, 60, d_k),
        torch.randn(bsz, 60, d_k),
        torch.randn(bsz, 60, d_v),
    )
    assert out_short.shape == (bsz, 6, d_v) and out_long.shape == (bsz, 60, d_v)
    assert s_short.shape == s_long.shape == (bsz, d_k, d_v)
    assert z_short.shape == z_long.shape == (bsz, 1, d_k)
    assert torch.isfinite(out_short).all() and torch.isfinite(out_long).all()

    state_bytes_short = (s_short.numel() + z_short.numel()) * s_short.element_size()
    state_bytes_long = (s_long.numel() + z_long.numel()) * s_long.element_size()
    assert state_bytes_short == state_bytes_long

    # 2. 验证前缀因果性：大幅修改最后一个 token，前面输出必须保持不变
    q = torch.randn(1, 4, d_k)
    k = torch.randn(1, 4, d_k)
    v = torch.randn(1, 4, d_v)
    orig_out, _, _ = attn(q, k, v)
    k_changed, v_changed = k.clone(), v.clone()
    k_changed[:, -1, :] += 100.0
    v_changed[:, -1, :] += 100.0
    changed_out, _, _ = attn(q, k_changed, v_changed)
    # 验证“因果性”（没有偷看未来）——确保模型在算前面的词时，完全看不到后面的词。
    assert torch.allclose(orig_out[:, :-1, :], changed_out[:, :-1, :], atol=1e-6)

    # 3. 验证非法输入会被拒绝
    try:
        attn(torch.ones(1, 2, 4), torch.ones(1, 2, 8), torch.ones(1, 2, 4))
        raise AssertionError("Q/K 维度不一致时应该报错")
    except ValueError:
        pass
    print(
        f"✅ 线性注意力递推状态验证通过！"
        f"T=6 状态字节={state_bytes_short}, T=60 状态字节={state_bytes_long}（完全不变）"
    )
    
