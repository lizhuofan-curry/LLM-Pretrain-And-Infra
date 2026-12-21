'''
现代大语言模型注意力组件:MHA / GQA / MQA(支持 KV Cache 与布尔掩码全遮蔽安全保护)
接口约定:
1.attention_mask 为 torch.bool 张量,True 表示允许访问,False 表示屏蔽
2.KV Cache 始终保存为拓展的 H_kv 组头,仅在当前注意力计算时临时 repeat_kv
3.整行全被屏蔽(例如全 PAD 样本)时,前向输出与反向梯度均保证有限无 NaN
'''

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

def repeat_kv(hidden_states:torch.Tensor,n_rep:int)->torch.Tensor:
    '''
    将 KV 张量从 [B,H_kv,S_k,D] 临时拓展到 [B,H_kv * n_rep,S_k,D] 以对齐 Q 头数
    Args:
        hidden_states(torch.Tensor):未拓展的 K 或 V,形状 [B,H_kv,S_k,D]
        n_rep(int):每组 KV 需要服务的 Query 头数量 (H // H_kv)
    Returns:
        torch.Tensor:拓展后的 K 或 V,形状 [B,H,S_k,D]    
    '''
    batch_size,num_kv_heads,seq_len,head_dim = hidden_states.shape
    if n_rep == 1:
        # MHA 场景下 H == H_kv,无需拓展直接返回
        return hidden_states

    # [B,H_kv,S_k,D] -> [B,H_kv,1,S_k,D] -> expend[B,H_kv,n_rep,S_k,D]
    expended = hidden_states.unsqueeze(2).expand(batch_size, num_kv_heads, n_rep, seq_len, head_dim)
    # 合并 1,2 维度得到 [B,H_kv*n_rep,S_k,D]
    return expended.reshape(batch_size, num_kv_heads * n_rep, seq_len, head_dim)

def build_bool_causal_mask(
        q_len:int,
        k_len:int,
        device:Optional[torch.device] = None,
) -> torch.Tensor:
    '''
    构造布尔因果掩码(True 表示允许访问),同时支持 Prefill (q_len == k_len) 与Decode (q_len < k_len)
    Args:
        q_len(int):本轮查询长度 S_q
        k_len(int):可读键总长度 S_k(历史缓存长度 + S_q)
        device(Optional[torch.device]):目标设备
    Returns:
        torch.Tensor:布尔掩码,形状[1,1,S_q,S_k],True 为允许访问
    '''
    if q_len > k_len:
         raise ValueError(f'q_len ({q_len}) 不能大于 k_len ({k_len})')
    # 本轮查询对应的全局下标: [k_len- q_len , ....,k_len - 1]
    # unsqueeze(1) 变竖条、unsqueeze(0) 变横条，一比较就广播成二维表
    # 起点写 k_len - q_len 是为了给新进来的词贴上正确的全局位置编号
    q_pos = torch.arange(k_len-q_len,k_len,device=device).unsqueeze(1) # [S_q,1]
    k_pos = torch.arange(k_len,device=device).unsqueeze(0)  #[1,S_k]
    # 仅允许访问 j <= i 的历史与当前位置
    return (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)   # [1,1,S_q,S_k] 

class GroupedQueryAttention(nn.Module):
    '''
    支持 MHA / GQA / MQA 的分组查询注意力(无 bias 线性投影,含紧凑 KV Cache)
    Args:
        hidden_size(int):模型隐藏维度 D_model
        num_heads(int):Query 查询头数 H
        num_kv_heads (Optional[int]):KV 头数 H_kv;为 None时默认等于H(退化为MHA)
    '''
    def __init__(
            self,
            hidden_size:int,
            num_heads:int,
            num_kv_heads:Optional[int] = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_heads <= 0:
            raise ValueError('hidden_size 和 num_heads 必须为正整数')
        if hidden_size % num_heads != 0:
            raise ValueError(f'hidden_size ({hidden_size}) 必须能被 num_heads ({num_heads}) 整除')

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads

        if self.num_kv_heads <=0 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f'num_heads ({self.num_heads}) 必须能被 num_kv_heads ({self.num_kv_heads}) 整除'
            )

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = hidden_size // num_heads

        # --------------- 组件1:Q/K/V/O 投影(K/V 按 H_kv输出) --------------
        self.q_proj = nn.Linear(hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=False)

    def forward(
                    self,
                    x:torch.Tensor,
                    attention_mask:Optional[torch.Tensor] = None,
                    kv_cache:Optional[tuple[torch.Tensor,torch.Tensor]] = None
            ) -> tuple[torch.Tensor,tuple[torch.Tensor,torch.Tensor]]:
                '''
                Args:
                    x(torch.Tensor):当前输入主状态,形状 [B,S_q,D_model]
                    attention_mask (Optional[torch.Tensor]):布尔掩码,True 表示允许访问,形状需可广播到 [B,H,S_q,S_k]
                    kv_cache (Optional[tuple[Tensor, Tensor]]):历史缓存(k_cache,v_cache),形状各为 [B,H_kv,S_cached(缓存里面已经攒了多少个词),head_dim]
                Returns:
                    tuple[Tensor, tuple[Tensor, Tensor]]:
                    - output:注意力子层输出,形状 [B,S_q,D_model]
                    - new_kv_cache:追加后到未扩展缓存,形状各为[B,H_kv,S_k,head_dim]
    
                '''
                batch_size,q_len,_ = x.shape
                # ---------------- 步骤1:线性投影并按 Q/KV 头数分别拆分 ------------------------
                xq = self.q_proj(x).reshape(batch_size,q_len,self.num_heads,self.head_dim).transpose(1,2) # [B,H,S_q,D]
                xk = self.k_proj(x).reshape(batch_size,q_len,self.num_kv_heads,self.head_dim).transpose(1,2) # [B.H_kv,S_q,D]
                xv = self.v_proj(x).reshape(batch_size,q_len,self.num_kv_heads,self.head_dim).transpose(1,2) # [B,H_kv,S_q,D]

                # ------------------ 步骤2:沿序列维度拼接旧缓存，并先保存为拓展版 ---------------------
                if kv_cache is not None:
                     k_cache,v_cache = kv_cache
                     xk = torch.cat([k_cache,xk],dim=2) # [B,H_kv,S_k,D]
                     xv = torch.cat([v_cache,xv],dim=2) # [B,H_kv,S_k,D]

                # 必须在 repeat_kv 之前存档,否则 GQA 的缓存会被放大会 MHA 大小
                # 传给下一轮，复制后就起不到优化显存的作用了
                new_kv_cache = (xk,xv)

                # ----------------- 步骤3:仅在当前的注意力计算临时拓展 KV 头 -----------------
                xk_rep = repeat_kv(xk,self.num_queries_per_kv) # [B,H,S_k,D]
                xv_rep = repeat_kv(xv,self.num_queries_per_kv) # [B,H,S_k,D]

                # ------------------ 步骤4:缩放点积 + 布尔掩码(含全遮蔽防NaN) ----------------------
                scores = torch.matmul(xq,xk_rep.transpose(2,3))/math.sqrt(self.head_dim) # [B,H,S_q,D] * [B,H,D,S_k] = [B,H,S_q,S_k]

                if attention_mask is not None:
                    if attention_mask.dtype != torch.bool:
                           raise TypeError('attention_mask 必须为 torch.bool（True 表示允许访问）')

                    # 广播到与 scores 相同的 [B, H, S_q, S_k]，便于统一检查整行是否全为 False
                    # 先拓展成score的形状
                    expend_mask = attention_mask.expand_as(scores)
                    # 沿着最后一维看这一行里有没有哪怕一个True，然后用～来进行布尔取反，只有整行全被屏蔽的才是True
                    all_masked = ~expend_mask.any(dim=-1,keepdim = True) # [B,H,S_q,1]

                    #  先屏蔽不允许位置;对全遮蔽行临时置 0 防止 softmax(-inf) 产生 NaN
                    # 把原来是 False的格子全部填成 -inf
                    scores = scores.masked_fill(~expend_mask,float('-inf'))
                    # 只把整行全屏蔽临时改成 0.0
                    scores = scores.masked_fill(all_masked,0.0)
                    probs = F.softmax(scores,dim=-1)    # [B,H,S_q,S_k]
                    # 不加这行的话，它还是会拿着 1/3 权重去乱加 V；清零后输出严格是 0，且反向梯度安全有限
                    probs = probs.masked_fill(all_masked,0.0) # 全遮蔽行输出严格归零
                else:
                     probs = F.softmax(scores,dim=-1)


                # ------------------ 步骤5:加权聚合 V,合并多头并经 o_proj 融合 --------------------
                output = torch.matmul(probs,xv_rep) # [B,H,S_q,D]
                output = output.transpose(1,2).reshape(batch_size,q_len,self.hidden_size) # [B,S_q,D_model]
                return self.o_proj(output),new_kv_cache

if __name__ == '__main__':
     # ------------------------ 端到端契约与机制验证 -----------------------
    torch.manual_seed(42)
    B, S, D_MODEL, H = 2, 16, 128, 4
    x = torch.randn(B, S, D_MODEL)
    # 这里相当于是 Prefill
    mask = build_bool_causal_mask(S, S)

    # 1.MHA / GQA / MQA 输出形状与未拓展 KV Cache 头数检查
    cache_bytes = {}
    for name,h_kv in (('MHA',4),('GQA',2),('MQA',1)):
        attn = GroupedQueryAttention(D_MODEL,num_heads=H,num_kv_heads=h_kv)
        out,(kc,vc) = attn(x,attention_mask = mask)
        assert out.shape == x.shape and torch.isfinite(out).all()
        assert kc.shape == (B, h_kv, S, D_MODEL // H)
        assert vc.shape == kc.shape
        cache_bytes[name] = kc.numel() * kc.element_size() + vc.numel() * vc.element_size()

    assert cache_bytes['GQA'] * 2 == cache_bytes['MHA']
    assert cache_bytes['MQA'] * 4 == cache_bytes['MHA']

    # 2.Prefill + Decode 单步解码与完整前向等价性验证
    gqa = GroupedQueryAttention(D_MODEL,num_heads=H,num_kv_heads=2)
    prefill_len = 5
    full_out,_ = gqa(x[:,:prefill_len],attention_mask = build_bool_causal_mask(prefill_len,prefill_len))
    _,cache = gqa(x[:,:prefill_len-1],attention_mask = build_bool_causal_mask(prefill_len-1,prefill_len-1))
    decode_out, new_cache = gqa(x[:, prefill_len - 1:prefill_len],attention_mask=build_bool_causal_mask(1, prefill_len),kv_cache=cache,)
    assert new_cache[0].shape == (B, 2, prefill_len, D_MODEL // H)
    assert torch.allclose(full_out[:, -1:], decode_out, atol=1e-5, rtol=1e-4)

    # 3.因果隔离验证:大幅修改未来词元，位置 0 输出不变
    changed = x.clone()
    changed[:,1:] += 1000.0
    orig_out,_ = gqa(x,attention_mask = mask)
    chg_out,_ = gqa(changed,attention_mask = mask)
    assert torch.allclose(orig_out[:, :1], chg_out[:, :1], atol=1e-5, rtol=1e-4)

    # 4.全遮蔽行边界验证 (前向与反向均无 NaN)

    # 1) 造一份需要追踪梯度的假输入，形状 [B, S, D_MODEL]
#   # requires_grad=True 意思是“等会我要检查反向传播回来的梯度干不干净”
    x_grad = torch.randn(B, S, D_MODEL, requires_grad=True)
    # 2) 造一张“全都不让看”的布尔掩码：全 0 转 bool 后就是全 False
    #    形状 [B, 1, S, S]，所有行、所有列都被遮蔽
    all_false_mask = torch.zeros(B, 1, S, S, dtype=torch.bool)
    # 3) 送进 gqa 跑一次前向
    out_zero, _ = gqa(x_grad, attention_mask=all_false_mask)
    # 4) 检查前向结果两点：
    #    - torch.isfinite(...).all()：所有元素都是正常有限数（没有 NaN 或 Inf）
    #    - torch.equal(out_zero, torch.zeros_like(out_zero))：既然一个词都不让看，输出必须严格等于全 0
    assert torch.isfinite(out_zero).all() and torch.equal(out_zero, torch.zeros_like(out_zero))
    # 5) 凑一个标量（sum）触发一次反向传播
    out_zero.sum().backward()
    assert torch.isfinite(x_grad.grad).all()

     # 5) 非法配置拦截验证
    for bad_args in ((130, 4, 2), (128, 3, 1), (128, 4, 3)):
        try:
            GroupedQueryAttention(*bad_args)
        except ValueError:
            continue
        raise AssertionError(f'非法配置未被拒绝: {bad_args}')

    print(
        f'✅ GroupedQueryAttention 验证全部通过！'
        f'KV Cache 字节: MHA={cache_bytes["MHA"]}, GQA={cache_bytes["GQA"]}, MQA={cache_bytes["MQA"]}'
    )