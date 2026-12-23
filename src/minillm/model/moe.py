'''
现代大语言模型稀疏混合专家组件:MoE(TopKRouter + 容量接纳计划 + SparseMoEBlock)
约定:
1.Router 始终在 FP32 下计算完整专家概率 [B,T,E],便于后续接负载均衡辅助损失
2.截取 Top-K 后必须将 K 个权重重归一化至和为1，防止专家输出尺寸被人为缩小
3.超过 expert capacity 的溢出词元跳过该专家(增量保持为0),不改变输出张量形状[B,T,D]
'''
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.model.ffn import SwiGLUFFN

class TopKRouter(nn.Module):
    '''
    Top-K 稀疏门控路由器:为每个词元打分,保留完整概率并选出前K个专家
    Args:
        hidden_size(int):输入隐藏维度 D
        num_experts(int):路由专家总数 E
        top_k(int):每个词元激活的专家数量 K (1<=K<=E)
    '''
    def __init__(self,hidden_size:int,num_experts:int,top_k:int=2)->None:
        super().__init__()
        if hidden_size <= 0 or num_experts <= 0 or top_k <= 0:
            raise ValueError('hidden_size、num_experts 和 top_k 必须为正整数')
        if top_k > num_experts:
            raise ValueError(f'top_k ({top_k}) 不能大于 num_experts ({num_experts})')

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k

        # 分诊台线性层: D->E (通常无 bias)
        self.gate = nn.Linear(hidden_size,num_experts,bias=False)

    def forward(
            self,hidden_states:torch.Tensor
    ) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        '''
        Args:
            hidden_states(torch.Tensor):输入状态,形状 [B,T,D]
        Returns:
            tuple[Tensor,Tensor,Tensor]:
            - routing_probs:完整专家概率(FP32),形状 [B,T,E]
            - routing_weights:重归一化后的Top-K权重(与输入同 dtype),形状 [B,T,K]
            - selected_experts:选中的专家编号 (torch.long),形状 [B,T,K]
        '''
        # ----------------- 步骤1:升 FP32 计算全部专家原始分数与完整概率 -----------------
        logits = self.gate(hidden_states).float()    # [B,T,E]
        routing_probs = F.softmax(logits,dim=-1)        # [B,T,E],每行和为1

        # ----------------- 步骤2:选取概率最大的 Top-K 专家及编号 --------------------------
        topk_probs,selected_experts = torch.topk(routing_probs,k=self.top_k,dim=-1) # 各自[B,T,K]

        # ----------------- 步骤3:将截取的 K 个权重重新归一化至和为1 --------------------------
        routing_weights = topk_probs / topk_probs.sum(dim=-1,keepdim=True) # [B,T,K]
        return routing_probs, routing_weights.to(hidden_states.dtype), selected_experts

def build_capacity_plan(
        selected_experts:torch.Tensor,
        num_experts:int,
        capacity:int
)-> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    '''
    根据单专家容量上限计算接纳掩码,各专家负载与溢出计数

    Args:
        selected_experts(torch.Tensor):二维专家索引 [N,K] (N=B*T),dtype = torch.long
        num_experts(int):专家总数 E
        capacity(int):单个专家本轮最多接纳的分配槽位数
    Returns:
        tuple[Tensor, Tensor, Tensor]:
        - accepted_mask:布尔掩码 [N,K],True表示被接纳,False 表示溢出丢弃
        - expert_load:各专家需求总数 [E]
        - overflow_per_expert:各专家溢出数 [E]
    '''
    if selected_experts.ndim != 2 or selected_experts.dtype != torch.long:
        raise ValueError('selected_experts 必须是二维 torch.long 张量 [N, K]')
    if num_experts <= 0 or capacity <= 0:
        raise ValueError('num_experts 和 capacity 必须为正整数')
    if torch.any((selected_experts < 0) | (selected_experts >= num_experts)):
        raise ValueError('selected_experts 包含越界专家索引')

     # -------------- 步骤1: 统计每个专家的总需求次数 --------------
    expert_load = torch.bincount(selected_experts.flatten(), minlength=num_experts)  # [E]

      # -------------- 步骤2: 对每个专家按稳定顺序截取前 capacity 个位置 --------------
    # 先全设为False
    accepted_mask = torch.zeros_like(selected_experts, dtype=torch.bool)             # [N, K]
    for expert_idx in range(num_experts):
        positions = torch.nonzero(selected_experts == expert_idx, as_tuple=False)    # [load_i, 2]
        accepted = positions[:capacity]
        # 防止冷门专家没人选
        if accepted.numel() > 0:
            accepted_mask[accepted[:, 0], accepted[:, 1]] = True

    # -------------- 步骤3: 计算各专家溢出数量 --------------
    # .clamp_min(0)：凡是小于 0 的数（还有空位）统统拉成 0，只留下真正超载的正数
    overflow_per_expert = (expert_load - capacity).clamp_min(0)                      # [E]
    return accepted_mask, expert_load, overflow_per_expert

class SparseMoEBlock(nn.Module):
    '''
    稀疏混合专家前馈层(复用 SwiGLUFFN 作为路由专家,支持可选容量上限丢弃)
    Args:
        hidden_size(int):输入/输出隐藏维度 D
        num_experts(int):专家总数 E
        top_k(int):每 词元激活专家数 K
        expert_intermediate_size(Optional[int]):单个专家的中间维度 H;为None时按 8/3对齐
    '''
    def __init__(
            self,
            hidden_size:int,
            num_experts:int = 4,
            top_k:int = 2,
            expert_intermediate_size:Optional[int]=None,
    )->None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = TopKRouter(hidden_size,num_experts,top_k)
        # 复用本仓库 hand-written SwiGLUFFN,每个专家拥有独立参数
        self.experts = nn.ModuleList(
            [
                SwiGLUFFN(hidden_size,intermediate_size=expert_intermediate_size) for _ in range(num_experts)
            ]
        )

    def forward(
        self,
        hidden_states:torch.Tensor,
        capacity:Optional[int] = None
    )-> tuple[torch.Tensor,dict[str,torch.Tensor]]:
        '''
        Args:
            hidden_states(torch.Tensor):输入主状态,形状 [B,T,D]
            capacity(Optional[int]):单专家容量上限;为None时不丢弃全部接纳
        Returns:
            tuple[Tensor, dict[str, Tensor]]:
                - output:稀疏专家加权合并输出,形状 [B,T,D]
                - stats: 路由统计字典（含 routing_probs、expert_load、overflow_per_expert）
        '''
        batch_size,seq_len,hidden_size = hidden_states.shape

        # ----------------- 步骤1:路由打分,Top-K,选择与归一化 ------------------------------
        # MoE 根本不关心“哪句话、第几个词”：它和普通 FFN 一样，是每个词各自独立加工，不像 Attention 那样要算词与词之间的关系

        routing_probs,routing_weights,selected_experts = self.router(hidden_states)
        flat_x = hidden_states.reshape(-1,hidden_size) # [N,D]
        flat_weights = routing_weights.reshape(-1,self.top_k) # [N,K]
        flat_experts = selected_experts.reshape(-1,self.top_k)# [N,K]

        # ----------------- 步骤2:容量接纳检查(溢出词元跳过专家，增量保持 0) --------------------------
        if capacity is not None:
             accepted_mask, expert_load, overflow = build_capacity_plan(
                flat_experts, self.num_experts, capacity
            )
        else:
            # 不设置上限的情况
            accepted_mask = torch.ones_like(flat_experts, dtype=torch.bool)
            expert_load = torch.bincount(flat_experts.flatten(), minlength=self.num_experts)
            overflow = torch.zeros(self.num_experts, dtype=torch.long, device=hidden_states.device)

        # -------------- 步骤3: 按专家聚合已接纳词元并加权写回 --------------
        flat_output = torch.zeros_like(flat_x) # [N,D]
        # expert_idx:拿去比对编号，找出哪些词选中了这个编号
        # expert跑这个专家自己的SwiGLU前向
        for expert_idx,expert in enumerate(self.experts):
            # 生成匹配矩阵
            match_mask= (flat_experts == expert_idx)& accepted_mask
            # token_idx（行号):代表哪些词被分配给了当前0号专家,且没溢出
            # kth_slot（列号):代表0号专家在这两个词各自的Top-K里面排第几个，用它去查精确对应路由权重
            token_idx, kth_slot = torch.where(match_mask)
            # 如果这个专家这一轮至少被分配到了一个词再让他干活
            if token_idx.numel()>0:
                # n_acc意思是 number of accepted
                expert_out = expert(flat_x[token_idx]) # [n_acc,D]
                weights = flat_weights[token_idx,kth_slot].unsqueeze(-1) # [n_acc,1]
                flat_output[token_idx] += expert_out * weights

        output = flat_output.reshape(batch_size,seq_len,hidden_size) # [N,D]->[B,T,D]
        stats = {
            'routing_probs': routing_probs,
            'expert_load': expert_load,
            'overflow_per_expert': overflow,
        }
        return output,stats

if __name__ == '__main__':
    # -------------- 端到端路由、重归一化、容量溢出与专家聚合验证 --------------
    torch.manual_seed(42)
    B, T, D, E, K = 2, 6, 32, 4, 2
    x = torch.randn(B, T, D, requires_grad=True)

    # 1) Router 完整概率 FP32、Top-K 唯一性与重归一化验证
    router = TopKRouter(hidden_size=D, num_experts=E, top_k=K)
    probs, weights, indices = router(x)
    assert probs.shape == (B, T, E) and probs.dtype == torch.float32
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B, T), atol=1e-6)
    assert weights.shape == (B, T, K) and indices.shape == (B, T, K)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(B, T), atol=1e-6)
    assert ((indices >= 0) & (indices < E)).all()

    # 2) 容量接纳与溢出计数验证（故意让 0 号专家接收 4 次，容量设 2 -> 溢出 2）
    fake_selected = torch.tensor([[0, 1], [0, 2], [0, 3], [0, 1]], dtype=torch.long)
    acc_mask, load, overflow = build_capacity_plan(fake_selected, num_experts=4, capacity=2)
    assert load.tolist() == [4, 2, 1, 1]
    assert overflow.tolist() == [2, 0, 0, 0]
    assert int(acc_mask[:, 0].sum().item()) == 2  # 0 号专家只接纳前 2 个

    # 3) SparseMoEBlock 前向、容量丢弃不改形状与梯度连通验证
    moe = SparseMoEBlock(hidden_size=D, num_experts=E, top_k=K, expert_intermediate_size=64)
    out, stats = moe(x, capacity=4)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert stats['expert_load'].sum().item() == B * T * K
    out.sum().backward()
    assert torch.isfinite(x.grad).all()

    # 4) 非法配置拦截验证
    try:
        TopKRouter(hidden_size=D, num_experts=2, top_k=3)
    except ValueError:
        pass
    else:
        raise AssertionError('top_k > num_experts 应被拒绝')

    print(
        f'✅ MoE 验证全部通过！'
        f'expert_load={stats["expert_load"].tolist()}, overflow={stats["overflow_per_expert"].tolist()}'
    )