'''
语言模型损失归约模块
约定:返回有效目标词元的损失总和与有效词元个数，便于微批次梯度累积精确加权归一
'''

import torch
import torch.nn.functional as F

def compute_token_loss_sum(
        logits:torch.Tensor,
        labels:torch.Tensor,
        ignore_index:int = -100,
    # 损失总和身上带着 Pytorch的反向传播计算图，必须是Tensor形式    
)-> tuple[torch.Tensor,int]:
    '''
    计算有效目标词元的交叉熵损失总和及有效词元数(零有效目标不产生 NaN)
    Args:
        logits(torch.Tensor):模型未归一化输出,形状 [B,T,V]
        labels(torch.Tensor):监督目标,形状 [B,T],忽略位置为 ignore_index
        ignore_index(int):忽略标签ID,默认 -100
    Returns:
        tuple[torch.Tensor, int]: (有效词元损失总和标量, 有效词元数量)。
    '''
    vocab_size = logits.size(-1)    
    flat_logits = logits.reshape(-1,vocab_size) # [B*T,V]
    flat_labels = labels.reshape(-1)            # [B*T]

    # ------------- 步骤1:统计有效监督词元个数 ----------------
    valid_mask = flat_labels.ne(ignore_index)   # [B*T]
    valid_count = int(valid_mask.sum().item())

    # ------------- 步骤2:零有效目标边界保护(防止 0/0 产生 NaN) --------------
    if valid_count == 0:
        zero_loss = flat_logits.sum() * 0.0
        return zero_loss,0

    # ------------- 步骤3:按总和归约,保留分子与分母解耦 ---------------
    loss_sum = F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=ignore_index,
        reduction='sum'
        )

    return loss_sum,valid_count

if __name__ == '__main__':
    # -------------- 端到端有效词元统计与零有效目标边界验证 --------------
    torch.manual_seed(42)
    B, T, V = 2, 3, 10
    logits = torch.randn(B, T, V, requires_grad=True)

     # 1) 正常样本（含 2 个 -100，4 个有效词元）
    labels = torch.tensor([[3, 4, 5], [6, -100, -100]])
    loss_sum, count = compute_token_loss_sum(logits, labels)
    mean_loss = loss_sum / count
    ref_mean = F.cross_entropy(logits.reshape(-1, V), labels.reshape(-1), ignore_index=-100)
    assert count == 4
    assert torch.allclose(mean_loss, ref_mean, atol=1e-6)

    # 2) 全 -100 边界样本（零有效目标不产生 NaN，且梯度正常为 0）
    all_ignored = torch.full((B, T), -100, dtype=torch.long)
    zero_sum, zero_count = compute_token_loss_sum(logits, all_ignored)
    assert zero_count == 0 and torch.isfinite(zero_sum) and zero_sum.item() == 0.0
    zero_sum.backward()
    assert torch.isfinite(logits.grad).all()
    print(f'✅ token_loss_sum 验证通过！有效词元={count}，全忽略边界安全无 NaN')
