'''
预训练数据批次与掩码契约模块
约定:
1.原始序列长度为 T + 1, 仅在此数据移位一次得到 input_ids 与 labels(各自长 T)
2.注意力布尔掩码统一约定 True表示允许访问,False 表示屏蔽
'''
import torch

def build_causal_lm_batch(
       raw_tokens:torch.Tensor,
       pad_token_id:int = 0,
       ignore_index:int = -100,
)-> dict[str,torch.Tensor]:
    '''
    从长度 T+1 的原始词元批次构造训练所需字典(只位移一次)
    Args:
        raw_tokens(torch.Tensor):整数词元张量,形状 [B,T+1]
        pad_token_id(int):补齐词元 ID,默认 0
        ignore_index(int):交叉熵忽略标签值,默认 -100
    Returns:
        dict[str,torch.Tensor]:
        - input_ids:[B,T]
        - labels: [B,T] (PAD 目标位置已替换为 ignore_index)
        - attention_mask:[B,1,T,T] 布尔张量,True表示允许访问
    '''
    if raw_tokens.ndim != 2 or raw_tokens.size(1)<2:
        raise ValueError('raw_tokens 必须为二维张量 [B,T + 1],且长度至少为2')

    # -------------- 步骤1:数据层唯一一次标签移位(T+1->T) ------------------
    input_ids = raw_tokens[:,:-1].long()    #[B,T]
    labels = raw_tokens[:,1:].clone().long()#[B,T]

    # -------------- 步骤2:构造监督掩码与布尔注意力掩码(True=允许) ----------------
    # 目标是 PAD 时不参与损失；输入是 PAD 时不参与注意力
    labels[labels == pad_token_id] = ignore_index
    valid_input = input_ids.ne(pad_token_id) # [B,T],True 为非 PAD 有效输入
    seq_len = input_ids.size(1)

    # 下三角因果掩码:第 i 个位置只能看 j<= i 的历史
    causal_mask = torch.tril(torch.ones(seq_len,seq_len,dtype=torch.bool,device=input_ids.device)) # [T,T]

    # 仅允许 key 位置有效且满足因果关系；[B,1,T,T] 方便广播到多头 [B,H,T,T]
    attention_mask = causal_mask.unsqueeze(0).unsqueeze(0) & valid_input[:,None,None,:]

    return {
        'input_ids':input_ids,
        'labels':labels,
        'attention_mask':attention_mask
    }

def validate_batch_contract(batch:dict[str,torch.Tensor]) -> None:
    '''校验训练批次字段,形状与 dtype 是否满足契约'''
    required = ('input_ids','labels','attention_mask')
    missing = [key for key in required if key not in batch]
    if missing:
        raise KeyError(f'batch 缺少必需字段: {missing}')

    input_ids = batch['input_ids']
    labels = batch['labels']
    attn_mask = batch['attention_mask']

    if input_ids.shape != labels.shape or input_ids.ndim != 2:
        raise ValueError(f'input_ids {tuple(input_ids.shape)} 与 labels {tuple(labels.shape)} 必须同为 [B, T]')
    if input_ids.dtype != torch.long or labels.dtype != torch.long:
        raise TypeError('input_ids 与 labels 必须为 torch.long')
    if attn_mask.dtype != torch.bool:
        raise TypeError('attention_mask 必须统一为布尔张量（True 表示允许访问）')
    
if __name__ == '__main__':
    # -------- 端到端移位与双掩码验证（例如 [BOS, 春, 风, EOS]） --------
    # 假设: 1=BOS, 10=春, 11=风, 2=EOS, 0=PAD
    raw = torch.tensor([
        [1, 10, 11, 2],   # 3 组预测: 1->10, 10->11, 11->2
        [1, 10,  0, 0],   # 1 组有效预测(1->10)，后两个 PAD 不计损失
    ])

    batch = build_causal_lm_batch(raw,pad_token_id=0)
    validate_batch_contract(batch)

    assert batch['input_ids'][0].tolist() == [1, 10, 11]
    assert batch['labels'][0].tolist() == [10, 11, 2]
    assert batch['labels'][1].tolist() == [10, -100, -100]
    assert batch['attention_mask'].shape == (2, 1, 3, 3)
    # 检查位置 0 看不到位置 1（因果隔离），样本 1 看不到 PAD 列 2
    assert batch['attention_mask'][0, 0, 0, 1].item() is False
    assert batch['attention_mask'][1, 0, 2, 2].item() is False
    print('✅ batch 移位与双掩码契约验证通过！')
