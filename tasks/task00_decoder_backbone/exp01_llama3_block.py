'''
Task 0 ·实验1:LLaMA3 Decoder Block 组装 (TODO 1~3)与最小训练闭环验证
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.model.ffn import SwiGLUFFN

# Stub 在工程里叫做“测试替身/占位假件”,
# 在这个实验里我们只想验证LLaMA Block两条残差路径的拼装顺序和多层串行堆叠对不对
# 不想把几百行 RoPE,GQA,Causal Mask全塞进来

# 归一化替身，不真算均方根，只拿输入乘一个可学习向量 self.scale
# 保证输入输出维度都是 [B,S,D],且能传梯度
class StructureNormStub(nn.Module):
    '''记录 Pre- Norm 调用位置的结构替身(用于验证调用次数与顺序)'''
    def __init__(self,dim:int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.calls = 0
    def forward(self,x:torch.Tensor) -> torch.Tensor:
        # 记录自己被调用了几次
        self.calls += 1
        return x * self.scale

# 注意力替身,用一个最普通的 nn.Linear(dim,dim,bias=False)假装进行了一轮的上下文交互
class AttentionUpdateStub(nn.Module):
    '''产生同形状上下文更新的结构替身(用于验证 Block 残差组装)'''
    def __init__(self,dim:int)-> None:
        super().__init__()
        self.proj = nn.Linear(dim,dim,bias=False)
        self.calls = 0
    def forward(self,x:torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.proj(x)

class LlamaDecoderLayer(nn.Module):
    '''
    最小 Pre-Norm Decoder Block 验证两次残差更新顺序:
    h'=h + Attention(Norm1(h)) -> h_next = h' + MLP(Norm2(h'))
    '''

    def __init__(self,hidden_size:int,intermediate_size:int) -> None:
        super().__init__()
        # --------- 步骤1:初始化两组 Pre—Norm 与两条子层分支 --------------
        self.norm_1 = StructureNormStub(hidden_size)
        self.attention_update = AttentionUpdateStub(hidden_size)
        self.norm_2 = StructureNormStub(hidden_size)
        self.mlp = SwiGLUFFN(hidden_size,intermediate_size)

    def forward(self,hidden_states:torch.Tensor) -> torch.Tensor:
        '''
        Args:
            hidden_states(torch.Tensor):主状态张量,形状 [B,S,D]
        Returns:
            torch.Tensor:更新后的主状态,形状 [B,S,D]
        '''
        # -------------- TODO 1:写回 Attention 残差更新 --------------
        attention_delta = self.attention_update(self.norm_1(hidden_states)) # [B,S,D]
        hidden_states = hidden_states + attention_delta # [B,S,D]

        # -------------- TODO 2:写回 MLP 残差更新 (必须读取第一次更新后的状态) --------------
        mlp_delta = self.mlp(self.norm_2(hidden_states)) # [B,S,D]
        hidden_states = hidden_states + mlp_delta # [B,S,D]
        
        return hidden_states

class DecoderStack(nn.Module):
    '''让多个 Decoder Block 按顺序更新同一条残差主干'''
    def __init__(self,hidden_size:int,intermediate_size:int,num_layers:int) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError('num_layers 必须为正整数')
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(hidden_size,intermediate_size) for _ in range(num_layers)]
        )

    def forward(self,hidden_states:torch.Tensor) -> torch.Tensor:
        # ----------- TODO 3 : 让每层顺序读取上一层输出 --------------
        for layer in self.layers:
            hidden_states = layer(hidden_states) # [B, S, D]
        return hidden_states


class TinyLlamaLM(nn.Module):
    '''最小语言模型:Embedding -> LlamaDecoderLayer -> LM Head'''
    def __init__(self,vocab_size:int,hidden_size:int,intermediate_size:int)->None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size,hidden_size)
        self.decoder = LlamaDecoderLayer(hidden_size,intermediate_size)
        self.lm_head = nn.Linear(hidden_size,vocab_size,bias = False)

    def forward(self,input_ids:torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids) # [B, S, D]
        hidden_states = self.decoder(hidden_states)  # [B, S, D] 
        logits = self.lm_head(hidden_states)         # [B, S, V]
        return logits

class ConstantUpdate(nn.Module):
    '''测试辅助:记录输入并返回固定增量'''
    def __init__(self,value:float) -> None:
        super().__init__()
        self.value = value
        self.seen_input = None

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        self.seen_input = x.detach().clone()
        return torch.full_like(x,self.value)

class AdditiveBlock(nn.Module):
    '''测试辅助:返回固定增量,验证层堆叠是否按顺序累加'''
    def __init__(self,value:float) -> None:
        super().__init__()
        self.value = value
    def forward(self,hidden_states:torch.Tensor) -> torch.Tensor:
        return hidden_states + self.value

def run_unit_tests() -> None:
    '''运行官方 3 项结构单元测试:残差顺序,梯度连通,多层堆叠'''
    # 1.验证 MLP 接受的是 Attention 残差更新后的状态 (x + 2.0) 且总增量 = 5.0
    layer = LlamaDecoderLayer(hidden_size=4,intermediate_size=6)
    # nn.Identity() 是 PyTorch 里的“透明直通层 / 占位开关”
    # 数学上就是f(x) =x
    layer.norm_1 = nn.Identity()
    layer.attention_update = ConstantUpdate(2.0)
    layer.norm_2 = nn.Identity()
    layer.mlp = ConstantUpdate(3.0)
    x = torch.ones(1,2,4)
    out = layer(x)
    assert torch.allclose(layer.mlp.seen_input, x + 2.0), 'MLP 必须接收第一次残差更新后的状态'
    assert torch.allclose(out, x + 5.0), '两次残差更新必须按 Attention -> MLP 顺序累加'

    # 2.验证形状,calls 抓包与全参数梯度连通
    torch.manual_seed(1)
    layer = LlamaDecoderLayer(hidden_size=8,intermediate_size=12)
    x = torch.randn(2,3,8,requires_grad=True)
    out = layer(x)
    assert out.shape == x.shape
    assert layer.norm_1.calls == 1 and layer.attention_update.calls == 1 and layer.norm_2.calls == 1
    # 每个类开头都必须写 class ...(nn.Module) 和 super().__init__() 就是为了领一本‘自动登记本’
    # 当你在 __init__ 里写 self.weight = nn.Parameter(...)，PyTorch 在后台会自动拦截，把它记进 _parameters 参数账本；
    # 当你写 self.mlp = SwiGLUFFN(...)、self.gate_up_proj = nn.Linear(...) 或 nn.ModuleList([...]) 时，PyTorch 会把它们记进 _modules 子模块账本；
    # 一旦你调用 layer.parameters()，PyTorch 就会拿着账本一层层往下递归点名：
    # 先找 layer 自己的参数，再钻进 norm_1、attention_update、mlp 内部找它们各自的 nn.Parameter（如 gate_up_proj.weight、down_proj.weight），全部打包交出来

    out.sum().backward()
    # 就是拿着 layer.parameters() 点名册挨个翻 .grad 信箱，确认每一户都不为空
    assert all(param.grad is not None for param in layer.parameters())

    # 3.验证多层顺序累加(0+1+2+3 =6)
    stack = DecoderStack(hidden_size=4,intermediate_size=6,num_layers=3)
    stack.layers = nn.ModuleList([AdditiveBlock(1.0),AdditiveBlock(2.0),AdditiveBlock(3.0)])
    assert torch.allclose(stack(torch.zeros(1, 2, 4)), torch.full((1, 2, 4), 6.0))
    print('✅ Decoder Block:残差顺序、梯度连通与层堆叠测试通过')

def run_minimal_training_validation() -> None:
    '''运行最小训练闭环验证(数据层单次移位,10 步观察 Loss 下降)'''
    torch.manual_seed(42)
    B,S,V,D,M = 2,4,16,32,80
    model = TinyLlamaLM(vocab_size=V,hidden_size=D,intermediate_size=M)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-2)

    # 构造长度 S+1 的序列，只在数据层移位一次，避免重复错位
    raw_tokens = torch.randint(0,V,(B,S+1))
    input_ids = raw_tokens[:,:-1] # [B,S]
    labels = raw_tokens[:,1:]     # [B,S]

    losses = []
    for step in range(10):
        logits = model(input_ids)   # [B,S,V]
        loss = F.cross_entropy(logits.reshape(-1,V),labels.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
        if step % 2 == 0 or step == 9:
            print(f'  Step {step + 1:2d}: loss = {loss.item():.6f}')

    # torch.isfinite(loss)：检查 loss 是不是一个正常有限的数字，排除了算炸出 NaN 或 Inf 的情况
    assert logits.shape == (B, S, V) and torch.isfinite(loss)
    assert losses[-1] < losses[0], 'Loss 应显著下降'
    print(f'✅ 最小训练闭环通过！Loss 下降: {losses[0]:.6f} -> {losses[-1]:.6f}')

if __name__ == '__main__':
    run_unit_tests()
    run_minimal_training_validation()