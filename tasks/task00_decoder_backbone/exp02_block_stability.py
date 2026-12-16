'''
Task 0 : 实验2:Decoder Block 稳定性门禁(TODO 1~4)与 24 层深度梯度实测
'''

# 
from __future__ import annotations

# 后面精准计算一次前向+反向跑了多少毫秒
import time
# 用来装饰 BlockSpec 类
# 加了 @dataclass(frozen=True) 之后，不用手写冗长的 def __init__(self, ...) 赋值模板代码，还顺便把实例锁成只读
# @dataclass：让 Python 自动帮你生成上面那 6 行 def __init__ 赋值代码，你只写字段名就行。
# frozen=True（字面意思：冻住）：建好 baseline = BlockSpec(...) 之后就彻底锁死不能改
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.model.ffn import SwiGLUFFN
from minillm.model.norm import RMSNorm

# ========== 第一部分:官方 Step 4 核心门禁逻辑(TODO 1~TODO 4) =============
@dataclass(frozen=True)
class BlockSpec:
    '''固定宽度与 FFN 预算下的单个 Decoder Block 设计规格'''
    norm_position:str
    norm_kind:str
    activation:str
    d_model:int = 16
    d_ff:int = 32

# 用class BlockSpec 省去了写__init__的步骤
def validate_block_spec(spec:BlockSpec) -> dict[str,Any]:
    ''' TODO 1:校验单个 Block 的结构字段合法性与 FFN 宽度契约'''
    issues = []
    if spec.norm_position not in {'pre_norm','post_norm'}:
        issues.append('norm_position must be pre_norm or post_norm')
    if spec.norm_kind not in {'rmsnorm', 'layernorm'}:
        issues.append('norm_kind must be rmsnorm or layernorm')
    if spec.activation not in {'swiglu', 'gelu', 'relu'}:
        issues.append('activation must be swiglu, gelu or relu')
    if min(spec.d_model, spec.d_ff) <= 0:
        issues.append('d_model and d_ff must be positive')
    if spec.activation == 'swiglu' and spec.d_ff % 2 != 0:
        issues.append('swiglu d_ff must be even for a balanced gate/value split')
    return {'ready': not issues, 'issues': issues}

def validate_single_block_change(
        baseline:BlockSpec, # 基准对照组
        candidate:BlockSpec,# 新方案候选组
        declared_field:str  # 口头申明本次只改了哪一个字段
) -> dict[str,Any]:
    ''' TODO 2:确认基线与候选都合法,预算一致,且仅改变了声明的唯一字段'''
    fields = ('norm_position', 'norm_kind', 'activation')
    # 把不相等的都放进该数组
    changed_fields = [
        field for field in fields if getattr(baseline, field) != getattr(candidate, field)
    ]
    issues = []
    # 对比之前，先查两个选手自己本身合不合格”
    if not validate_block_spec(baseline)['ready'] or not validate_block_spec(candidate)['ready']:
        issues.append('baseline or candidate spec is invalid')
    # 死守“控制变量”的底线——防止对比时偷偷加大模型体型作弊
    if baseline.d_model != candidate.d_model or baseline.d_ff != candidate.d_ff:
        issues.append('width and FFN budget must stay fixed')
    if len(changed_fields) != 1:
        issues.append(f'expected one structure change, got: {changed_fields}')
    elif declared_field != changed_fields[0]:
        issues.append(f'declared_field should be {changed_fields[0]}')
    return {'ready': not issues, 'changed_fields': changed_fields, 'issues': issues}


def validate_paired_block_results(
        baseline:dict[str,Any],
        candidate:dict[str,Any],
)->dict[str,Any]:
    '''TODO 3 :核对工作负载身份一致,并分开记录硬失败与缺失指标'''
    failures = list(baseline.get('failures', [])) + list(candidate.get('failures', []))
    # 检查跑的数据集是否相同
    if baseline.get('workload_id') != candidate.get('workload_id'):
        failures.append('workload_mismatch')
    # 列一张必交的指标清单:验证损失,梯度范数,每步耗时,峰值显存
    required = ('validation_loss', 'grad_norm', 'step_time_ms', 'peak_memory_mb')
    missing = [
        f'{role}.{field}'
        # # 外层先查 baseline，再查 candidate
        for role, record in (('baseline', baseline), ('candidate', candidate))
        # # 内层逐个查这 4 个指标
        for field in required
        # # .get(field) 在“漏写这个键”或“值为 None”时都会返回 None
        if record.get(field) is None
    ]
    return {
        'baseline': baseline,
        'candidate': candidate,
        # 考的都不是同一套题，没法比
        'comparable': 'workload_mismatch' not in failures,
        # 放的是硬伤清单（比如代码跑炸了、考题对不上）→ 裁判看到它非空就直接判 reject
        'gate_failures': failures,
        # 放的 是上面查出来的缺材料清单 ->但这里非空，就判 tune（先补齐数据再来）
        'missing_evidence': missing,
    }

def decide_block_candidate(
        pair:dict[str,Any],
        # limit 属于是事先划定好的及格字典
        limits:dict[str,float],
) -> dict[str,str]:
    '''TODO 4:按 硬失败(reject) -> 缺证据(tune) -> 四项门槛(accept/reject)顺序裁决'''
    if pair['gate_failures']:
        return {'decision': 'reject', 'reason': 'paired execution or workload contract failed'}
    if pair['missing_evidence']:
        return {'decision': 'tune', 'reason': 'paired evidence is incomplete'}
    candidate = pair['candidate']
    checks = (
        candidate['validation_loss'] <= limits['max_validation_loss'],
        candidate['grad_norm'] >= limits['min_grad_norm'],
        candidate['step_time_ms'] <= limits['max_step_time_ms'],
        candidate['peak_memory_mb'] <= limits['max_peak_memory_mb'],
    )
    if not all(checks):
        return {'decision': 'reject', 'reason': 'quality, stability, or cost threshold failed'}
    return {'decision': 'accept', 'reason': 'paired quality, stability, and cost evidence passed'}

def run_official_contract_tests() -> None:
    '''允许官方 4 项门禁单元测试(契约,单变量,配对证据,裁决)'''
    # 1.Block 规格校验
    baseline = BlockSpec('pre_norm', 'rmsnorm', 'swiglu')
    assert validate_block_spec(baseline)['ready']
    assert not validate_block_spec(BlockSpec('unknown', 'rmsnorm', 'swiglu'))['ready']
    assert not validate_block_spec(BlockSpec('pre_norm', 'rmsnorm', 'swiglu', d_model=16, d_ff=31))['ready']

    # 2.单变量控制检查
    candidate = BlockSpec('post_norm', 'rmsnorm', 'swiglu')
    res = validate_single_block_change(baseline, candidate, 'norm_position')
    assert res['ready'] and res['changed_fields'] == ['norm_position']
    invalid = validate_single_block_change(
        baseline, BlockSpec('post_norm', 'layernorm', 'swiglu'), 'norm_position'
    )
    assert not invalid['ready']

    # 3.配对记录与错误拦截
    base_rec = {'workload_id': 'block-v1', 'validation_loss': 1.0, 'grad_norm': 0.8, 'step_time_ms': 10.0, 'peak_memory_mb': 4000, 'failures': []}
    cand_rec = {'workload_id': 'block-v1', 'validation_loss': 0.98, 'grad_norm': 0.9, 'step_time_ms': 10.5, 'peak_memory_mb': 4200, 'failures': []}
    pair = validate_paired_block_results(base_rec, cand_rec)
    assert pair['comparable'] and pair['missing_evidence'] == []
    mismatch = validate_paired_block_results(base_rec, {**cand_rec, 'workload_id': 'other'})
    assert not mismatch['comparable'] and 'workload_mismatch' in mismatch['gate_failures']

    # 4.accept/tune/reject 门禁裁决
    limits = {'max_validation_loss': 1.05, 'min_grad_norm': 0.1, 'max_step_time_ms': 12.0, 'max_peak_memory_mb': 5000}
    assert decide_block_candidate(pair, limits)['decision'] == 'accept'
    assert decide_block_candidate({**pair, 'missing_evidence': ['validation_loss']}, limits)['decision'] == 'tune'
    assert decide_block_candidate({**pair, 'gate_failures': ['runtime_failure']}, limits)['decision'] == 'reject'
    print('✅ 官方 TODO 1~4 门禁单元测试全部通过！')

# ============ 第二部分:本地 24 层深层稳定性实测(复用 RMSNorm / SwiCLUFFN) ============
class ReLUFFN(nn.Module):
    '''传统两矩阵 ReLU 前馈网络 (用于与 SwiGLUFFN 对照)'''
    def __init__(self,hidden_size:int,intermediate_size:int) -> None:
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.relu(self.up_proj(x)))

# 用同一套代码框架，根据你传进去的 spec 配置单，现场切换 3 个零件 
class ConfigurableBlock(nn.Module):
    '''支持自由切换 Pre/Post-Norm,RMSNorm,ReLU/SwiGLU 的解码器块'''
    def __init__(self,spec:BlockSpec) -> None:
        super().__init__()
        self.norm_position = spec.norm_position
        norm_cls = RMSNorm if spec.norm_kind == 'rmsnorm' else nn.LayerNorm
        self.norm_1 = norm_cls(spec.d_model)
        self.attn_proj = nn.Linear(spec.d_model,spec.d_model,bias =False)
        self.norm_2 = norm_cls(spec.d_model)
        if spec.activation == 'swiglu':
            self.ffn = SwiGLUFFN(spec.d_model, spec.d_ff)
        else:
            self.ffn = ReLUFFN(spec.d_model, spec.d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.norm_position == 'pre_norm':
            x = x + self.attn_proj(self.norm_1(x))
            x = x + self.ffn(self.norm_2(x))
            return x
        x = self.norm_1(x + self.attn_proj(x))
        x = self.norm_2(x + self.ffn(x))
        return x

class DeepDecoderProbe(nn.Module):
    '''堆叠 L 层 ConfigurableBlock,探测深层激活尺度与首/末梯度传播比''' 
    def __init__(self,spec:BlockSpec,num_layers:int = 24) -> None:
        super().__init__()
        self.layers = nn.ModuleList([ConfigurableBlock(spec) for _ in range(num_layers)])

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x
# probe指探针，意思是进行快速摸底体检,只量指标不正式训练
def probe_deep_stability(name:str,spec:BlockSpec,num_layers:int = 24) -> dict[str,Any]:
    '''对单个 24 层配置跑前向 + 反向,记录激活标准差,首/末梯度范数与耗时'''
    torch.manual_seed(42)
    model = DeepDecoderProbe(spec,num_layers=num_layers)
    x = torch.randn(2,16,spec.d_model)

    # 掐高精度秒表
    t0 = time.perf_counter()
    out = model(x)
    # 制造一个假loss
    loss = out.pow(2).mean()
    loss.backward()
    step_ms = (time.perf_counter() - t0) * 1000

    # 取出第 0 层（最底层）的梯度有多大
    first_grad = model.layers[0].attn_proj.weight.grad.norm().item()
    # 取出第 23 层（最顶层，-1 是倒数第一）的梯度有多大
    last_grad = model.layers[-1].attn_proj.weight.grad.norm().item()
    # 算 “底层梯度 ÷ 顶层梯度” 的比例（max(..., 1e-12) 是防顶层梯度万一为 0 时除零报错）
    # 比例接近 1 左右 → 梯度从顶传到底几乎没衰减也没暴涨，各层学得一样快
    # 比例变成 0.001 或几百 → 底层要么快“饿死”了（梯度消失），要么严重失衡（爆炸）
    ratio = first_grad / max(last_grad, 1e-12)
    # 看 24 层跑完后最终输出特征的标准差
    # Pre-Norm 不压主干，标准差会温和变大；Post-Norm 每层强行归一化，会被压在 1.0 附近
    out_std = out.std().item()

    print(
        f'  [{name}] std={out_std:.3f} | '
        f'grad(L0)={first_grad:.4f}, grad(L{num_layers - 1})={last_grad:.4f}, '
        f'L0/L{num_layers - 1}={ratio:.2f} | time={step_ms:.2f}ms'
    )
    return {
        'workload_id': 'cpu-24L-probe',
        'validation_loss': None,  # 仅随机探针，尚无独立验证集质量，供门禁判 tune
        'grad_norm': first_grad,
        'step_time_ms': step_ms,
        'peak_memory_mb': 0.0,
        'failures': [] if torch.isfinite(loss) else ['non_finite_loss'],
    }

def run_q7_stability_comparison() -> None:
    '''对比 Q7 中的 A/B/C 三个 24 层结构，并用 Step 4 门禁检查单变量配对。'''
    print('\n=== 24 层深层稳定性实测（对照 Q7 模型 A / B / C） ===')
    spec_a = BlockSpec('pre_norm', 'rmsnorm', 'relu', d_model=64, d_ff=128)
    spec_b = BlockSpec('pre_norm', 'layernorm', 'swiglu', d_model=64, d_ff=128)
    spec_c = BlockSpec('post_norm', 'rmsnorm', 'swiglu', d_model=64, d_ff=128)
    spec_pre_swi = BlockSpec('pre_norm', 'rmsnorm', 'swiglu', d_model=64, d_ff=128)
    
    rec_a = probe_deep_stability('A: Pre+RMS+ReLU   ', spec_a)
    rec_b = probe_deep_stability('B: Pre+LN+SwiGLU  ', spec_b)
    rec_c = probe_deep_stability('C: Post+RMS+SwiGLU', spec_c)
    rec_pre = probe_deep_stability('Ref: Pre+RMS+Swi  ', spec_pre_swi)

    # 演示用 TODO 2 & TODO 3 & TODO 4 对 (Ref vs C: 仅改变 norm_position) 做自动门禁
    ctrl = validate_single_block_change(spec_pre_swi, spec_c, 'norm_position')
    assert ctrl['ready'], f'应满足单变量控制: {ctrl["issues"]}'

    pair = validate_paired_block_results(rec_pre, rec_c)

    decision = decide_block_candidate(
        pair,
        limits={'max_validation_loss': 2.0, 'min_grad_norm': 0.1, 'max_step_time_ms': 100.0, 'max_peak_memory_mb': 1024.0},
    )
    print(f'✅ 受控配对 (Pre vs Post) 门禁结论: {decision}')

if __name__ == '__main__':
    run_official_contract_tests()
    run_q7_stability_comparison()