'''
现代大语言模型归一化组件:RMSNorm(Root Mean Square Layer Normalization)
沿最后一个特征维度计算均方根并缩放,内部自动升至 FP32 保证混合精度数值稳定
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    '''
    均方根层归一化(RMSNorm)
    Args:
        hidden_size (int):隐藏特征维度 D,必须为正整数
        eps(float):防止除零产生 NaN 的极小稳定项，默认 1e-6
    '''
    def __init__(self,hidden_size:int,eps:float=1e-6)->None:
        super().__init__()
        if hidden_size <=0:
            raise ValueError('hidden_size 必须是正数')
        self.eps = eps

        # ------------- 步骤1:创建逐通道可学习缩放参数 y--------------
        # 形状:[D],初始化为全 1,使用 nn.Parameter 使其参与梯度更新
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def _norm(self,x:torch.Tensor) -> torch.Tensor:
        '''
        在 FP32 路径计算 RMS 归一化 (不含 y 缩放，返回 FP32 张量)
        Args:
            x (torch.Tensor):输入张量,形状[....,D](至少1维)
        Returns:
            torch.Tensor:归一化后的 FP32 张量,形状与x相同
        '''
        if x.ndim < 1:
            raise ValueError('x 至少需要包含一个特征维')

        # -------------- 步骤2:升至 FP32 计算均方根与倒平方根 --------------- 
        x_fp32 = x.float()  # [.....,D] -> FP32
        mean_square = x_fp32.pow(2).mean(dim=-1,keepdim=True) # [.....,1]保留最后一维用于广播
        normalized = x_fp32 * torch.rsqrt(mean_square + self.eps) # [.....,D],零输入也保持有限
        return normalized

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        '''
        执行 RMSNorm 前向运算,并保证输入和输出形状和 dtype 一致。
        Args:
            x(torch.Tensor):输入张量,形状[....,D](支持 FP32/FP16/BF16)
        Returns:
            torch.Tensor:归一化冰缩放后的张量,形状[...,D],dtype与x一致
        '''
        # --------------- 步骤3:缩放并恢复数据类型契约 -------------------
        weight = self.weight.to(dtype=x.dtype) #[D]
        normalized = self._norm(x)  # [....,D]
        output = (normalized * weight).to(dtype=x.dtype) # [....,D] 恢复入口 dtype
        return output

if __name__ == '__main__':
    # -------------- 端到端维度、数值与混合精度验证 --------------
    torch.manual_seed(42)
    B, S, D = 2, 4, 8
    norm = RMSNorm(hidden_size=D, eps=1e-6)

    # 1) FP32 数值对照 PyTorch 官方 F.rms_norm
    x_fp32 = torch.randn(B, S, D, dtype=torch.float32)
    out_fp32 = norm(x_fp32)
    ref_fp32 = F.rms_norm(x_fp32, (D,), weight=norm.weight, eps=1e-6)
    assert out_fp32.shape == x_fp32.shape
    assert torch.allclose(out_fp32, ref_fp32, atol=1e-6, rtol=1e-5)

    # 2) 全零输入稳定性验证（无 NaN / Inf）
    x_zero = torch.zeros(B, S, D)
    out_zero = norm(x_zero)
    assert torch.isfinite(out_zero).all() and torch.equal(out_zero, x_zero)

    # 3) FP16 混合精度大值验证（若不升 FP32，300^2=90000 会溢出成 inf/NaN）
    x_fp16 = torch.full((B, S, D), 300.0, dtype=torch.float16)
    out_fp16 = norm(x_fp16)
    assert out_fp16.dtype == torch.float16
    assert torch.isfinite(out_fp16).all()

    print(f'✅ RMSNorm 验证全部通过！输出形状: {tuple(out_fp32.shape)}, FP16 均值: {out_fp16.float().mean().item():.4f}')