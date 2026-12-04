import sys
import os
import torch
import torch.nn as nn
from spikingjelly.activation_based import functional
from spikingjelly.activation_based.model.spiking_vgg import (
    spiking_vgg11, spiking_vgg11_bn, 
    spiking_vgg13_bn, spiking_vgg16_bn, spiking_vgg19_bn
)

sys.path.append("/gemini/code/")
from FidLIF.dynamics.NeuronAdapter import create_neuron

class SpikingJellyProxyNode(nn.Module):
    """
    转接层 : 
    1. 将 B,T,... 适配为 T,B,..., 以满足spikingjelly要求 (*, **)
        (*) 之所以原本为B,T, 是由于 FPT 中 如此, 因而与之适配
        (**) 实际上, 由于conv等操作是将T看作B处理, 因此在外部T,B顺序并不重要, 但是内部神经元已经
            约定如此, 故而只得在此转置
    2. 在第一次 forward 时根据输入自动推断 T 和 channel 数, 从而懒加载真正的神经元实例
    3. 反向转置输出以适配后续 SpikingJelly
    
    """
    def __init__(self, neu_type: str, **kwargs):
        super().__init__()
        self.neu_type = neu_type
        self.kwargs = kwargs
        
        self.step_mode = 'm' 
        self.neuron = None

    def forward(self, x):
        if x.dim() < 3:
            raise ValueError(f"Expected input to have at least [T, B, Channels...], got {x.shape}")
        
        x = x.transpose(0, 1).contiguous()
        
        # lazy load
        if self.neuron is None:
            B, T_len, feature_dim = x.shape[0], x.shape[1], x.shape[2]
            
            # 让内部参数字典附带上 T 长度和 channel 数以供 create_neuron 使用
            self.kwargs['T'] = T_len
            self.kwargs['features'] = feature_dim
            
            # 调用工厂函数
            self.neuron = create_neuron(self.neu_type, **self.kwargs)
            if self.neuron is not None:
                self.neuron.to(x.device).to(x.dtype)
                
        # lazy load 只调用一次
        out = self.neuron(x)
        
        if out is not None and out.dim() >= 3:
            out = out.transpose(0, 1).contiguous()
            
        return out


def create_lazy_spiking_vgg(
    arch='vgg11_bn', 
    neu_type='LIF_implicit',
    T=4,
    num_classes=10, 
    in_channels=3, 
    img_size=32, 
    dummy_batch=1,
    device='cuda',
    # --- 以下为 create_neuron 需要配置的参数封装 ---
    temperature=12.0,
    tau=1.444,
    max_iter=3,
    tol=1e-3,
    output_spike_hard=False,
    step_out_spike_hard=False,
    schedule_method='enlarge',
    quasi_newton_ratio=1.0,
    grad_scale_ratio=0.33,
    temp_sche=False,
    is_sample=False,
    iter_method='analytic_ste',
    # InpdepFastLIF-specific
    tau_min=0.1,
    tau_max=5.0,
    R_max=5.0,
    param_grad_scale=1.0,
    d_inner=None,
    kernel_size=4,
):
    """
    Spiking VGG 懒加载与自动初始化工厂函数。
    封装了嵌套的字典传参 以适配 NeuronAdapter.py 的创建需求 (字典嵌套是前期遗留问题)
    进行一次 quasi forward, 从而触发 SpikingJellyProxyNode
    """
    
    args_dict = {
        'temperature': temperature,
        'tau': tau,
        'max_iter': max_iter,
        'tol': tol,
        'output_spike_hard': output_spike_hard,
        'step_out_spike_hard': step_out_spike_hard,
        'schedule_method': schedule_method,
        'quasi_newton_ratio': quasi_newton_ratio,
        'grad_scale_ratio': grad_scale_ratio,
        # InpdepFastLIF-specific (ignored by other neurons)
        'tau_min': tau_min,
        'tau_max': tau_max,
        'R_max': R_max,
        'grad_scale': param_grad_scale,
        'd_inner': d_inner,
        'kernel_size': kernel_size,
    }
    
    neuron_kwargs = {
        'neu_type': neu_type,
        'args': args_dict, # <-- 字典嵌套
        'temp_sche': temp_sche,
        'is_sample': is_sample,
        'iter_method': iter_method
    }
    
    # 此部分完全来自spikingjelly
    vgg_funcs = {
        'vgg11': spiking_vgg11,
        'vgg11_bn': spiking_vgg11_bn,
        'vgg13_bn': spiking_vgg13_bn,
        'vgg16_bn': spiking_vgg16_bn,
        'vgg19_bn': spiking_vgg19_bn,
    }
    
    if arch not in vgg_funcs:
        raise ValueError(f"Unknown architecture {arch}. Available: {list(vgg_funcs.keys())}")
        
    # 3. 内部使用代理占位
    net = vgg_funcs[arch](
        pretrained=False, 
        spiking_neuron=SpikingJellyProxyNode, 
        num_classes=num_classes,
        **neuron_kwargs
    )
    
    # 强制整个网络置为多步模式，以便获取整体序列数据 [T, B, C, H, W]
    functional.set_step_mode(net, 'm')
    
    actual_device = torch.device(device)
    net.to(actual_device)
    
    # 伪前向传播 
    dummy_input = torch.zeros(T, dummy_batch, in_channels, img_size, img_size, device=actual_device)
    
    print(f"[{arch}] 正在基于 {neu_type} 神经元执行 Forward 生成形状...")
    with torch.no_grad():
        _ = net(dummy_input)
    
 
    # 重置内部的膜电位/缓存状态等，防止伪初始化污染接下来的模型运行
    functional.reset_net(net)
    net.zero_grad(set_to_none=True)
    print(f"net arch : {arch}, neu_type : {neu_type}, layers : {len(list(net.parameters()))} params, device : {device}")
    print(f"network successfully initialized !")    
    return net

