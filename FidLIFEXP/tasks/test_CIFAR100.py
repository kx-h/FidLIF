import os
import sys
import time
import gc
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import math
sys.path.append(os.getcwd())
from FidLIF.dynamics.NeuronAdapter \
    import create_neuron, \
        BenchLIFSoftImplicitAdapter, \
        InpdepFastLIFAdapter, \
        set_force_step_hard
# import SpikingJelly (as Baseline)
try:
    from spikingjelly.activation_based import neuron, surrogate, functional
    HAS_SPIKINGJELLY = True
except ImportError:
    HAS_SPIKINGJELLY = False
    print("SpikingJelly not found. Baseline will be skipped.")


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def clear_gpu():
    """彻底清理 GPU 状态，确保显存测量和计时准确"""
    if torch.cuda.is_available():
        torch.cuda.synchronize() # 等待所有流完成
    gc.collect()                 # 清理 Python 垃圾对象
    torch.cuda.empty_cache()     # 释放缓存显存
    torch.cuda.reset_peak_memory_stats()


# ═══════════════════════════════════════════════════════════════════
# Model definitions


class HeavySNN(nn.Module):
    '''
    实验性网络, 不在真实任务使用
    '''
    def __init__(self, 
                 neuron_type, 
                 input_size=1, 
                 hidden_size=128, 
                 output_size=10, 
                 dt=1.0,
                 T=784,
                 tau=1.444,
                 temp_sche=False,
                 schedule_method='enlarge',
                 temperature=12.0,
                 output_spike_hard=False,
                 is_sample=False,
                 max_iter=3,
                 tol=1e-3,
                 # InpdepFastLIF-specific (ignored by other neurons)
                 tau_min=0.1,
                 tau_max=5.0,
                 R_max=5.0,
                 param_grad_scale=1.0,
                 d_inner=None,
                 kernel_size=4):
        super().__init__()
        self.neuron_type = neuron_type
        
        
        # ===== 新增：把 784 步输入重采样到任意 T =====
        # 输入:  [B, 784, 1]
        # 变换:  Conv1d over time + AdaptiveAvgPool1d -> [B, T, 1]
        self.sample_T = T
        self.input_T = 784
        self.time_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, padding=1, bias=False)
        self.time_pool = nn.AdaptiveAvgPool1d(output_size=T)
        # ==========================================
        
        args = {
            'tau': tau,
            'tol': tol,
            'temperature': temperature,
            'schedule_method': schedule_method,
            'output_spike_hard': output_spike_hard,
            'max_iter': max_iter,
            # InpdepFastLIF-specific
            'tau_min': tau_min,
            'tau_max': tau_max,
            'R_max': R_max,
            'grad_scale': param_grad_scale,
            'd_inner': d_inner,
            'kernel_size': kernel_size,
        }
        # Layer 1
        self.fc1 = nn.Linear(input_size, hidden_size)
        # --- 新增 BN 层 ---
        self.bn1 = nn.BatchNorm1d(hidden_size)
        
        decay = math.exp(-1/tau)
        init_tau = 1 / (decay + 1e-6)
        if neuron_type == 'spikingjelly':
            self.lif1 = neuron.ParametricLIFNode(init_tau=init_tau, detach_reset=True, surrogate_function=surrogate.ATan(), step_mode='m')
        else:
            self.lif1 = create_neuron(
                neu=neuron_type,
                features=hidden_size,
                T=T,
                temp_sche=temp_sche,
                is_sample=is_sample,
                args=args    
            )
            
        # Layer 2
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        # --- 新增 BN 层 ---
        self.bn2 = nn.BatchNorm1d(hidden_size)

        if neuron_type == 'spikingjelly':
            self.lif2 = neuron.ParametricLIFNode(init_tau=init_tau, detach_reset=True, surrogate_function=surrogate.ATan(), step_mode='m')
        else:
            self.lif2 = create_neuron(
                neu=neuron_type,
                features=hidden_size,
                T=T,
                temp_sche=temp_sche,
                is_sample=is_sample,
                args=args    
            )
            
        # Readout
        self.fc_out = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: [B, T, 1]
        # 新增：时间维度重采样
        if self.sample_T < self.input_T:
            x = x.transpose(1, 2)
            x = self.time_conv(x)  
            x = self.time_pool(x)  # [B, 1, T]
            x = x.transpose(1, 2)  # [B, T, 1]

        x = self.fc1(x) 
        
        # --- 应用 BN1 (注意维度变换) ---
        # Linear输出 [B, T, H], BatchNorm1d 需要 [B, H, T]
        x = x.transpose(1, 2) 
        x = self.bn1(x)
        x = x.transpose(1, 2) # 变回 [B, T, H]
        
        if self.neuron_type == 'spikingjelly':
            x = x.transpose(0, 1) # [T, B, H]
            x = self.lif1(x)
            x = x.transpose(0, 1) # [B, T, H]
        else:
            x = self.lif1(x)
            
        x = self.fc2(x)
        
        # --- 应用 BN2 ---
        x = x.transpose(1, 2)
        x = self.bn2(x)
        x = x.transpose(1, 2)

        if self.neuron_type == 'spikingjelly':
            x = x.transpose(0, 1)
            x = self.lif2(x)
            x = x.transpose(0, 1)
        else:
            x = self.lif2(x)
            
        x = x.mean(dim=1)
        x = self.fc_out(x)
        return x




#############################################
from spikingjelly.activation_based import neuron, functional, surrogate, layer


class CIFAR10Net(nn.Module):
    def __init__(
        self,
        channels,
        neu: str,
        T: int,
        class_num: int,
        P: int = -1,
        exp_init: bool = False,
        device: str = None,
        temp_sche: bool = False,
        is_sample: bool = False,
        iter_method: str = 'analytic_ste',
        in_channels: int = 3,         
        **kwargs
    ):
        super().__init__()
        conv = []
        for i in range(2):
            for j in range(3):
                if conv.__len__() == 0:
                    in_ch = in_channels      
                else:
                    in_ch = channels
                conv.append(layer.Conv1d(in_ch, channels, kernel_size=3, padding=1, bias=False))
                conv.append(layer.BatchNorm1d(channels))
                conv.append(
                    create_neuron(
                        neu, T=T, features=channels, surrogate_function=surrogate.ATan(),
                        channels=channels, P=P, exp_init=exp_init, device=device,
                        temp_sche=temp_sche, is_sample=is_sample, iter_method=iter_method,
                        args=kwargs
                    )
                )
            conv.append(layer.AvgPool1d(2))

        self.conv = nn.Sequential(*conv)

        self.fc = nn.Sequential(
            layer.Flatten(),
            layer.Linear(channels * 8, channels * 8 // 4),   
            create_neuron(
                neu, T=T, features=channels * 8 // 4, surrogate_function=surrogate.ATan(),
                P=P, exp_init=exp_init, device=device,
                temp_sche=temp_sche, is_sample=is_sample, iter_method=iter_method,
                args=kwargs
            ),
            layer.Linear(channels * 8 // 4, class_num),
        )

        functional.set_step_mode(self, 'm')

    def forward(self, x_seq: torch.Tensor):
        # This Net is copied from my_seq_cifar100/main_seq_cifar100.py of https://github.com/WanjinVon/FPT
        # in which it permute x from [B,C,H,W] to [B, W(=T=32), C, H]

        # For spikingjelly , it needs [T,B,*] as input. However, for Conv1d and BN1d,
        # spikingjelly simply merge T and B into one dimension.
        # So it doesn't matter whether we permute x to [T,B,C,H] or [B,T,C,H] for spikingjelly
        # as long as we make sure it fit our own neuron model implementation.
        # In this case, B,T,C,H is suitable for our own neuron model implementation
         
        
        x_seq = x_seq.permute(0, 3, 1, 2)  # B,C,H,W -> B,W,C,H
        x_seq = self.fc(self.conv(x_seq))
        return x_seq.mean(1)


class SMNISTtoCIFARInput(nn.Module):
    """Deprecated input adapter (passthrough)."""
    def __init__(self, *, T_steps: int, H: int = 32, in_channels: int = 3):
        super().__init__()
        self.T_steps = int(T_steps)
        self.H = int(H)
        self.in_channels = int(in_channels)

        # 784 -> T_steps（只改时间步数 W）
        self.time_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.time_pool = nn.AdaptiveAvgPool1d(self.T_steps)

        # 把每个 time-step 的标量 1 -> (in_channels * H)，形成长度维 H=32
        self.expand = nn.Linear(1,  self.in_channels, bias=True)
        # self.norm_h = nn.LayerNorm(self.H)
        pos = torch.linspace(-1, 1, self.H).view(1, 1, 1, self.H)
        pos = (pos - pos.mean()) / (pos.std() + 1e-6)
        self.register_buffer("pos_pattern", pos)

    def forward(self, x):  # x: [B,1, 32, 32]
        return x


class SMNISTCIFARWrapper(nn.Module):
    def __init__(
        self,
        *,
        neu: str,
        channels: int,       # = sweep 里的 C
        T_steps: int,        # = sweep 里的 T (作为 W，多步长度)
        H: int = 32,         # = sweep 里的 S，但固定 32
        class_num: int = 10,
        in_channels: int = 3,
        temp_sche: bool = False,
        is_sample: bool = False,
        iter_method: str = "analytic_ste",
        # 下面这些都会进 **kwargs -> CIFAR10Net -> create_neuron(args=kwargs)
        tau: float = 1.444,
        tol: float = 1e-3,
        temperature: float = 12.0,
        schedule_method: str = "enlarge",
        output_spike_hard: bool = False,
        max_iter: int = 3,
        # InpdepFastLIF-specific (ignored by other neurons)
        tau_min: float = 0.1,
        tau_max: float = 5.0,
        R_max: float = 5.0,
        R_min: float = 0.0,
        param_grad_scale: float = 1.0,
        d_inner = None,
        kernel_size: int = 4,
        input_dependent: bool = True,
    ):
        super().__init__()
        self.adapter = SMNISTtoCIFARInput(T_steps=T_steps, H=H, in_channels=in_channels)
        self.net = CIFAR10Net(
            channels=channels,
            neu=neu,
            T=T_steps,                 # 关键：这里的 T 是多步长度 W
            class_num=class_num,
            temp_sche=temp_sche,
            is_sample=is_sample,
            iter_method=iter_method,
            in_channels=in_channels,
            tau=tau,
            tol=tol,
            temperature=temperature,
            schedule_method=schedule_method,
            output_spike_hard=output_spike_hard,
            max_iter=max_iter,
            # InpdepFastLIF-specific
            tau_min=tau_min,
            tau_max=tau_max,
            R_max=R_max,
            R_min=R_min,
            grad_scale=param_grad_scale,
            d_inner=d_inner,
            kernel_size=kernel_size,
            input_dependent=input_dependent,
        )

    def forward(self, x):
        # x = self.adapter(x)   # [B,1,H,W]
        return self.net(x)    # [B,10]

class HeavySNNRep(nn.Module):
    """
    输入:  x [B, 784, 1] (或 [B, T, 1])
    内部:  用 fc 把 1 -> (C * S)，再 reshape 成 [B, T, C, S]
          neuron dynamics 只在 C 维上建模；S 维只是重复/“空间维”
    输出:  先对 S 平均 -> [B, T, C]；再对 T 平均 -> [B, C]；再 fc_out -> [B, 10]
    
    Has been **deprecated**, but due to coupling with other modules, this interface is still retained.
    
    """
    def __init__(
        self,
        neuron_type,
        hidden_size=None,     # 这个参数不直接用，保持接口兼容；实际维度由 C 和 S 决定
        *,
        C=8,                 # dynamics channels (小)
        S=8,                 # repeats per channel (大)  => represent_dim = C*S
        output_size=10,
        dt=1.0,
        T=784,
        tau=1.444,
        temp_sche=False,
        schedule_method="enlarge",
        temperature=12.0,
        output_spike_hard=False,
        is_sample=False,
        max_iter=3,
        tol=1e-3,
        mix_spatial=True,    # 是否在 S 维上做一次无状态 conv 混合
        norm="bn",           # "bn" 或 "none"
        # InpdepFastLIF-specific (ignored by other neurons)
        tau_min=0.1,
        tau_max=5.0,
        R_max=5.0,
        param_grad_scale=1.0,
        d_inner=None,
        kernel_size=4,
        input_dependent: bool = True,
    ):
        super().__init__()
        
        if hidden_size is not None:
            import warnings
            warnings.warn(f"hidden_size is deprecated, use C={C} and S={S} (repr_dim={C*S})")
        
        self.neuron_type = neuron_type
        self.C = int(C)
        self.S = int(S)
        self.sample_T = int(T)
        self.input_T = 784

        # 只对 T 做重采样（保持你原始语义）
        self.time_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.time_pool = nn.AdaptiveAvgPool1d(output_size=self.sample_T)

        args = {
            "tau": tau,
            "tol": tol,
            "temperature": temperature,
            "schedule_method": schedule_method,
            "output_spike_hard": output_spike_hard,
            "max_iter": max_iter,
            # InpdepFastLIF-specific
            'tau_min': tau_min,
            'tau_max': tau_max,
            'R_max': R_max,
            'grad_scale': param_grad_scale,
            'd_inner': d_inner,
            'kernel_size': kernel_size,
            'input_dependent': input_dependent,
        }

        # 1 -> C*S
        self.fc1 = nn.Linear(1, self.C * self.S)

        # 在 (B*T, C, S) 上做 BN：等效样本量 ~ B*T*S（像 CIFAR10Net 那种“额外空间维”加成）
        self.norm = norm
        if norm == "bn":
            self.bn1 = nn.BatchNorm1d(self.C)
            self.bn2 = nn.BatchNorm1d(self.C)
        elif norm == "none":
            self.bn1 = nn.Identity()
            self.bn2 = nn.Identity()
        else:
            raise ValueError(f"Unsupported norm={norm}")

        # neuron dynamics：只建 C 个维度，S 作为 *S 进入 adapter 的 pack/unpack
        self.lif1 = create_neuron(
            neu=neuron_type, features=self.C, T=self.sample_T,
            temp_sche=temp_sche, is_sample=is_sample, args=args
        )
        self.lif2 = create_neuron(
            neu=neuron_type, features=self.C, T=self.sample_T,
            temp_sche=temp_sche, is_sample=is_sample, args=args
        )

        # （可选）在 S 维做一次无状态混合：不动 dynamics，只做“空间聚合/平滑”
        self.mix_spatial = mix_spatial
        if mix_spatial:
            self.spatial_conv1 = nn.Conv1d(self.C, self.C, kernel_size=3, padding=1, bias=False)
            self.spatial_conv2 = nn.Conv1d(self.C, self.C, kernel_size=3, padding=1, bias=False)
        else:
            self.spatial_conv1 = nn.Identity()
            self.spatial_conv2 = nn.Identity()

        # readout on C only
        self.fc_out = nn.Linear(self.C, output_size)

    def _resample_T_only(self, x):
        # x: [B, Tin, 1] -> [B, T, 1]  (only along time)
        if x.shape[1] != self.sample_T:
            x = x.transpose(1, 2)        # [B, 1, Tin]
            x = self.time_conv(x)
            x = self.time_pool(x)        # [B, 1, T]
            x = x.transpose(1, 2)        # [B, T, 1]
        return x

    def _bn_on_BTCs(self, bn, x):
        # x: [B, T, C, S] -> BN on [B*T, C, S] -> back
        if isinstance(bn, nn.Identity):
            return x
        B, T, C, S = x.shape
        y = x.reshape(B * T, C, S)
        y = bn(y)
        return y.reshape(B, T, C, S)

    def forward(self, x):
        # x: [B, T_in, 1]
        x = self._resample_T_only(x)  # still [B, T, 1]

        B, T, _ = x.shape

        # 1 -> C*S, then reshape to [B, T, C, S]
        x = self.fc1(x).view(B, T, self.C, self.S)

        x = self._bn_on_BTCs(self.bn1, x)

        # spatial mix (stateless)
        if self.mix_spatial:
            y = x.reshape(B * T, self.C, self.S)
            y = self.spatial_conv1(y)
            x = y.reshape(B, T, self.C, self.S)

        # dynamics on C, replicated over S via adapter packing
        x = self.lif1(x)   # expects [B, T, D, *S] with D=C

        x = self._bn_on_BTCs(self.bn2, x)

        if self.mix_spatial:
            y = x.reshape(B * T, self.C, self.S)
            y = self.spatial_conv2(y)
            x = y.reshape(B, T, self.C, self.S)

        x = self.lif2(x)

        # readout: pool S, then pool T, then classify with C only
        x = x.mean(dim=-1)     # [B, T, C]
        x = x.mean(dim=1)      # [B, C]
        x = self.fc_out(x)     # [B, 10]
        return x



#############################################
# =========================================================================
# 3. 辅助功能
# =========================================================================

from torch.utils.data.dataloader import default_collate
from torchvision.transforms import autoaugment, transforms
from torchvision.transforms.functional import InterpolationMode

class ClassificationPresetTrain:
    def __init__(
            self,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            interpolation=InterpolationMode.BILINEAR,
            hflip_prob=0.5,
            auto_augment_policy=None,
            random_erase_prob=0.0,
    ):
        trans = []
        if hflip_prob > 0:
            trans.append(transforms.RandomHorizontalFlip(hflip_prob))
        if auto_augment_policy is not None:
            if auto_augment_policy == "ra":
                trans.append(autoaugment.RandAugment(interpolation=interpolation))
            elif auto_augment_policy == "ta_wide":
                trans.append(autoaugment.TrivialAugmentWide(interpolation=interpolation))
            else:
                aa_policy = autoaugment.AutoAugmentPolicy(auto_augment_policy)
                trans.append(autoaugment.AutoAugment(policy=aa_policy, interpolation=interpolation))
        trans.extend(
            [
                transforms.PILToTensor(),
                transforms.ConvertImageDtype(torch.float),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        if random_erase_prob > 0:
            trans.append(transforms.RandomErasing(p=random_erase_prob))

        self.transforms = transforms.Compose(trans)

    def __call__(self, img):
        return self.transforms(img)

def get_cifar_loader(batch_size=64, ratio=0.1):
    # sMNIST: Permute unnecessary usually for speed test, keeping regular sequence
    transform_train = ClassificationPresetTrain(
        mean=(0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
        std=(0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
        interpolation=InterpolationMode('bilinear'),
        auto_augment_policy='ta_wide',
        random_erase_prob=0.1
    )
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
                                (0.2673342858792401, 0.2564384629170883, 0.27615047132568404)),
    ])

    train_ds = datasets.CIFAR100(root='/gemini/code/data', train=True, download=True, transform=transform_train)
    test_ds = datasets.CIFAR100(root='/gemini/code/data', train=False, download=True, transform=transform_test)

    if ratio < 1.0:
        indices = torch.arange(int(len(train_ds) * ratio))
        train_ds = torch.utils.data.Subset(train_ds, indices)
        indices_test = torch.arange(int(len(test_ds) * ratio))
        test_ds = torch.utils.data.Subset(test_ds, indices_test)
    
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=8, pin_memory=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True)
    return train_dl, test_dl

def configure_optimizers(model, lr=1e-3):
    dynamics_params = set()
    regular_params = []
    
    for module in model.modules():
        if isinstance(module, BenchLIFSoftImplicitAdapter):
            for param in module.core.parameters():
                if param.requires_grad:
                    dynamics_params.add(param)
        elif isinstance(module, InpdepFastLIFAdapter):
            # core (InpdepFastLIFDynamics) + param_gen (FastConvParamGenerator, may be None when ablated)
            for param in module.core.parameters():
                if param.requires_grad:
                    dynamics_params.add(param)
            for gen in [module.param_gen, module.param_gen_tau, module.param_gen_R]:
                if gen is None:
                    continue
                for param in gen.parameters():
                    if param.requires_grad:
                        dynamics_params.add(param)
        elif HAS_SPIKINGJELLY and isinstance(module, neuron.ParametricLIFNode):
             for param in module.parameters():
                if param.requires_grad:
                    dynamics_params.add(param)

    for param in model.parameters():
        if param.requires_grad and param not in dynamics_params:
            regular_params.append(param)
            
    dynamics_params = list(dynamics_params)
    print(f"   Optimizer Groups: {len(dynamics_params)} Dynamic Params (Low LR), {len(regular_params)} Regular Params")

    return torch.optim.AdamW([
        {'params': regular_params, 'lr': lr, 'weight_decay': 1e-2},
        {'params': dynamics_params, 'lr': lr * 0.1, 'weight_decay': 0.0}
    ])

import argparse, csv
from itertools import product
import tempfile
import shutil

def reset_net_safe(model: nn.Module):
    """Reset network states if backend supports it."""
    if HAS_SPIKINGJELLY:
        functional.reset_net(model)

def _atomic_torch_save(obj, path: str):
    """Best-effort atomic save to avoid half-written checkpoints.

    - Writes to a unique temp file in the same directory (so os.replace is atomic).
    - Cleans up temp files on failure.
    - Retries a few times, then falls back to direct torch.save.
    """
    abs_path = os.path.abspath(path)
    directory = os.path.dirname(abs_path) or "."
    os.makedirs(directory, exist_ok=True)

    basename = os.path.basename(abs_path)
    last_exc: Exception | None = None

    # Retry a couple of times (filesystem hiccups, concurrent writers, etc.)
    for _ in range(3):
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=f".{basename}.", suffix=".tmp", dir=directory)
            os.close(fd)
            torch.save(obj, tmp_path)
            os.replace(tmp_path, abs_path)
            return
        except Exception as e:
            last_exc = e
            try:
                if tmp_path is not None and os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    # Fallback: try non-atomic direct write
    try:
        torch.save(obj, abs_path)
        return
    except Exception as e:
        # Enrich error with basic diagnostics
        writable = os.access(directory, os.W_OK)
        try:
            du = shutil.disk_usage(directory)
            free_mb = du.free / 1024**2
        except Exception:
            free_mb = float("nan")
        raise RuntimeError(
            f"Checkpoint save failed: path={abs_path} dir_writable={writable} free_mb={free_mb:.1f}; "
            f"last_tmp_error={type(last_exc).__name__ if last_exc else None}: {last_exc}"
        ) from e



def save_checkpoint(
    path: str,
    *,
    model: nn.Module,
    optimizer=None,
    scheduler=None,
    epoch: int,
    metrics: dict,
    model_kwargs: dict,
    cfg_id: str,
    neu: str,
    max_iter: int,
    args,
):
    """Save a complete, easy-to-reload checkpoint.

    This stores everything needed to:
    - recreate the model (model_kwargs)
    - restore weights
    - optionally resume optimizer/scheduler
    - reproduce randomness (python/numpy/torch/cuda RNG states)
    """
    ckpt = {
        "format": "FidLIF/HeavySNN-FPNstyle-checkpoint-v1",
        "cfg_id": cfg_id,
        "neu": neu,
        "max_iter": int(max_iter),
        "epoch": int(epoch),
        "metrics": dict(metrics or {}),
        "model_class": model.__class__.__name__,
        "model_kwargs": dict(model_kwargs),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "args": vars(args) if args is not None else None,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "torch": {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
        },
    }
    _atomic_torch_save(ckpt, path)


def try_save_checkpoint(*args, **kwargs) -> bool:
    """Save checkpoint but never crash training; returns True/False."""
    try:
        save_checkpoint(*args, **kwargs)
        return True
    except Exception as e:
        print(f"checkpoint save failed: {e}")
        return False

def load_checkpoint(path: str, device=None, *, build_optim: bool = False, lr: float = 1e-3):
    """Load checkpoint saved by save_checkpoint.

    Returns: (model, optimizer, scheduler, ckpt_dict)
    """
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("model_class") != "HeavySNN":
        raise ValueError(f"Unsupported model_class: {ckpt.get('model_class')}")

    model_kwargs = ckpt["model_kwargs"]
    model = HeavySNN(**model_kwargs)
    if device is not None:
        model = model.to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    optimizer = None
    scheduler = None
    if build_optim:
        optimizer = configure_optimizers(model, lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=ckpt.get("args", {}).get("epochs", 1))
        if ckpt.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

    return model, optimizer, scheduler, ckpt

def is_oom_error(e: BaseException) -> bool:
    if isinstance(e, torch.cuda.OutOfMemoryError):
        return True
    msg = str(e).lower()
    return isinstance(e, RuntimeError) and ("out of memory" in msg or "cuda out of memory" in msg)

def clear_gpu_full():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats()

def append_row_csv(path: str, row: dict, fieldnames: list[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fieldnames})


class RunningMoments:
    def __init__(self):
        self.n = 0
        self.sum = 0.0
        self.sumsq = 0.0

    def update(self, x: torch.Tensor):
        if isinstance(x, (tuple, list)):
            x = x[0]
        if not torch.is_tensor(x):
            return
        x = x.detach()
        x = x.float()
        self.n += x.numel()
        self.sum += x.sum().item()
        self.sumsq += (x * x).sum().item()

    def mean_var(self):
        if self.n == 0:
            return float("nan"), float("nan")
        mean = self.sum / self.n
        var = self.sumsq / self.n - mean * mean
        if var < 0:  # 浮点误差保护
            var = 0.0
        return float(mean), float(var)




import math
from typing import Callable, Optional

def _as_tensor(out):
    # 兼容某些模块输出 tuple/list/dict 的情况
    if torch.is_tensor(out):
        return out
    if isinstance(out, (tuple, list)) and len(out) > 0:
        return _as_tensor(out[0])
    if isinstance(out, dict) and len(out) > 0:
        return _as_tensor(next(iter(out.values())))
    raise TypeError(f"Unsupported hook output type: {type(out)}")

def _default_binreg_module_filter(name: str, module: nn.Module) -> bool:

    return hasattr(module, "force_step_hard")

class SpikeBinRegHook:
    """
    forward hook 抓取各 LIF 层输出 s（sigmoid spike, in [0,1]），计算：
    - binreg = mean_over_layers( mean_over_elements( s*(1-s) ) )
    - mean_s = mean_over_layers( mean(s) )                      # 监控用（也可用于别的正则）
    - mean_s_pow = mean_over_layers( mean(s**rate_power) )      # 用于“高端质量/发放率”正则（不抬 mid）
    - tail_frac = mean_over_layers( frac(tail_low < s < tail_high) )
    - frac_low/high: frac(s<=eps) / frac(s>=1-eps) (monitor only)
    
    Experimental Module. It was used for exploring spike regularization in the Sigmoid-Heaviside conversion.
    
    However, it does not have a significant effect on the conversion performance.
    
    Actually, we gave up on the conversion so this moudule is not used in the final version of the code.
    """
    def __init__(
        self,
        model: nn.Module,
        *,
        module_filter: Optional[Callable[[str, nn.Module], bool]] = None,
        name_contains: str = "",
        tail_low: float = 0.05,
        tail_high: float = 0.95,
        eps: float = 0.05,
        rate_power: int = 4,
    ):
        self.model = model
        self.module_filter = module_filter or _default_binreg_module_filter
        self.substrs = [s.strip() for s in (name_contains or "").split(",") if s.strip()]
        self.tail_low = float(tail_low)
        self.tail_high = float(tail_high)
        self.eps = float(eps)
        self.rate_power = int(rate_power)

        if self.rate_power < 1:
            raise ValueError(f"rate_power must be >= 1, got {self.rate_power}")

        self.handles = []
        self.names = []
        self.clear()

        for name, m in model.named_modules():
            if not self.module_filter(name, m):
                continue
            if self.substrs and not any(sub in name for sub in self.substrs):
                continue
            self.names.append(name)
            self.handles.append(m.register_forward_hook(self._make_hook(name)))

        if len(self.handles) == 0:
            print(f"[binreg] WARNING: no modules hooked (name_contains={name_contains!r}).")

    def _make_hook(self, name: str):
        def _hook(_m, _inp, out):
            s = _as_tensor(out)

            # 参与反传：不要 detach
            self._bin_terms.append((s * (1.0 - s)).mean())
            self._mean_terms.append(s.mean())

            # 高阶矩：更偏向“逼近 1 的质量”，不会靠抬 mid 来凑指标
            # clamp 是保险：理论上 sigmoid 已经在 [0,1]
            p = self.rate_power
            self._mean_pow_terms.append((s.clamp(0.0, 1.0) ** p).mean())

            # 仅监控：detach
            with torch.no_grad():
                s_det = s.detach()
                self._tail_fracs.append(((s_det > self.tail_low) & (s_det < self.tail_high)).float().mean())
                self._frac_low.append((s_det <= self.eps).float().mean())
                self._frac_high.append((s_det >= 1.0 - self.eps).float().mean())
        return _hook

    def clear(self):
        self._bin_terms = []
        self._mean_terms = []
        self._mean_pow_terms = []
        self._tail_fracs = []
        self._frac_low = []
        self._frac_high = []

    def binreg(self) -> torch.Tensor:
        if len(self._bin_terms) == 0:
            return torch.zeros((), device=next(self.model.parameters()).device)
        return torch.stack(self._bin_terms).mean()

    def mean_s(self) -> torch.Tensor:
        if len(self._mean_terms) == 0:
            return torch.zeros((), device=next(self.model.parameters()).device)
        return torch.stack(self._mean_terms).mean()

    def mean_s_pow(self) -> torch.Tensor:
        if len(self._mean_pow_terms) == 0:
            return torch.zeros((), device=next(self.model.parameters()).device)
        return torch.stack(self._mean_pow_terms).mean()

    def tail_frac(self) -> float:
        if len(self._tail_fracs) == 0:
            return float("nan")
        return float(torch.stack(self._tail_fracs).mean().cpu().item())

    def frac_low(self) -> float:
        if len(self._frac_low) == 0:
            return float("nan")
        return float(torch.stack(self._frac_low).mean().cpu().item())

    def frac_high(self) -> float:
        if len(self._frac_high) == 0:
            return float("nan")
        return float(torch.stack(self._frac_high).mean().cpu().item())

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

def binreg_lambda_at_epoch(
    epoch: int,
    *,
    total_epochs: int,
    lambda_max: float,
    lambda_min: float = 0.0,
    schedule: str = "linear",     # none | linear | cosine | poly
    warmup_epochs: int = 0,
    poly_power: float = 1.0,
) -> float:
    if lambda_max <= 0:
        return 0.0

    lam_max = float(lambda_max)
    lam_min = float(lambda_min)
    if lam_min < 0:
        lam_min = 0.0
    if lam_min > lam_max:
        lam_min = lam_max

    E = max(int(total_epochs), 1)
    e = max(int(epoch), 1)

    # 0..1 的主进度（仍按 epoch）
    t = min(e / E, 1.0)

    if schedule == "none":
        s = 1.0
    elif schedule == "linear":
        s = t
    elif schedule == "cosine":
        s = 0.5 * (1.0 - math.cos(math.pi * t))
    elif schedule == "poly":
        s = t ** float(poly_power)
    else:
        raise ValueError(f"Unknown binreg schedule: {schedule}")

    if warmup_epochs and warmup_epochs > 0:
        w = min(e / max(int(warmup_epochs), 1), 1.0)
    else:
        w = 1.0

    return lam_min + (lam_max - lam_min) * s * w



@torch.no_grad()
def eval_acc(model: nn.Module, loader, device, *, step_hard: bool, return_stats=False, debug_one_batch: bool = False) -> float:
    model.eval()
    if step_hard:
        set_force_step_hard(model, True)
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        pred = out.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)

        reset_net_safe(model)

        if debug_one_batch:
            break

    if step_hard:
        set_force_step_hard(model, False)

    acc = correct / max(total, 1)
    return acc, None
    
    
    
def safe_cfg_name(s: str) -> str:
    return str(s).replace("/", "_").replace(" ", "").replace(":", "_")

def make_cfg_id(neu: str, max_iter: int, T: int, C: int, S: int, args) -> str:
    rep_dim = int(C) * int(S)
    return safe_cfg_name(
        f"{args.arch}_{neu}_T{T}_C{C}_S{S}_rep{rep_dim}_mi{max_iter}_temp{args.temperature}_tol{args.tol}"
    )


def run_one_config(neu: str, max_iter: int, T: int, C: int, S: int, args, train_dl, test_dl, device, out_dir: str):
    cfg_id = make_cfg_id(neu, max_iter, T, C, S, args)
    run_dir = os.path.join(out_dir, "runs")
    csv_path = os.path.join(run_dir, f"{cfg_id}.csv")

    fieldnames = [
        "config", "neu", "max_iter", "T", "C", "S", "rep_dim",
        "epoch",
        "train_loss", "train_acc",
        "train_ce", "train_bin",
        "mean_rate",
        "test_acc",
        "step_test_acc",
        # ===== 新增统计列 =====
        "para_lif1_mean", "para_lif1_var",
        "para_lif2_mean", "para_lif2_var",
        "step_lif1_mean", "step_lif1_var",
        "step_lif2_mean", "step_lif2_var",
        # =====================
        "time_s",
        "mem_peak_mb",
        "status", "oom_msg"
    ]

    # 每个配置开跑前：固定种子 + 清理
    set_seed(args.seed)
    clear_gpu_full()

    # checkpoints: one folder per config
    ckpt_dir = os.path.join(out_dir, "checkpoints", cfg_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    best_test_acc = -1.0
    best_step_acc = -1.0
    best_test_path = os.path.join(ckpt_dir, "best_test.pt")
    best_step_path = os.path.join(ckpt_dir, "best_step.pt")
    last_path = os.path.join(ckpt_dir, "last.pt")

    model = None
    optimizer = None
    try:
        if args.arch == "cifarwrap":
            model_kwargs = dict(
                neu=neu,
                channels=int(C),
                T_steps=int(T),
                H=int(S),                    # 目前固定 S=32. 即sCIFAR的原始配置
                class_num=100,
                in_channels=3,
                temp_sche=args.temp_sche,
                is_sample=args.is_sample,
                iter_method="analytic_ste",
                tau=args.tau,
                tol=args.tol,
                temperature=args.temperature,
                schedule_method=args.schedule_method,
                output_spike_hard=args.output_spike_hard,
                max_iter=int(max_iter),
                # InpdepFastLIF-specific (ignored by other neurons)
                tau_min=args.tau_min,
                tau_max=args.tau_max,
                R_max=args.R_max,
                R_min=args.R_min,
                param_grad_scale=args.param_grad_scale,
                d_inner=args.d_inner,
                kernel_size=args.kernel_size,
                input_dependent=not args.disable_input_dep,
            )
            model = SMNISTCIFARWrapper(**model_kwargs).to(device)
        else:
            model_kwargs = dict(
                neuron_type=neu,
                hidden_size=args.hidden_size,
                output_size=100,
                T=int(T),
                C=int(C),
                S=int(S),
                tau=args.tau,
                temp_sche=args.temp_sche,
                schedule_method=args.schedule_method,
                temperature=args.temperature,
                output_spike_hard=args.output_spike_hard,
                is_sample=args.is_sample,
                max_iter=int(max_iter),
                tol=args.tol,
                # InpdepFastLIF-specific (ignored by other neurons)
                tau_min=args.tau_min,
                tau_max=args.tau_max,
                R_max=args.R_max,
                R_min=args.R_min,
                param_grad_scale=args.param_grad_scale,
                d_inner=args.d_inner,
                kernel_size=args.kernel_size,
                input_dependent=not args.disable_input_dep,
            )
            model = HeavySNNRep(**model_kwargs).to(device)


        binreg_hook = SpikeBinRegHook(
            model,
            name_contains=args.binreg_name_contains,
            tail_low=args.binreg_tail_low,
            tail_high=args.binreg_tail_high,
            eps=args.rate_eps,
            rate_power=args.rate_moment_power,
        )
        
        print(f"[binreg] hooked {len(binreg_hook.names)} modules")
        if len(binreg_hook.names) > 0:
            for n in binreg_hook.names[:10]:
                print("  -", n)
            if len(binreg_hook.names) > 10:
                print("  ...")
        
        
        if args.breakpoint:
            breakpoint()
        optimizer = configure_optimizers(model, lr=args.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        criterion = nn.CrossEntropyLoss()
        
        p_rate = args.rate_target
        
        for epoch in range(1, args.epochs + 1):
            clear_gpu_full()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            lam_bin = binreg_lambda_at_epoch(
                epoch,
                total_epochs=args.epochs,
                lambda_max=args.binreg_lambda_max,
                lambda_min=args.binreg_lambda_min,
                schedule=args.binreg_schedule,
                warmup_epochs=args.binreg_warmup_epochs,
                poly_power=args.binreg_poly_power,
            )

            beta_rate = binreg_lambda_at_epoch(
                epoch,
                total_epochs=args.epochs,
                lambda_max=args.rate_beta_max,
                lambda_min=args.rate_beta_min,
                schedule=args.rate_schedule,
                warmup_epochs=args.rate_warmup_epochs,
                poly_power=args.rate_poly_power,
            )

            # 额外统计（可选）
            total_ce = 0.0
            total_bin = 0.0
            
            
            try:
                for x, y in tqdm(train_dl, desc=f"[{cfg_id}] Ep{epoch} Train", leave=False):
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    
                    binreg_hook.clear()  
                    out = model(x)
                    ce = criterion(out, y)
                    
                    binreg = binreg_hook.binreg()
                    
                    
                    rate_pow = binreg_hook.mean_s_pow()          # E[s^p]，p=rate_moment_power
                    rate_loss = (rate_pow - p_rate).pow(2)
                    loss = ce + lam_bin * binreg + beta_rate * rate_loss
                                        
                    
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * y.size(0)
                    total_ce += ce.item() * y.size(0)
                    total_bin += float(binreg.detach().cpu().item()) * y.size(0)
                    
                    
                    pred = out.argmax(dim=1)
                    correct += (pred == y).sum().item()
                    total += y.size(0)
                    reset_net_safe(model)
                    
                    ## DEBUG ONLY START
                    if args.debug_one_batch:
                        break
                    ## DEBUG ONLY END

            except Exception as e:
                if is_oom_error(e):
                    # 记录 OOM（epoch 级别），并中止该配置
                    clear_gpu_full()
                    append_row_csv(csv_path, {
                        "config": cfg_id, "neu": neu, "max_iter": max_iter,
                        "epoch": epoch,
                        "status": "OOM",
                        "oom_msg": str(e)[:200],
                    }, fieldnames)
                    return {"config": cfg_id, "csv_path": csv_path, "status": "OOM"}
                raise  # 非 OOM：让程序崩溃停止

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_cost = time.perf_counter() - t0

            train_loss = total_loss / max(total, 1)
            train_acc = correct / max(total, 1)

            
            train_ce = total_ce / max(total, 1)
            train_bin = total_bin / max(total, 1)
            tail = binreg_hook.tail_frac()

            mean_s = float(binreg_hook.mean_s().detach().cpu().item())
            frac_lo = binreg_hook.frac_low()
            frac_hi = binreg_hook.frac_high()
            print(
                f"[{cfg_id}] Ep{epoch} "
                f"binreg(lam={lam_bin:.4g}, raw={train_bin:.5g}) "
                f"rate(beta={beta_rate:.4g}, mean_s={mean_s:.5g}, target={p_rate:.3g}) "
                f"mid({args.binreg_tail_low}-{args.binreg_tail_high})={tail:.5g} "
                f"low<=eps({args.rate_eps})={frac_lo:.5g} high>=1-eps={frac_hi:.5g} "
                f"ce={train_ce:.5g}"
            )

            
            # 并行与单步测试
            print("testing for para")
            test_acc, para_stats = eval_acc(model, test_dl, device, step_hard=False, return_stats=True, debug_one_batch=args.debug_one_batch)
            print("testing for step")
            step_test_acc, step_stats = eval_acc(model, test_dl, device, step_hard=True, return_stats=True, debug_one_batch=args.debug_one_batch)
            # 保存最优模型（每个 config 独立保存）
            # - best_test.pt: 以 test_acc 为准
            # - best_step.pt: 以 step_test_acc 为准
            if test_acc > best_test_acc:
                best_test_acc = float(test_acc)
                try_save_checkpoint(
                    best_test_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics={
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "test_acc": test_acc,
                        "step_test_acc": step_test_acc,
                        "criterion": "test_acc",
                        "train_ce": train_ce,
                        "train_bin": train_bin,
                        "mean_rate": mean_s,
                    },
                    model_kwargs=model_kwargs,
                    cfg_id=cfg_id,
                    neu=neu,
                    max_iter=max_iter,
                    args=args,
                )

            if step_test_acc > best_step_acc:
                best_step_acc = float(step_test_acc)
                try_save_checkpoint(
                    best_step_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics={
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "test_acc": test_acc,
                        "step_test_acc": step_test_acc,
                        "criterion": "step_test_acc",
                        "train_ce": train_ce,
                        "train_bin": train_bin,
                        "mean_rate": mean_s,
                    },
                    model_kwargs=model_kwargs,
                    cfg_id=cfg_id,
                    neu=neu,
                    max_iter=max_iter,
                    args=args,
                )

            mem_peak = (torch.cuda.max_memory_allocated() / 1024**2) if torch.cuda.is_available() else 0.0

            scheduler.step()

            # 始终保存 last（方便继续训练/排错）
            try_save_checkpoint(
                last_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics={
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "test_acc": test_acc,
                    "step_test_acc": step_test_acc,
                    "criterion": "last",
                    "train_ce": train_ce,
                    "train_bin": train_bin,
                    "mean_rate": mean_s,
                },
                model_kwargs=model_kwargs,
                cfg_id=cfg_id,
                neu=neu,
                max_iter=max_iter,
                args=args,
            )

            if para_stats is None:
                para_stats = {"lif1_mean": float("nan"), "lif1_var": float("nan"), "lif2_mean": float("nan"), "lif2_var": float("nan")}
            if step_stats is None:
                step_stats = {"lif1_mean": float("nan"), "lif1_var": float("nan"), "lif2_mean": float("nan"), "lif2_var": float("nan")}
            
            temporary_row = {
                "config": cfg_id, "neu": neu, "max_iter": max_iter,
                "T": T,
                "C": int(C),
                "S": int(S),
                "rep_dim": int(C) * int(S),
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_ce": train_ce,
                "train_bin": train_bin,
                "mean_rate": mean_s,
                "test_acc": test_acc,
                "step_test_acc": step_test_acc,
                "para_lif1_mean": para_stats["lif1_mean"],
                "para_lif1_var":  para_stats["lif1_var"],
                "para_lif2_mean": para_stats["lif2_mean"],
                "para_lif2_var":  para_stats["lif2_var"],

                "step_lif1_mean": step_stats["lif1_mean"],
                "step_lif1_var":  step_stats["lif1_var"],
                "step_lif2_mean": step_stats["lif2_mean"],
                "step_lif2_var":  step_stats["lif2_var"],
                "time_s": t_cost,
                "mem_peak_mb": mem_peak,
                "status": "OK",
                "oom_msg": "",
            }
            
            
            
            append_row_csv(csv_path, temporary_row, fieldnames)

        return {"config": cfg_id, "csv_path": csv_path, "status": "OK"}

    except Exception as e:
        # 这里只处理“模型构建就 OOM”的情况：同样记录到 csv，并返回 OOM；其他异常直接抛出
        if is_oom_error(e):
            clear_gpu_full()
            append_row_csv(csv_path, {
                "config": cfg_id, "neu": neu, "max_iter": max_iter,
                "epoch": 0,
                "status": "OOM",
                "oom_msg": str(e)[:200],
            }, fieldnames)
            return {"config": cfg_id, "csv_path": csv_path, "status": "OOM"}
        raise
    finally:
        # 无论如何都释放，避免 sweep 时累积
        try:
            del model, optimizer
        except Exception:
            pass
        
        try:
            binreg_hook.remove()
        except Exception:
            pass
        
        clear_gpu_full()
        
def summarize_one_config(csv_path: str) -> dict:
    df = pd.read_csv(csv_path)
    cfg = df["config"].iloc[0] if not df.empty else os.path.basename(csv_path)
    C = int(df["C"].iloc[0]) if ("C" in df.columns and not df.empty) else -1
    S = int(df["S"].iloc[0]) if ("S" in df.columns and not df.empty) else -1
    rep_dim = int(df["rep_dim"].iloc[0]) if ("rep_dim" in df.columns and not df.empty) else (C * S if C > 0 and S > 0 else -1)
    # 如果整个配置 OOM（只有 OOM 行或没有 OK 行）
    ok = df[df["status"] == "OK"].copy() if "status" in df.columns else df.copy()
    if ok.empty:
        oom_row = df[df["status"] == "OOM"].tail(1)
        oom_epoch = int(oom_row["epoch"].iloc[0]) if not oom_row.empty else -1
        oom_msg = str(oom_row["oom_msg"].iloc[0]) if (not oom_row.empty and "oom_msg" in oom_row.columns) else ""
        return {
            "config": cfg,
            "status": "OOM",
            "oom_epoch": oom_epoch,
            "oom_msg": oom_msg,
            "T": int(df["T"].iloc[0]) if ("T" in df.columns and not df.empty) else -1,
            "C": C,
            "S": S,
            "rep_dim": rep_dim,
        }

    # best train
    r_train = ok.loc[ok["train_acc"].idxmax()]
    # best test
    r_test = ok.loc[ok["test_acc"].idxmax()]
    # best step
    r_step = ok.loc[ok["step_test_acc"].idxmax()]

    peak_mem = float(ok["mem_peak_mb"].max()) if "mem_peak_mb" in ok.columns else float("nan")

    return {
        "config": cfg,
        "status": "OK",
        "peak_mem_mb": peak_mem,
        "T": int(df["T"].iloc[0]) if ("T" in df.columns and not df.empty) else -1,
        "C": C,
        "S": S,
        "rep_dim": rep_dim,
        "best_train_acc": float(r_train["train_acc"]),
        "best_train_epoch": int(r_train["epoch"]),
        "test_acc_at_best_train": float(r_train["test_acc"]),
        "step_acc_at_best_train": float(r_train["step_test_acc"]),

        "best_test_acc": float(r_test["test_acc"]),
        "best_test_epoch": int(r_test["epoch"]),
        "train_acc_at_best_test": float(r_test["train_acc"]),
        "step_acc_at_best_test": float(r_test["step_test_acc"]),

        "best_step_acc": float(r_step["step_test_acc"]),
        "best_step_epoch": int(r_step["epoch"]),
        "train_acc_at_best_step": float(r_step["train_acc"]),
        "test_acc_at_best_step": float(r_step["test_acc"]),
        
        # ===== best test acc epoch 的一致性统计 =====
        # Only used in HeavySNN, not for CIFAR10Net
        # When using CIFAR10Net, these values will be NaN, which does not mean the model is invalid. 
        
        "best_test_para_lif1_mean": float(r_test["para_lif1_mean"]),
        "best_test_para_lif1_var":  float(r_test["para_lif1_var"]),
        "best_test_para_lif2_mean": float(r_test["para_lif2_mean"]),
        "best_test_para_lif2_var":  float(r_test["para_lif2_var"]),
        "best_test_step_lif1_mean": float(r_test["step_lif1_mean"]),
        "best_test_step_lif1_var":  float(r_test["step_lif1_var"]),
        "best_test_step_lif2_mean": float(r_test["step_lif2_mean"]),
        "best_test_step_lif2_var":  float(r_test["step_lif2_var"]),

        # ===== best step test acc epoch 的一致性统计 =====
        # Only used in HeavySNN, not for CIFAR10Net
        # When using CIFAR10Net, these values will be NaN, which does not mean the model is invalid. 
        
        "best_step_para_lif1_mean": float(r_step["para_lif1_mean"]),
        "best_step_para_lif1_var":  float(r_step["para_lif1_var"]),
        "best_step_para_lif2_mean": float(r_step["para_lif2_mean"]),
        "best_step_para_lif2_var":  float(r_step["para_lif2_var"]),
        "best_step_step_lif1_mean": float(r_step["step_lif1_mean"]),
        "best_step_step_lif1_var":  float(r_step["step_lif1_var"]),
        "best_step_step_lif2_mean": float(r_step["step_lif2_mean"]),
        "best_step_step_lif2_var":  float(r_step["step_lif2_var"]),
    }
    
def _iter_cfgs(args):
    
    if args.arch == "cifarwrap":
        H_fixed = int(args.S)   # 约定：S 当 H，固定 32
        for T in args.T_list:
            for C in args.C_list:
                yield {"T": int(T), "C": int(C), "S": H_fixed}
        return
    
    # 1) baseline first (对齐 CIFAR10Net: T=32, C=128, S=32)
    if args.baseline_first:
        yield {"T": int(args.baseline_T), "C": int(args.baseline_C), "S": int(args.baseline_S)}

    # 2) scan
    if args.cs_scan_mode == "factor":
        rep = int(args.rep_dim)
        for C in args.C_list:
            C = int(C)
            if C <= 0 or rep % C != 0:
                continue
            S = rep // C
            if args.S_list is not None and len(args.S_list) > 0 and int(S) not in set(map(int, args.S_list)):
                continue
            for T in args.T_list:
                yield {"T": int(T), "C": int(C), "S": int(S)}
    else:
        for T in args.T_list:
            for C in args.C_list:
                for S in args.S_list:
                    yield {"T": int(T), "C": int(C), "S": int(S)}


def sweep(args, train_dl, test_dl, device):
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    summary_path = os.path.join(out_dir, "summary.csv")
    summary_fields = [
        "config", "status", "oom_epoch", "oom_msg",
        "neu", "max_iter", "T", "C", "S", "rep_dim",
        "peak_mem_mb",
        "best_train_acc", "best_train_epoch", "test_acc_at_best_train", "step_acc_at_best_train",
        "best_test_acc", "best_test_epoch", "train_acc_at_best_test", "step_acc_at_best_test",
        "best_step_acc", "best_step_epoch", "train_acc_at_best_step", "test_acc_at_best_step",
        "best_test_para_lif1_mean", "best_test_para_lif1_var",
        "best_test_para_lif2_mean", "best_test_para_lif2_var",
        "best_test_step_lif1_mean", "best_test_step_lif1_var",
        "best_test_step_lif2_mean", "best_test_step_lif2_var",
        "best_step_para_lif1_mean", "best_step_para_lif1_var",
        "best_step_para_lif2_mean", "best_step_para_lif2_var",
        "best_step_step_lif1_mean", "best_step_step_lif1_var",
        "best_step_step_lif2_mean", "best_step_step_lif2_var",
    ]

    for neu, mi in product(args.neu_list, args.max_iter_list):
        seen = set()
        for cfg in _iter_cfgs(args):
            T, C, S = cfg["T"], cfg["C"], cfg["S"]
            key = (str(neu), int(mi), int(T), int(C), int(S))
            if key in seen:
                continue
            seen.add(key)

            print(f"\n==== Running config: neu={neu}, max_iter={int(mi)}, T={T}, C={C}, S={S}, rep_dim={C*S} ====")
            result = run_one_config(neu, int(mi), T, C, S, args, train_dl, test_dl, device, out_dir)
            summ = summarize_one_config(result["csv_path"])

            # 补齐 summary 的 neu/max_iter（summarize_one_config 里不一定有）
            summ["neu"] = neu
            summ["max_iter"] = int(mi)

            append_row_csv(summary_path, summ, summary_fields)
            print(f"[done] {summ['config']} status={summ['status']}")
            
def parse_args():
    p = argparse.ArgumentParser()

    
    p.add_argument("--arch", type=str, default="cifarwrap", choices=["heavyrep", "cifarwrap"])
    # 数据/训练
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--data-ratio", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=2026)

    # HeavySNN 超参（由命令行控制）
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--T", type=int, default=784)
    p.add_argument("--T-list", type=int, nargs="+", default=None)  # 新增：用于 sweep
    p.add_argument("--tau", type=float, default=1.444)
    p.add_argument("--tol", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=12.0)
    p.add_argument("--temp-sche", action="store_true")
    p.add_argument("--schedule-method", type=str, default="enlarge", choices=["enlarge","shrink"])
    p.add_argument("--output-spike-hard", action="store_true")
    p.add_argument("--is-sample", action="store_true")
    # InpdepFastLIF 专用参数（对其他神经元无影响）
    p.add_argument("--tau-min", type=float, default=0.1,
                   help="Min tau for input-dependent LIF")
    p.add_argument("--tau-max", type=float, default=5.0,
                   help="Max tau for input-dependent LIF (prevents NaN)")
    p.add_argument("--R-max", type=float, default=5.0,
                   help="Max input gain for inpdep LIF")
    p.add_argument("--R-min", type=float, default=0.0,
                   help="Max input gain for inpdep LIF")
    p.add_argument("--param-grad-scale", type=float, default=1.0,
                   help="Gradient scale for param generator")
    p.add_argument("--d-inner", type=int, default=None,
                   help="Hidden dim of param generator MLP")
    p.add_argument("--kernel-size", type=int, default=4,
                   help="Conv1d kernel size for param generator")
    p.add_argument("--disable-input-dep", action="store_true",
                   help="ablate input-dependent module (InpdepFastLIF): tau/R depend only on base, no param_gen")

    
    # ===== 新增：C/S 扫描参数（用于对齐 CIFAR10Net 规模）=====
    p.add_argument("--C", type=int, default=128)     # dynamics 通道数（CIFAR 对齐：128）
    p.add_argument("--S", type=int, default=32)      # 重复维/空间维（CIFAR 对齐：32）

    p.add_argument("--C-list", type=int, nargs="+", default=None)
    p.add_argument("--S-list", type=int, nargs="+", default=None)

    # 扫描模式：
    # - grid:  笛卡尔积扫 (C_list x S_list x T_list)
    # - factor: 固定 rep_dim=C*S，只扫 C_list，S=rep_dim//C（要求整除）
    p.add_argument("--cs-scan-mode", type=str, default="factor", choices=["factor", "grid"])
    p.add_argument("--rep-dim", type=int, default=128 * 32)  # 默认对齐 CIFAR: 4096

    # baseline（保证第一条先跑同等规模）
    p.add_argument("--baseline-first", action="store_true")
    p.add_argument("--baseline-T", type=int, default=32)
    p.add_argument("--baseline-C", type=int, default=128)
    p.add_argument("--baseline-S", type=int, default=32)

    # debug 控制（避免 sweep 卡住/无效）
    p.add_argument("--debug-one-batch", action="store_true")
    p.add_argument("--breakpoint", action="store_true")
    
    # sweep 参数（笛卡尔积）
    p.add_argument("--neu-list", type=str, nargs="+", required=True)
    p.add_argument("--max-iter-list", type=int, nargs="+", required=True)

    p.add_argument("--out-dir", type=str, default="/gemini/out/CIFAR10_sweep")
    
    
    # ===== binarize regularization: s(1-s) =====
    p.add_argument("--binreg-lambda-max", type=float, default=0.0,
                   help="max coefficient for s(1-s) regularization (0 disables)")
    p.add_argument("--binreg-schedule", type=str, default="linear",
                   choices=["none", "linear", "cosine", "poly"],
                   help="how lambda increases with epoch")
    p.add_argument("--binreg-warmup-epochs", type=int, default=0,
                   help="extra warmup multiplier for lambda (0 disables)")
    p.add_argument("--binreg-poly-power", type=float, default=1.0,
                   help="power for poly schedule")
    p.add_argument("--binreg-name-contains", type=str, default="",
                   help="comma-separated substrings to select modules by name; empty means all force_step_hard modules")
    p.add_argument("--binreg-tail-low", type=float, default=0.1)
    p.add_argument("--binreg-tail-high", type=float, default=0.2)
    p.add_argument("--binreg-lambda-min", type=float, default=0.0,
               help="min coefficient for s(1-s) regularization (>=0). Non-zero means regularization is ON from epoch 1.")
    
    # ===== firing-rate regularization: beta * (E[s] - p)^2 =====
    p.add_argument("--rate-target", type=float, default=0.10,
                   help="target mean firing rate p for sigmoid spikes (over hooked layers)")
    p.add_argument("--rate-beta-max", type=float, default=0.0,
                   help="max coefficient beta for firing-rate regularization (0 disables)")
    p.add_argument("--rate-schedule", type=str, default="linear",
                   choices=["none", "linear", "cosine", "poly"],
                   help="how beta increases with epoch")
    p.add_argument("--rate-warmup-epochs", type=int, default=0,
                   help="warmup for beta (0 disables)")
    p.add_argument("--rate-poly-power", type=float, default=1.0,
                   help="power for poly schedule")
    p.add_argument("--rate-eps", type=float, default=0.05,
                   help="eps for monitoring frac_low/frac_high: low<=eps, high>=1-eps")
    p.add_argument("--rate-beta-min", type=float, default=0.0,
               help="min coefficient beta for high-order firing regularization (>=0). Non-zero means regularization is ON from epoch 1.")
    p.add_argument("--rate-moment-power", type=int, default=2,
               help="use E[s^p] (p>=1) as firing statistic; larger p focuses on near-1 mass and avoids lifting mid.")
    
    args = p.parse_args()
    if args.T_list is None:
        args.T_list = [args.T]
    if args.C_list is None:
        args.C_list = [args.C]
    if args.S_list is None:
        args.S_list = [args.S]
    
    return args
    

if __name__ == "__main__":
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_dl, test_dl = get_cifar_loader(args.batch_size, args.data_ratio)

    sweep(args, train_dl, test_dl, device)