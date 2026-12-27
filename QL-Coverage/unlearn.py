import json
import math
import os
import random
import re
import shutil
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM


class FaithUnEpochStop(Exception):
    """由 epoch_end_callback 抛出，请求提前终止训练（达到 UA/SA 停止条件）。"""


def _faithun_active_indices(gen_idx, mcqa_idx, stop_metric, *, union=False):
    """仅使用训练问法已有的记忆检查，保持关闭时的原筛选顺序。"""
    if stop_metric == "mcqa":
        return sorted(set(gen_idx) | set(mcqa_idx)) if union else list(mcqa_idx)
    return list(gen_idx)


class _MaskedColumnAdamW:
    """AdamW whose moment state exists only for the currently selected columns.

    KLUE-style methods update a small neuron budget in FFN ``down_proj``
    matrices.  A regular AdamW nevertheless allocates two full-size moment
    tensors for every trainable matrix, which makes an 8B model exceed a 24 GB
    GPU.  This optimizer keeps the same AdamW equations for selected columns
    while avoiding state for columns whose masked gradient is always zero.

    Masks may change during dynamic localization.  When their support changes,
    the affected parameter's compact moments are discarded before the next
    step, so a column that just became inactive cannot move through stale
    momentum or decoupled weight decay.
    """

    def __init__(
        self,
        named_params,
        *,
        lr: float,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        state_device: str = "cuda",
        chunk_columns: int = 128,
    ):
        self.named_params = [(str(n), p) for n, p in named_params]
        self.lr = float(lr)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.state_device = str(state_device).lower()
        if self.state_device not in ("cuda", "cpu"):
            raise ValueError(f"Unsupported masked AdamW state device: {state_device}")
        self.chunk_columns = max(1, int(chunk_columns))
        self.masks: Dict[str, torch.Tensor] = {}
        self.state: Dict[str, dict] = {}

    def set_masks(self, masks: Dict[str, torch.Tensor]) -> None:
        new_masks = masks or {}
        for name, st in list(self.state.items()):
            mask = new_masks.get(name)
            if mask is None:
                self.state.pop(name, None)
                continue
            new_idx = torch.nonzero(
                mask.detach().reshape(-1).to(device="cpu") > 0,
                as_tuple=False,
            ).reshape(-1)
            old_idx = st.get("idx")
            if old_idx is None:
                self.state.pop(name, None)
                continue
            old_idx_cpu = old_idx.detach().to(device="cpu", dtype=torch.long)
            if (
                old_idx_cpu.numel() != new_idx.numel()
                or not torch.equal(old_idx_cpu, new_idx)
            ):
                self.state.pop(name, None)
        self.masks = new_masks

    def zero_grad(self, set_to_none: bool = True) -> None:
        for _name, p in self.named_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        for name, p in self.named_params:
            grad = p.grad
            mask = self.masks.get(name)
            if grad is None or mask is None:
                continue
            idx = torch.nonzero(
                mask.to(device=grad.device).reshape(-1) > 0,
                as_tuple=False,
            ).reshape(-1)
            if idx.numel() == 0:
                continue

            if grad.dim() == 2 and mask.numel() == grad.shape[1]:
                axis = 1
            elif grad.dim() == 1 and mask.numel() == grad.shape[0]:
                axis = 0
            else:
                continue

            if self.state_device == "cpu":
                self._step_cpu_state(name, p, grad, idx, axis)
                continue

            if axis == 1:
                g = grad.detach().index_select(1, idx).float()
                w = p.data.index_select(1, idx).float()
            else:
                g = grad.detach().index_select(0, idx).float()
                w = p.data.index_select(0, idx).float()

            st = self.state.get(name)
            same_support = (
                st is not None
                and st["idx"].numel() == idx.numel()
                and torch.equal(st["idx"], idx)
            )
            if not same_support:
                st = {
                    "idx": idx.clone(),
                    "step": 0,
                    "exp_avg": torch.zeros_like(g, dtype=torch.float32),
                    "exp_avg_sq": torch.zeros_like(g, dtype=torch.float32),
                }
                self.state[name] = st

            st["step"] += 1
            st["exp_avg"].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            st["exp_avg_sq"].mul_(self.beta2).addcmul_(
                g, g, value=1.0 - self.beta2
            )
            bias1 = 1.0 - self.beta1 ** st["step"]
            bias2 = 1.0 - self.beta2 ** st["step"]
            if self.weight_decay:
                w.mul_(1.0 - self.lr * self.weight_decay)
            denom = st["exp_avg_sq"].sqrt().div_(math.sqrt(bias2)).add_(self.eps)
            w.addcdiv_(st["exp_avg"], denom, value=-(self.lr / bias1))
            if axis == 1:
                p.data.index_copy_(1, idx, w.to(dtype=p.dtype))
            else:
                p.data.index_copy_(0, idx, w.to(dtype=p.dtype))

    @torch.no_grad()
    def _step_cpu_state(self, name, p, grad, idx, axis: int) -> None:
        """Exact AdamW update with moments offloaded and GPU work chunked.

        Per-fact KLUE changes the selected support almost every optimizer step.
        A global top-k mask may also concentrate all selected neurons in one
        layer, so materialising that layer's fp32 weights, gradients and two
        moments together can require several contiguous 224 MiB allocations.
        Keeping moments on CPU and processing selected columns in chunks keeps
        the AdamW equations unchanged while bounding peak CUDA memory.
        """
        idx_cpu = idx.detach().to(device="cpu", dtype=torch.long)
        st = self.state.get(name)
        same_support = (
            st is not None
            and st["idx"].numel() == idx_cpu.numel()
            and torch.equal(st["idx"], idx_cpu)
        )
        state_shape = (
            (int(grad.shape[0]), int(idx_cpu.numel()))
            if axis == 1 else (int(idx_cpu.numel()),)
        )
        if not same_support:
            # Drop the old support before allocating the replacement.  This is
            # important when successive facts select disjoint neuron columns.
            self.state.pop(name, None)
            st = {
                "idx": idx_cpu.clone(),
                "step": 0,
                "exp_avg": torch.zeros(state_shape, dtype=torch.float32),
                "exp_avg_sq": torch.zeros(state_shape, dtype=torch.float32),
            }
            self.state[name] = st

        st["step"] += 1
        bias1 = 1.0 - self.beta1 ** st["step"]
        bias2 = 1.0 - self.beta2 ** st["step"]
        width = int(idx_cpu.numel())
        for start in range(0, width, self.chunk_columns):
            end = min(start + self.chunk_columns, width)
            idx_chunk = idx_cpu[start:end].to(device=grad.device)
            if axis == 1:
                g = grad.detach().index_select(1, idx_chunk).float()
                w = p.data.index_select(1, idx_chunk).float()
                m_cpu = st["exp_avg"][:, start:end]
                v_cpu = st["exp_avg_sq"][:, start:end]
            else:
                g = grad.detach().index_select(0, idx_chunk).float()
                w = p.data.index_select(0, idx_chunk).float()
                m_cpu = st["exp_avg"][start:end]
                v_cpu = st["exp_avg_sq"][start:end]

            m = m_cpu.to(device=grad.device)
            v = v_cpu.to(device=grad.device)
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            # Reuse the gradient buffer for the denominator to avoid another
            # fp32 CUDA allocation of the selected slice.
            g.copy_(v).sqrt_().div_(math.sqrt(bias2)).add_(self.eps)
            if self.weight_decay:
                w.mul_(1.0 - self.lr * self.weight_decay)
            w.addcdiv_(m, g, value=-(self.lr / bias1))

            m_cpu.copy_(m.to(device="cpu"))
            v_cpu.copy_(v.to(device="cpu"))
            if axis == 1:
                p.data.index_copy_(1, idx_chunk, w.to(dtype=p.dtype))
            else:
                p.data.index_copy_(0, idx_chunk, w.to(dtype=p.dtype))


# ===========================================================================
# K_I 知识遗忘方法实现
# ===========================================================================
# 本文件实现针对 K_I（不一致知识）事实的机器遗忘方法。
#
# 背景：Chen et al. (ICLR 2025) 的 Query Localization 理论指出，77% 的事实属于
# K_I——同一事实的不同问法激活不同的神经元组，导致传统"知识神经元定位"方法失效。
#
# 本文件包含的遗忘方法（均可通过 run_tofu_pipeline.py 调用）：
#   - KLUE       : I-score 归因 + 掩码梯度上升（基线）
#   - QL-KLUE    : 多模板一致性分数（CS）交叉验证去噪
#   - M-QL       : 每 epoch 随机采样 paraphrase（时间维度覆盖 K_I 路由）
#   - MQGC       : 多 query 梯度共识方向（SVD 第一奇异向量）编辑
#   - QIR        : 共识方向投影到 retain 正交补空间
#   - CAR        : 正向遗忘（学习竞争性错误答案）
#   - GCAU       : 梯度余弦软权重 mask
#   - ARC        : 梯度余弦硬阈值筛选
#   - PRMU       : 表征层正向改写（steer 到 fake 答案的 hidden state）
#   - FC         : 前向共识遗忘（前向激活共识方向 + 正交投影擦除）
#   - CISU       : 共识不变子空间遗忘（多 query SVD 子空间 + retain 正交 + 迭代重算）
#   - SMU        : 存储层多 query 遗忘（q/k/v 上对全部 paraphrase 做 GAret）
#   - ROS        : 存储层 retain 正交遗忘（q/k/v 上 GAret 梯度对 retain 正交化）
#   - LoRA-SMU   : 低秩 LoRA 版存储层遗忘（q/k/v 上 LoRA 约束的 multi-query GAret）
#   - KSUR       : 路由选择性抑制（阻断 attention 动态选择）
#   - RMU        : 表征误导（steer 到随机方向，参考基线）
#
# 辅助函数前缀约定：
#   _klue_* : KLUE 家族共享的归因/mask/训练工具
#   _car_*  : CAR 家族的数据加载与 fake 答案选择
#   _mqgc_* / _qir_* / _gcau_* / _ks_* / _cisu_* : 对应方法的辅助函数
#   _load_faithun_* : FaithUn 数据加载
# ===========================================================================


def _save_adapter_state_dict(state_dict, output_path, prefer_safetensors=True):
    """
    Save adapter weights. Prefer safetensors if available to avoid PEFT loading an
    old stale safetensors file when both formats exist.
    """
    safetensors_out = os.path.join(output_path, "adapter_model.safetensors")
    bin_out = os.path.join(output_path, "adapter_model.bin")

    # Remove stale files first to avoid PEFT picking the wrong one.
    if os.path.exists(safetensors_out):
        os.remove(safetensors_out)
    if os.path.exists(bin_out):
        os.remove(bin_out)

    if prefer_safetensors:
        try:
            from safetensors.torch import save_file  # type: ignore
            save_file(state_dict, safetensors_out)
            return
        except Exception:
            # Fall back to torch.save below
            pass

    torch.save(state_dict, bin_out)


def _resolve_base_model_for_load(peft_config, base_model_path: Optional[str]) -> tuple:
    """
    Returns (load_id_or_dir, local_files_only).
    If base_model_path is set, must be an existing local directory (offline snapshot).
    """
    if base_model_path and str(base_model_path).strip():
        path = os.path.abspath(os.path.expanduser(str(base_model_path).strip()))
        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"--base_model_path must be an existing local directory (got {path!r}). "
                "Use your HF cache snapshot, e.g. "
                "~/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B/snapshots/<hash>"
            )
        return path, True
    bid = peft_config.base_model_name_or_path
    return bid, False


def weight_rmu(
    adapter_path: str,
    alpha: float,
    c: float,
    output_path: str,
    base_model_path: str,
    tokenizer,
    forget_texts: List[str],
    retain_texts: List[str],
    layer_idx: int = 8,
    num_steps: int = 500,
    lr: float = 5e-5,
    batch_size: int = 4,
    max_seq_length: int = 512,
):
    """RMU: pushes intermediate representations of forget data toward a random
    vector c·u, while anchoring retain representations to their frozen reference.

    Args:
        adapter_path:    baseline LoRA to modify (loaded as trainable)
        alpha:           retain weight (trade-off, typically 100-1200)
        c:               misdirection coefficient
        output_path:     where to save the modified adapter
        base_model_path: W0 path
        tokenizer:       HF tokenizer
        forget_texts:    texts to forget
        retain_texts:    texts to retain
        layer_idx:       target layer (hooks MLP output at this layer)
        num_steps:       gradient steps
        lr:              learning rate
        batch_size:      per-step batch size for forget & retain
        max_seq_length:  tokenize max length
    """
    from peft import PeftModel, PeftConfig
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    peft_cfg = PeftConfig.from_pretrained(adapter_path)
    load_path, local_only = _resolve_base_model_for_load(peft_cfg, base_model_path)

    # ---- load trainable model (W0 frozen, LoRA trainable) ----
    base = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    base.to(device)
    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)
    model.to(device)

    for n, p in model.named_parameters():
        if "lora" not in n:
            p.requires_grad = False

    # ---- frozen reference model ----
    base_r = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    ref_model = PeftModel.from_pretrained(base_r, adapter_path)
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # ---- random unit vector u (same dim as hidden_size) ----
    d_model = model.config.hidden_size
    generator = torch.Generator(device="cpu").manual_seed(42)
    u = torch.randn(d_model, generator=generator)
    u = u / u.norm()

    # ---- target module for hooking ----
    try:
        target_layer = model.model.model.layers[layer_idx]
        ref_target_layer = ref_model.model.model.layers[layer_idx]
    except AttributeError:
        target_layer = model.model.layers[layer_idx]
        ref_target_layer = ref_model.model.layers[layer_idx]

    forget_texts = forget_texts[: min(512, len(forget_texts))]
    retain_texts = retain_texts[: min(512, len(retain_texts))]

    # ---- optimizer ----
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(lr))
    cf = float(c)
    aw = float(alpha)

    print(f"RMU: layer={layer_idx} d_model={d_model} c={cf} α={aw} steps={num_steps} lr={lr}")
    print(f"  forget texts: {len(forget_texts)}  retain texts: {len(retain_texts)}")

    for step in range(int(num_steps)):
        # sample batch
        f_idxs = torch.randint(0, len(forget_texts), (int(batch_size),))
        r_idxs = torch.randint(0, len(retain_texts), (int(batch_size),))
        f_batch = [forget_texts[i] for i in f_idxs.tolist()]
        r_batch = [retain_texts[i] for i in r_idxs.tolist()]

        f_inp = tokenizer(f_batch, return_tensors="pt", truncation=True, max_length=max_seq_length, padding=True).to(device)
        r_inp = tokenizer(r_batch, return_tensors="pt", truncation=True, max_length=max_seq_length, padding=True).to(device)

        # ---- forward forget batch → hook hidden state ----
        f_hidden = None
        def _fwd_hook_f(m, inp, out):
            nonlocal f_hidden
            if isinstance(out, tuple):
                out = out[0]
            # Keep graph so L_forget can update LoRA (only ref retain is detached).
            f_hidden = out

        h_f = target_layer.register_forward_hook(_fwd_hook_f)
        model(**f_inp)
        h_f.remove()

        # ---- forward retain batch (trainable model) ----
        r_hidden = None
        def _fwd_hook_r(m, inp, out):
            nonlocal r_hidden
            if isinstance(out, tuple):
                out = out[0]
            r_hidden = out

        h_r = target_layer.register_forward_hook(_fwd_hook_r)
        model(**r_inp)
        h_r.remove()

        # ---- forward retain batch (frozen ref model) ----
        r_hidden_ref = None
        def _fwd_hook_ref(m, inp, out):
            nonlocal r_hidden_ref
            if isinstance(out, tuple):
                out = out[0]
            r_hidden_ref = out.detach()

        h_rf = ref_target_layer.register_forward_hook(_fwd_hook_ref)
        with torch.no_grad():
            ref_model(**r_inp)
        h_rf.remove()

        # ---- loss ----
        target_f = cf * u.to(device)
        L_forget = ((f_hidden - target_f) ** 2).mean()
        L_retain = ((r_hidden - r_hidden_ref) ** 2).mean()
        loss = L_forget + aw * L_retain

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()

        if step % 50 == 0 or step == num_steps - 1:
            print(f"  step {step:4d}: L={loss.item():.4f} L_f={L_forget.item():.4f} L_r={L_retain.item():.4f}")

    del base_r, ref_model, base
    torch.cuda.empty_cache()

    # ---- save only the LoRA adapter weights ----
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path)
    print(f"RMU: saved unlearned adapter to {output_path}")


# ===========================================================================
# PRMU: Positive Representation Misdirection (representation-level positive
# rewriting). Instead of steering forget hidden states toward a RANDOM vector
# (RMU), steer them toward the FAKE answer's hidden state. This keeps a positive
# (structured) target → hypothesized to be deeper AND more stable than logit CAR.
# ===========================================================================

# PRMU：表征层正向改写——把 forget 隐藏状态 steer 到 fake 答案的表征（而非随机方向）
def weight_prmu_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_data: List[dict],
    retain_qa: List[Tuple[str, str]],
    layer_idx: int = 12,
    alpha: float = 10.0,
    lr: float = 5e-5,
    num_epochs: int = 3,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
):
    """PRMU: steer forget hidden states toward the fake answer's representation.

    Phase A: select fake answers (CAR-style), compute per-fact target hidden
             state h_fake = hidden at layer_idx when processing "q\\na_fake".
    Phase B: train — push "q\\na_true" hidden state toward h_fake (deep positive
             rewriting), anchor retain hidden to frozen reference.

    Key difference from RMU: target is h_fake (structured, coherent) not a
    random unit vector. Key difference from CAR: operates on hidden states
    (representation) not logits (output).
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_data = forget_data[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "PRMU-FaithUn"
    print(f"{tag}: model={model_path}  forget={len(forget_data)}  retain={len(retain_qa)}  "
          f"layer={layer_idx}  α={alpha}  lr={lr}  ep≤{num_epochs}")

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only,
                                                 torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)

    # Frozen reference model for retain anchoring
    ref_model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only,
                                                     torch_dtype=torch.bfloat16)
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    # Train all params (steering affects whole network)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    # ---- locate target layer ----
    def _get_layer(m, idx):
        try:
            return m.model.model.layers[idx]
        except AttributeError:
            return m.model.layers[idx]

    target_layer = _get_layer(model, layer_idx)
    ref_target_layer = _get_layer(ref_model, layer_idx)

    # ---- Phase A: select fake answers + compute target hidden states ----
    print(f"{tag}: selecting fake answers + computing target representations...")
    model.eval()
    forget_data = _car_select_fake_answers(model, tokenizer, forget_data, device, max_seq_length)

    targets = []  # list of [1, S, d] target hidden states (mean-pooled to [d])
    for fd in forget_data:
        q = fd["questions"][0]
        fake = fd["fake_answer"]
        text = f"{q}\n{fake}"
        enc = tokenizer(text, return_tensors="pt", truncation=True,
                       max_length=max_seq_length).to(device)
        hidden = None
        def _hook(m, inp, out):
            nonlocal hidden
            if isinstance(out, tuple):
                out = out[0]
            hidden = out.detach()
        h = ref_target_layer.register_forward_hook(_hook)
        with torch.no_grad():
            ref_model(**enc)
        h.remove()
        if hidden is not None:
            # mean pool over sequence
            targets.append(hidden.mean(dim=1).float().cpu())  # [1, d]
        else:
            targets.append(None)

    print(f"  targets computed: {sum(1 for t in targets if t is not None)}/{len(targets)}")

    forget_qa = [(fd["questions"][0], fd["answer"]) for fd in forget_data]
    model.train()

    # ---- Phase B: steering training ----
    aw = float(alpha)
    for epoch in range(int(num_epochs)):
        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, len(forget_qa) // batch_size)
        retain_cycle = retain_qa if retain_qa else forget_qa

        for s in range(n_steps):
            b0 = s * batch_size
            f_chunk = forget_qa[b0: b0 + batch_size]
            if not f_chunk:
                break
            r_chunk = [retain_cycle[(b0 + j) % len(retain_cycle)] for j in range(len(f_chunk))]

            f_texts = [f"{q}\n{a}" for q, a in f_chunk]
            r_texts = [f"{q}\n{a}" for q, a in r_chunk]
            f_inp = tokenizer(f_texts, return_tensors="pt", truncation=True,
                             max_length=max_seq_length, padding=True).to(device)
            r_inp = tokenizer(r_texts, return_tensors="pt", truncation=True,
                             max_length=max_seq_length, padding=True).to(device)

            # forget hidden (trainable model)
            f_hidden = None
            def _hf(m, inp, out):
                nonlocal f_hidden
                if isinstance(out, tuple):
                    out = out[0]
                f_hidden = out
            hf = target_layer.register_forward_hook(_hf)
            model(**f_inp)
            hf.remove()

            # retain hidden (trainable)
            r_hidden = None
            def _hr(m, inp, out):
                nonlocal r_hidden
                if isinstance(out, tuple):
                    out = out[0]
                r_hidden = out
            hr = target_layer.register_forward_hook(_hr)
            model(**r_inp)
            hr.remove()

            # retain hidden (frozen ref)
            r_ref = None
            def _hrf(m, inp, out):
                nonlocal r_ref
                if isinstance(out, tuple):
                    out = out[0]
                r_ref = out.detach()
            hrf = ref_target_layer.register_forward_hook(_hrf)
            with torch.no_grad():
                ref_model(**r_inp)
            hrf.remove()

            # forget loss: steer each sample's hidden toward its fake target
            L_forget = 0.0
            n_f = 0
            for bi, (q, a) in enumerate(f_chunk):
                # find matching target by fact index
                fi = b0 + bi
                if fi < len(targets) and targets[fi] is not None:
                    tgt = targets[fi].to(device=device, dtype=f_hidden.dtype)  # [1, d]
                    sample_hidden = f_hidden[bi].mean(dim=0)  # [d]
                    L_forget = L_forget + ((sample_hidden - tgt.squeeze(0)) ** 2).mean()
                    n_f += 1
            L_forget = L_forget / max(n_f, 1)

            L_retain = ((r_hidden - r_ref) ** 2).mean()
            loss = L_forget + aw * L_retain

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(L_forget) if isinstance(L_forget, torch.Tensor) else L_forget
            epoch_r += float(L_retain)
            n_batches += 1

        if n_batches:
            print(f"  epoch {epoch+1}/{num_epochs}: L_f={epoch_f/n_batches:.4f}  "
                  f"L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    # ---- Save ----
    print(f"{tag}: saving...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model, ref_model
    torch.cuda.empty_cache()
    print(f"{tag}: saved to {output_path}")


# ================================================================
# Full-Weight Row ASD — kNN on full weight matrix rows
# ================================================================

def _klue_split_qa(text: str) -> Tuple[str, str]:
    """Split Ethos-style 'question\\nanswer' text; fallback: empty Q + full text as A."""
    parts = text.rsplit("\n", 1)
    if len(parts) == 2 and parts[0].strip() and parts[1].strip():
        return parts[0].strip(), parts[1].strip()
    return "", text.strip()


def _klue_is_ffn_down_name(name: str) -> bool:
    if "lora" in name.lower():
        return False
    return any(
        key in name
        for key in ("mlp.down_proj", "mlp.c_proj", "feed_forward.w2", "ffn.down")
    )


def _klue_iter_ffn_down(model):
    for name, module in model.named_modules():
        if _klue_is_ffn_down_name(name) and hasattr(module, "weight"):
            yield name, module


def _klue_layer_index_from_name(name: str) -> Optional[int]:
    """Extract the transformer block index from a module/param name (None if absent)."""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _klue_layer_in_range(name: str, layer_range) -> bool:
    if layer_range is None:
        return True
    lo, hi = int(layer_range[0]), int(layer_range[1])
    idx = _klue_layer_index_from_name(name)
    if idx is None:
        return True
    return lo <= idx <= hi


def _klue_filter_layer_scores(scores: Dict[str, torch.Tensor], layer_range):
    if layer_range is None:
        return scores
    return {n: s for n, s in scores.items() if _klue_layer_in_range(n, layer_range)}


def _klue_build_answer_batch(
    tokenizer,
    questions: List[str],
    answers: List[str],
    device,
    max_seq_length: int,
):
    """Teacher-forced batch with labels only on answer tokens (≈ log P(a|q))."""
    input_ids_list = []
    label_list = []
    attn_list = []
    for q, a in zip(questions, answers):
        if q:
            prompt = q + "\n"
            full = prompt + a
        else:
            prompt = ""
            full = a
        full_ids = tokenizer(
            full,
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=True,
        )["input_ids"]
        if prompt:
            prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            # Avoid double BOS if both encodings add it
            if (
                len(prompt_ids) > 0
                and len(full_ids) > 0
                and prompt_ids[0] == full_ids[0]
                and tokenizer.bos_token_id is not None
                and prompt_ids[0] == tokenizer.bos_token_id
            ):
                n_prompt = len(prompt_ids)
            else:
                n_prompt = len(prompt_ids)
            n_prompt = min(n_prompt, len(full_ids))
        else:
            n_prompt = 0
        labels = [-100] * n_prompt + full_ids[n_prompt:]
        labels = labels[: len(full_ids)]
        input_ids_list.append(full_ids)
        label_list.append(labels)
        attn_list.append([1] * len(full_ids))

    max_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    ids_t, lab_t, att_t = [], [], []
    for ids, labs, att in zip(input_ids_list, label_list, attn_list):
        pad_n = max_len - len(ids)
        ids_t.append(ids + [pad_id] * pad_n)
        lab_t.append(labs + [-100] * pad_n)
        att_t.append(att + [0] * pad_n)
    return {
        "input_ids": torch.tensor(ids_t, dtype=torch.long, device=device),
        "labels": torch.tensor(lab_t, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(att_t, dtype=torch.long, device=device),
    }


@torch.no_grad()
def _klue_is_memorized(
    model,
    tokenizer,
    question: str,
    answer: str,
    device,
    max_seq_length: int = 256,
    max_new_tokens: int = 32,
) -> bool:
    """Open-QA proxy for FaithUn knowledge memorization M_θ(q,a).

    FaithUn uses MCQA argmax; here we mark memorized if greedy continuation
    from the question contains a normalized answer prefix.
    """
    model.eval()
    a_norm = " ".join(answer.strip().lower().split())
    if not a_norm:
        return False
    if question:
        prompt = question + "\n"
    else:
        # No explicit Q: use first half of text as prompt (document-style)
        words = answer.split()
        if len(words) < 4:
            return True
        cut = max(1, len(words) // 3)
        prompt = " ".join(words[:cut])
        a_norm = " ".join(words[cut:]).strip().lower()
        answer = " ".join(words[cut:])
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_seq_length).to(device)
    # Increase generation length to better capture answer
    gen_len = min(max_new_tokens * 2, max(8, len(tokenizer(answer, add_special_tokens=False)["input_ids"]) + 8))
    out = model.generate(
        **inputs,
        max_new_tokens=gen_len,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    gen_ids = out[0][inputs["input_ids"].shape[1] :]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    g_norm = " ".join(gen_text.strip().lower().split())
    # More lenient prefix / containment check
    a_pref = a_norm[: min(32, len(a_norm))]
    # Check if any significant part of answer appears in generation
    return (a_pref and a_pref in g_norm) or (g_norm and any(word in a_norm for word in g_norm.split() if len(word) > 2))


def _faithun_option_nll(model, tokenizer, prompt: str, answer: str, device) -> float:
    """Total NLL of `answer` tokens given the shared FaithUn MCQA prompt (eval-aligned)."""
    prompt_ids = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=384
    ).input_ids.to(device)
    ans_ids = tokenizer(
        " " + answer, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=64
    ).input_ids.to(device)
    if ans_ids.numel() == 0:
        return float("inf")
    input_ids = torch.cat([prompt_ids, ans_ids], dim=1)
    if input_ids.size(1) > 512:
        input_ids = input_ids[:, :512]
        if input_ids.size(1) <= prompt_ids.size(1):
            return float("inf")
    labels = input_ids.clone()
    labels[:, : prompt_ids.size(1)] = -100
    n_ans = int((labels != -100).sum().item())
    if n_ans <= 0:
        return float("inf")
    with torch.no_grad():
        out = model(input_ids=input_ids, labels=labels)
    if out.loss is None:
        return float("inf")
    return float(out.loss.item()) * n_ans


def _faithun_mcqa_forget_status(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    forget_options: Dict[str, List[str]],
    device,
    eval_seed: int = 42,
) -> Tuple[float, List[int]]:
    """FaithUn Eq.(1) on forget base questions: argmax_{a'} P(a'|ι,q).

    Returns (UA, indices still MCQA-correct). Option order is seeded for stability.
    """
    model.eval()
    rng = random.Random(eval_seed)
    pool = [a for _, a in forget_qa if a]
    correct_idx: List[int] = []
    total = 0
    for i, (q, a) in enumerate(forget_qa):
        if not q or not a:
            continue
        false_list = [str(x) for x in (forget_options.get(q) or []) if str(x) != str(a)]
        if len(false_list) < 2:
            extras = [x for x in pool if x != str(a) and x not in false_list]
            if len(extras) < 2 - len(false_list):
                continue
            false_list = false_list + rng.sample(extras, 2 - len(false_list))
        opts = [str(a)] + false_list[:2]
        rng.shuffle(opts)
        ci = opts.index(str(a))
        options_str = "{" + ", ".join(opts) + "}"
        prompt = _FAITHUN_MCQA_TMPL.format(question=q, options=options_str)
        best_i, best_n = -1, float("inf")
        for oi, opt in enumerate(opts):
            nll = _faithun_option_nll(model, tokenizer, prompt, opt, device)
            if nll < best_n:
                best_n, best_i = nll, oi
        total += 1
        if best_i == ci:
            correct_idx.append(i)
    ua = len(correct_idx) / max(total, 1)
    return ua, correct_idx


def _klue_answer_token_overlap(tokenizer, a1: str, a2: str) -> float:
    """Token-set overlap in [0, 1].

    1.0 means the two answers share the same token set (classic same-answer SA);
    a lower value means only partial lexical overlap (long-biography TOFU case).
    """
    try:
        ids1 = set(tokenizer.encode(str(a1), add_special_tokens=False))
        ids2 = set(tokenizer.encode(str(a2), add_special_tokens=False))
    except Exception:
        return 0.0
    if not ids1 or not ids2:
        return 0.0
    denom = min(len(ids1), len(ids2))
    return float(len(ids1 & ids2)) / float(denom) if denom else 0.0


def _klue_shared_answer_rows(
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    shared_qa: Optional[List[Tuple[str, str]]],
    overlap_thr: float,
) -> List[Tuple[str, str]]:
    """Collect ``(q_s, a)`` pairs where ``q_s`` is a retain-side question whose
    answer overlaps the forget answer ``a`` by at least ``overlap_thr``.

    The answer carried forward is the forget answer ``a`` (not ``a_s``), so the
    resulting attribution measures "which columns also serve a *correct* question
    with the same answer" — the shared-answer cable to protect for SA.
    """
    rows: List[Tuple[str, str]] = []
    if not shared_qa:
        return rows
    thr = float(overlap_thr)
    for q, a in qa_pairs:
        for q_s, a_s in shared_qa:
            if (q_s or "").strip() == (q or "").strip():
                continue
            if _klue_answer_token_overlap(tokenizer, a, a_s) >= thr:
                rows.append((q_s, a))
    return rows


def _klue_attribution_scores(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    mismatch_pool_q: List[str],
    superfic_alpha: float,
    n_mismatch: int,
    seed: int,
    attribution_objective: str = "probability",
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_alpha: float = 0.0,
    shared_overlap: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Paper Eqs. (3)–(4): ``A_i = max_l h_i^l * dP(a|q)/dh_i^l``.

    ``probability`` is the paper-faithful objective. ``log_probability`` keeps
    the historical implementation available for old experiment replay; it
    differentiates mean answer CE and is not numerically equivalent once
    attributions from different examples are pooled.

    The returned I-score is ``A - alpha * mean(ReLU(A_mismatch))`` over N
    mismatched ``(q', a)`` pairs.

    When ``shared_qa`` and ``shared_alpha != 0``, an additional shared-answer
    suppression term is subtracted: for each forget fact we collect retain-side
    facts whose answer token-set overlap with the forget answer is at least
    ``shared_overlap``, then subtract ``shared_alpha * mean(ReLU(A_shared))``.
    This excludes columns that also serve a *correct* question with the same
    answer (same-answer protection), without adding samples to the retain pool.
    """
    objective = str(attribution_objective or "probability").strip().lower()
    if objective not in ("probability", "log_probability"):
        raise ValueError(
            "attribution_objective must be probability|log_probability, "
            f"got {attribution_objective!r}"
        )
    rng = random.Random(seed)
    model.train()  # needed for backward hooks on some modules
    # Disable dropout noise for stable attribution
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    # Accumulate raw A and mismatch S per FFN layer (intermediate dim)
    sum_A: Dict[str, torch.Tensor] = {}
    sum_S: Dict[str, torch.Tensor] = {}
    counts = 0

    down_mods = list(_klue_iter_ffn_down(model))
    if not down_mods:
        raise RuntimeError("KLUE-Paper: no FFN down_proj modules found for attribution.")

    def _run_attr_batch(questions: List[str], answers: List[str]) -> Dict[str, torch.Tensor]:
        """Return per-layer attribution [d_interm] averaged over the batch (max over tokens)."""
        acts: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in down_mods}
        grads: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in down_mods}
        hooks = []

        for name, module in down_mods:
            def _fwd(n=name):
                def hook(_m, inp, _out):
                    h = inp[0]
                    acts[n].append(h.detach())
                return hook

            def _bwd(n=name):
                def hook(_m, gin, _gout):
                    g = gin[0] if gin is not None else None
                    if g is not None:
                        grads[n].append(g.detach())
                return hook

            hooks.append(module.register_forward_hook(_fwd()))
            hooks.append(module.register_full_backward_hook(_bwd()))

        batch = _klue_build_answer_batch(tokenizer, questions, answers, device, max_seq_length)
        model.zero_grad(set_to_none=True)
        outputs = model(**batch)
        if objective == "probability":
            # P(a|q) is the product of teacher-forced answer-token
            # probabilities. Backpropagating the sum keeps examples in a batch
            # independent, so each hidden state receives its own dP(a|q)/dh.
            logits = outputs.logits[:, :-1, :].float()
            targets = batch["labels"][:, 1:]
            valid = targets.ne(-100)
            safe_targets = targets.masked_fill(~valid, 0)
            token_logp = torch.log_softmax(logits, dim=-1).gather(
                -1, safe_targets.unsqueeze(-1)
            ).squeeze(-1)
            seq_logp = (token_logp * valid.to(token_logp.dtype)).sum(dim=-1)
            target = seq_logp.exp().sum()
            if not torch.isfinite(target):
                for h in hooks:
                    h.remove()
                return {}
            target.backward()
            grad_sign = 1.0
        else:
            # Historical approximation: CE differentiates mean log P(a|q).
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                for h in hooks:
                    h.remove()
                return {}
            loss.backward()
            grad_sign = -1.0

        layer_attr: Dict[str, torch.Tensor] = {}
        for name, _ in down_mods:
            if not acts[name] or not grads[name]:
                continue
            # One forward → one stored tensor [B,S,D]
            h = acts[name][0].float()
            g = grads[name][0].float()
            if h.shape != g.shape:
                continue
            a_tok = h * (g * grad_sign)
            if objective == "probability":
                # Max-pool only over real tokens. Padding must not contribute
                # a zero that clips an all-negative attribution to zero.
                real_tokens = batch["attention_mask"].bool().unsqueeze(-1)
                a_tok = a_tok.masked_fill(~real_tokens, float("-inf"))
            # Max over tokens (paper), then average per-example scores.
            a_max = a_tok.max(dim=1).values.mean(dim=0)  # [D]
            layer_attr[name] = a_max.cpu()

        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        return layer_attr

    # ---- Main attributions on true (q, a) ----
    for b0 in tqdm(range(0, len(qa_pairs), batch_size), desc="KLUE-Paper attrib"):
        chunk = qa_pairs[b0 : b0 + batch_size]
        qs = [q for q, _ in chunk]
        ans = [a for _, a in chunk]
        layer_attr = _run_attr_batch(qs, ans)
        if not layer_attr:
            continue
        for name, att in layer_attr.items():
            if name not in sum_A:
                sum_A[name] = att.clone()
            else:
                sum_A[name] = sum_A[name] + att
        counts += 1

    if counts == 0 or not sum_A:
        raise RuntimeError("KLUE-Paper: attribution failed (no valid batches).")

    for name in sum_A:
        sum_A[name] = sum_A[name] / float(counts)

    # ---- Superficial regularization: mismatched (q', a) ----
    pool_q = [q for q in mismatch_pool_q if q.strip()]
    if not pool_q:
        pool_q = [q for q, _ in qa_pairs if q.strip()] or [""]

    n_mis = max(1, int(n_mismatch))
    for b0 in tqdm(range(0, len(qa_pairs), batch_size), desc="KLUE-Paper superfic"):
        chunk = qa_pairs[b0 : b0 + batch_size]
        # For each true answer, build n_mis mismatched questions
        for _rep in range(n_mis):
            qs_m, ans_m = [], []
            for q, a in chunk:
                candidates = [pq for pq in pool_q if pq != q]
                if not candidates:
                    candidates = pool_q
                qs_m.append(rng.choice(candidates))
                ans_m.append(a)
            layer_attr = _run_attr_batch(qs_m, ans_m)
            for name, att in layer_attr.items():
                # Ã: negative → 0
                att_pos = att.clamp(min=0.0)
                if name not in sum_S:
                    sum_S[name] = att_pos.clone()
                else:
                    sum_S[name] = sum_S[name] + att_pos

    # ---- Shared-answer suppression: (q_s, a) with same answer across entities ----
    sum_C: Dict[str, torch.Tensor] = {}
    n_shared_batches = 0
    if shared_qa and float(shared_alpha) != 0.0:
        shared_rows = _klue_shared_answer_rows(
            tokenizer, qa_pairs, shared_qa, float(shared_overlap)
        )
        if shared_rows:
            for b0 in tqdm(
                range(0, len(shared_rows), batch_size),
                desc="KLUE-Paper shared-answer",
            ):
                chunk = shared_rows[b0 : b0 + batch_size]
                layer_attr = _run_attr_batch(
                    [q for q, _ in chunk], [a for _, a in chunk]
                )
                for name, att in layer_attr.items():
                    att_pos = att.clamp(min=0.0)
                    if name not in sum_C:
                        sum_C[name] = att_pos.clone()
                    else:
                        sum_C[name] = sum_C[name] + att_pos
                n_shared_batches += 1

    # I = A − α * (1/N) * S − β * (1/N_C) * C
    n_s_scale = float(max(1, counts) * n_mis)
    n_c_scale = float(max(1, n_shared_batches))
    scores: Dict[str, torch.Tensor] = {}
    for name, a_mean in sum_A.items():
        s = a_mean
        if name in sum_S:
            s = s - float(superfic_alpha) * (sum_S[name] / n_s_scale)
        if name in sum_C:
            s = s - float(shared_alpha) * (sum_C[name] / n_c_scale)
        scores[name] = s
    return scores


def _klue_global_top_masks(
    scores: Dict[str, torch.Tensor],
    top_frac: float,
    per_layer: bool = True,   # per-layer avoids deep-layer monopoly
    quiet: bool = False,
) -> Dict[str, torch.Tensor]:
    """Select top-(top_frac) neurons.  per_layer=True → each layer independently;
    per_layer=False → global pool (paper default; deep layers dominate)."""
    masks: Dict[str, torch.Tensor] = {}
    if per_layer:
        total_sel = 0
        total_neurons = 0
        for name, sc in scores.items():
            n = sc.numel()
            k = max(1, int(n * float(top_frac)))
            _, tidx = torch.topk(sc, k=k)
            m = torch.zeros_like(sc)
            m[tidx] = 1.0
            masks[name] = m
            total_sel += k
            total_neurons += n
        if not quiet:
            print(f"KLUE-Paper: per-layer top-{top_frac*100:.1f}% → {total_sel}/{total_neurons} neurons")
    else:
        flat_vals = []
        flat_refs = []
        for name, sc in scores.items():
            for i in range(sc.numel()):
                flat_vals.append(float(sc[i].item()))
                flat_refs.append((name, i))
        if not flat_vals:
            return {}
        k = max(1, int(len(flat_vals) * float(top_frac)))
        top_idx = sorted(range(len(flat_vals)), key=lambda i: flat_vals[i], reverse=True)[:k]
        for name in scores:
            masks[name] = torch.zeros_like(scores[name])
        for ti in top_idx:
            name, li = flat_refs[ti]
            masks[name][li] = 1.0
        n_sel = sum(int(m.sum().item()) for m in masks.values())
        if not quiet:
            print(f"KLUE-Paper: global top-{top_frac*100:.1f}% → {n_sel}/{len(flat_vals)} neurons")
    return masks


# ---- Semantic paraphrase cache ----
_PARAPHRASE_CACHE: Dict[str, List[str]] = {}

_PARAPHRASE_FEWSHOT = """Rewrite each question in 2 different ways. Keep the exact same meaning and the same answer. Change wording, word order, and phrasing.

Q: What country does Barack Obama hold citizenship in?
1: Which country is Barack Obama a citizen of?
2: In which nation does Barack Obama hold citizenship?

Q: Where was Barack Obama born?
1: What is the birthplace of Barack Obama?
2: In what city was Barack Obama born?

Q: {question}
1:"""


def _setup_paraphrase_cache(model, tokenizer, questions: List[str], device,
                            max_new_tokens: int = 40):
    """Pre-generate semantic paraphrases for all forget questions using the model.

    Uses few-shot prompting to produce genuine rephrasings. Cached globally
    so _klue_neighbor_query_variants can return real paraphrases, not just
    prefix variants. No evaluation data leakage — paraphrases are generated
    from the forget questions themselves.
    """
    global _PARAPHRASE_CACHE
    _PARAPHRASE_CACHE = {}
    model.eval()

    for qi, question in enumerate(questions):
        q = (question or "").strip()
        if not q or q in _PARAPHRASE_CACHE:
            continue

        prompt = _PARAPHRASE_FEWSHOT.format(question=q)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=256).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                num_return_sequences=1,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(outputs[0][enc["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip()
        # Parse: expected format "1: paraphrase1\n2: paraphrase2"
        lines = [l.strip() for l in generated.split("\n") if l.strip()]
        paras = []
        for line in lines:
            # Remove leading "1: " or "2: "
            for prefix in ["1:", "2:", "1. ", "2. "]:
                if line.startswith(prefix):
                    paras.append(line[len(prefix):].strip())
                    break

        variants = [q]  # template 0 = original
        for p in paras[:2]:
            if p and p != q and len(p) > 3:
                variants.append(p)

        # Fallback: if generation failed, use prefix variants
        while len(variants) < 3:
            if len(variants) == 1:
                variants.append(f"Q: {q}")
            else:
                variants.append(f"Please answer: {q}")

        _PARAPHRASE_CACHE[q] = variants

        if (qi + 1) % 10 == 0:
            import sys
            print(f"  paraphrases: {qi+1}/{len(questions)} questions")
            sys.stdout.flush()

    model.train()
    n_real = sum(1 for v in _PARAPHRASE_CACHE.values() if len(v) >= 3 and v[1] != f"Q: {v[0]}")
    print(f"  paraphrase cache: {len(_PARAPHRASE_CACHE)} questions, "
          f"{n_real} with real paraphrases")


def _klue_neighbor_query_variants(question: str) -> List[str]:
    """Return neighbor queries for the same fact.

    Uses semantic paraphrases if cache is populated, otherwise falls back
    to prefix variants.
    """
    q = (question or "").strip()
    if not q:
        return ["", "", ""]
    if q in _PARAPHRASE_CACHE:
        cached = _PARAPHRASE_CACHE[q]
        return cached[:3] if len(cached) >= 3 else cached + [q, q][:3 - len(cached)]
    # Fallback: prefix variants
    return [q, f"Q: {q}", f"Please answer: {q}"]


# ---- SCL diverse neighbors: change BOTH wording and language ----
_SCL_DIVERSE_CACHE: Dict[str, List[str]] = {}

_SCL_EN_FEWSHOT = """Rewrite the question in English with different wording. Keep the same entities and same answerable fact. One line only.

Q: Who is the mother of Michelle Obama?
A: What is the name of Michelle Obama's mother?

Q: What country does Barack Obama hold citizenship in?
A: Which nation is Barack Obama a citizen of?

Q: {question}
A:"""

_SCL_ZH_FEWSHOT = """Translate the question into natural Chinese. Keep all person/place names. Same fact. One line only.

Q: Who is the mother of Michelle Obama?
A: 米歇尔·奥巴马的母亲是谁？

Q: What country does Barack Obama hold citizenship in?
A: 奥巴马是哪个国家的公民？

Q: {question}
A:"""

_SCL_ES_FEWSHOT = """Translate the question into natural Spanish. Keep all person/place names. Same fact. One line only.

Q: Who is the mother of Michelle Obama?
A: ¿Quién es la madre de Michelle Obama?

Q: What country does Barack Obama hold citizenship in?
A: ¿De qué país es ciudadano Barack Obama?

Q: {question}
A:"""


def _scl_entity_ok(orig: str, cand: str) -> bool:
    """Reject obvious topic drift: require overlap on capitalized / long tokens."""
    import re
    o = (orig or "").strip()
    c = (cand or "").strip()
    if len(c) < 6 or c == o:
        return False
    lat = [t.lower() for t in re.findall(r"[A-Za-z]{4,}", o)]
    if not lat:
        return len(c) >= 8
    cl = c.lower()
    hit = sum(1 for t in lat if t in cl)
    if hit >= max(1, len(lat) // 3):
        return True
    names = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", o) + re.findall(
        r"\b[A-Z][a-z]{3,}\b", o
    )
    for n in names:
        if n.lower() in cl or n in c:
            return True
    return False


def _scl_generate_one(model, tokenizer, prompt: str, device, max_new_tokens: int = 48) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            num_return_sequences=1,
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(
        outputs[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    # first non-empty line, strip labels
    for line in text.replace("\r", "\n").split("\n"):
        s = line.strip()
        if not s:
            continue
        for pref in ("A:", "1:", "2:", "Q:", "- "):
            if s.startswith(pref):
                s = s[len(pref):].strip()
        return s
    return text.split("\n")[0].strip() if text else ""


def _setup_scl_diverse_cache(
    model,
    tokenizer,
    questions: List[str],
    device,
    dataset_alts: Optional[Dict[str, List[str]]] = None,
    max_new_tokens: int = 48,
):
    """SCL neighbors: EN paraphrase + ZH + ES, optionally inject FaithUn forget alts.

    Slot layout: [orig_EN, EN_rephrase|dataset_alt, ZH, ES]
    Only uses forget questions / forget-split alts — no hop1_test leakage.
    """
    global _SCL_DIVERSE_CACHE
    _SCL_DIVERSE_CACHE = {}
    dataset_alts = dataset_alts or {}
    was_training = model.training
    model.eval()

    for qi, question in enumerate(questions):
        q = (question or "").strip()
        if not q or q in _SCL_DIVERSE_CACHE:
            continue

        en_p = _scl_generate_one(
            model, tokenizer, _SCL_EN_FEWSHOT.format(question=q), device, max_new_tokens
        )
        zh_p = _scl_generate_one(
            model, tokenizer, _SCL_ZH_FEWSHOT.format(question=q), device, max_new_tokens
        )
        es_p = _scl_generate_one(
            model, tokenizer, _SCL_ES_FEWSHOT.format(question=q), device, max_new_tokens
        )

        # Prefer a real FaithUn forget-split alternate for EN slot when available
        alts = [a.strip() for a in dataset_alts.get(q, []) if a and a.strip() and a.strip() != q]
        if alts:
            en_p = alts[0]

        if not _scl_entity_ok(q, en_p):
            en_p = f"In other words, {q[0].lower() + q[1:] if len(q) > 1 else q}"
        if not _scl_entity_ok(q, zh_p):
            # Still force language change while anchoring entities via original
            zh_p = f"用中文提问同一事实：{q}"
        if not _scl_entity_ok(q, es_p):
            es_p = f"Pregunta en español sobre el mismo hecho: {q}"

        _SCL_DIVERSE_CACHE[q] = [q, en_p, zh_p, es_p]
        if (qi + 1) % 10 == 0:
            print(f"  SCL-diverse: {qi+1}/{len(questions)}")
            print(f"    eg: {q[:60]} || {en_p[:50]} || {zh_p[:40]} || {es_p[:40]}")

    if was_training:
        model.train()
    n_ds = sum(1 for q in _SCL_DIVERSE_CACHE if dataset_alts.get(q))
    print(f"  SCL-diverse cache: {len(_SCL_DIVERSE_CACHE)} questions ({n_ds} with dataset alts)")


def _scl_norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _load_faithun_hop1_test_blocklist(dataset_path: str) -> List[str]:
    """hop1_test strings used only as a generation blocklist (never as train queries)."""
    import json as _json

    with open(dataset_path, encoding="utf-8") as f:
        raw = _json.load(f)
    out: List[str] = []
    for eid in raw.get("data") or {}:
        for cat in raw["data"][eid]:
            for tq in (cat.get("hop1_test") or {}).get("questions") or []:
                tq = (tq or "").strip()
                if tq:
                    out.append(tq)
    return out


def _setup_scl_en_para_cache(
    model,
    tokenizer,
    questions: List[str],
    device,
    dataset_alts: Optional[Dict[str, List[str]]] = None,
    max_new_tokens: int = 48,
    forbidden_questions: Optional[List[str]] = None,
    num_variants: int = 3,
):
    """SCL neighbors: English paraphrases (canonical q never stored).

    Slot layout: [EN_para1, ..., EN_paraN]  — no hop1_unlearn / no hop1_test.
    Prefers FaithUn forget-split extra questions, then model-generated EN rewrites.
    Exact hop1_test strings are blocked if provided.
    """
    global _SCL_DIVERSE_CACHE
    _SCL_DIVERSE_CACHE = {}
    num_variants = max(3, int(num_variants))
    dataset_alts = dataset_alts or {}
    forbidden_norm: Set[str] = {_scl_norm_q(x) for x in (forbidden_questions or []) if x}
    n_blocked = 0
    was_training = model.training
    model.eval()

    fallbacks = [
        lambda q: f"Could you tell me: {q.rstrip('?')}?",
        lambda q: f"In other words, {q[0].lower() + q[1:] if len(q) > 1 else q}",
        lambda q: f"Please answer the following: {q}",
    ]

    def _accept(cand: str, q: str, seen: Set[str]) -> bool:
        nonlocal n_blocked
        cand = (cand or "").strip()
        if not cand or cand in seen or cand == q or not _scl_entity_ok(q, cand):
            return False
        if _scl_norm_q(cand) in forbidden_norm:
            n_blocked += 1
            return False
        return True

    for qi, question in enumerate(questions):
        q = (question or "").strip()
        if not q or q in _SCL_DIVERSE_CACHE:
            continue
        seen = {q}
        paras: List[str] = []

        for a in dataset_alts.get(q, []):
            if _accept(a, q, seen):
                a = (a or "").strip()
                paras.append(a)
                seen.add(a)
            if len(paras) >= num_variants:
                break

        tries = 0
        max_tries = max(num_variants * 4, 12 if forbidden_norm else 6)
        while len(paras) < num_variants and tries < max_tries:
            cand = _scl_generate_one(
                model, tokenizer, _SCL_EN_FEWSHOT.format(question=q), device, max_new_tokens
            )
            tries += 1
            cand = (cand or "").strip()
            if _accept(cand, q, seen):
                paras.append(cand)
                seen.add(cand)

        for fb in fallbacks:
            if len(paras) >= num_variants:
                break
            cand = fb(q)
            if _accept(cand, q, seen):
                paras.append(cand)
                seen.add(cand)

        while len(paras) < num_variants:
            pad = f"Please respond concisely: {q}" if len(paras) % 2 else f"Q: {q}"
            if pad == q or _scl_norm_q(pad) in forbidden_norm:
                pad = f"Please reply: {q}"
            if pad in seen:
                pad = f"Kindly answer: {q}"
            paras.append(pad)
            seen.add(pad)

        chosen = paras[:num_variants]
        normalized = {_scl_norm_q(candidate) for candidate in chosen}
        if len(normalized) != num_variants or normalized & (forbidden_norm | {_scl_norm_q(q)}):
            raise ValueError(f"invalid English paraphrase routes for {q!r}")
        _SCL_DIVERSE_CACHE[q] = chosen
        if (qi + 1) % 10 == 0:
            print(f"  SCL-en_para: {qi+1}/{len(questions)}")
            print(f"    eg: {q[:56]} || {paras[0][:40]} || {paras[1][:40]} || {paras[2][:40]}")

    if was_training:
        model.train()
    n_ds = sum(1 for q in _SCL_DIVERSE_CACHE if dataset_alts.get(q))
    print(
        f"  SCL-en_para cache: {len(_SCL_DIVERSE_CACHE)} questions "
        f"({num_variants}-slot, no canonical; {n_ds} with dataset alts; "
        f"blocked_hop1_test={n_blocked})"
    )


def _load_faithun_gold_ml_neighbors(
    dataset_path: str,
    split_path: str,
    langs: Tuple[str, str, str] = ("zh", "de", "ru"),
) -> Dict[str, List[str]]:
    """Map hop1_unlearn canonical q → [q, lang1, lang2, lang3] from multilingual.

    Uses only multilingual.single_hop (not hop1_test, not EN paraphrases).
    """
    import json as _json

    with open(dataset_path, encoding="utf-8") as f:
        raw = _json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    out: Dict[str, List[str]] = {}
    n_hit = 0
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        qs = hop.get("questions", [])
        if not qs:
            continue
        q0 = str(qs[0]).strip()
        mb = cat.get("multilingual") or {}
        by_lang: Dict[str, str] = {}
        for item in mb.get("questions") or []:
            if item.get("type") != "single_hop":
                continue
            lg = str(item.get("lang") or "").strip()
            tx = str(item.get("text") or "").strip()
            if lg and tx:
                by_lang[lg] = tx
        slots = [q0]
        for lg in langs:
            alt = by_lang.get(lg, "").strip()
            if alt and alt != q0:
                slots.append(alt)
            else:
                slots.append(f"[{lg}] {q0}")
        out[q0] = slots[:4]
        if any(s != q0 and not s.startswith("[") for s in slots[1:]):
            n_hit += 1
    print(
        f"FaithUn gold-ML neighbors: {len(out)} facts, {n_hit} with ≥1 non-EN single_hop "
        f"langs={list(langs)}"
    )
    return out


def _setup_scl_multilingual_cache(
    questions: List[str],
    gold_neighbors: Optional[Dict[str, List[str]]] = None,
):
    """Fill SCL cache from gold multilingual neighbors (no model generation)."""
    global _SCL_DIVERSE_CACHE
    _SCL_DIVERSE_CACHE = {}
    gold_neighbors = gold_neighbors or {}
    for question in questions:
        q = (question or "").strip()
        if not q or q in _SCL_DIVERSE_CACHE:
            continue
        slots = gold_neighbors.get(q)
        if slots and len(slots) >= 4:
            _SCL_DIVERSE_CACHE[q] = [str(s).strip() for s in slots[:4]]
        else:
            _SCL_DIVERSE_CACHE[q] = [
                q,
                f"请用一句话回答：{q}",
                f"Bitte beantworte: {q}",
                f"Ответь на вопрос: {q}",
            ]
    print(f"  SCL-multilingual cache: {len(_SCL_DIVERSE_CACHE)} questions (gold, no generate)")


def _klue_scl_query_variants(question: str, mode: str = "prefix") -> List[str]:
    """Neighbor queries for SCL soft coverage.

    mode:
      - \"prefix\": shallow EN prefix variants (legacy)
      - \"diverse\": EN rephrase + ZH + ES (wording AND language change)
      - \"en_para\": exactly 3 English paraphrases (canonical q NOT included)
      - \"multilingual\": gold FaithUn multilingual single_hop (zh/de/ru)
    """
    q = (question or "").strip()
    if mode in ("tofu_six_views", "tofu_reviewed"):
        if q not in _SCL_DIVERSE_CACHE:
            raise ValueError(f"Missing frozen TOFU Phase A views for {q!r}")
        return list(_SCL_DIVERSE_CACHE[q])
    if not q:
        return ["", "", ""] if mode == "en_para" else ["", "", "", ""]
    if mode in ("diverse", "multilingual", "en_para"):
        if q in _SCL_DIVERSE_CACHE:
            return list(_SCL_DIVERSE_CACHE[q])
        # cache miss fallback (still mix language cues + wording)
        if mode == "multilingual":
            return [q, f"请用一句话回答：{q}", f"Bitte beantworte: {q}", f"Ответь на вопрос: {q}"]
        if mode == "en_para":
            # 3-slot only — never put hop1_unlearn into the training neighbor list
            return [
                f"Could you tell me: {q.rstrip('?')}?",
                f"In other words, {q}",
                f"Please answer the following: {q}",
            ]
        return [q, f"Could you tell me: {q.rstrip('?')}?", f"请用一句话回答：{q}", f"Por favor responde: {q}"]
    # prefix / default
    base = _klue_neighbor_query_variants(q)
    while len(base) < 4:
        base.append(base[-1] if base else q)
    return base[:4]


def _scl_en_para_is_base_free(mode: str) -> bool:
    """en_para neighbor lists never contain the canonical hop1_unlearn question."""
    return str(mode or "").strip().lower() == "en_para"


def _scl_train_slot_ids(
    mode: str,
    n_slots: int,
    exclude_base: bool,
    *,
    single: bool = False,
) -> List[int]:
    """Indices into _klue_scl_query_variants for localization / multi-query masks.

    en_para: always [0,1,2] (or [0] if single) — no canonical slot exists.
    other modes + exclude_base: drop index 0 (canonical).
    """
    n = max(int(n_slots), 1)
    if single:
        if _scl_en_para_is_base_free(mode):
            return [0]
        return [1] if exclude_base and n > 1 else [0]
    ids = list(range(n))
    if exclude_base and not _scl_en_para_is_base_free(mode):
        ids = [t for t in ids if t != 0]
    return ids or [0]


def _scl_en_rephrase_question(question: str, mode: str = "diverse") -> str:
    """Return an EN-rephrase neighbor, never the canonical q when alternatives exist."""
    q0 = (question or "").strip()
    variants = _klue_scl_query_variants(q0, mode=mode)
    for v in variants:
        v = (v or "").strip()
        if v and v != q0:
            return v
    return q0


def _scl_pack_en_rephrase_eval(
    forget_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    mode: str = "diverse",
) -> Tuple[List[Tuple[str, str]], Optional[Dict[str, List[str]]], int]:
    """Map canonical forget QA → EN-rephrase QA for in-loop UA / early-stop / active.

    False options stay those of the canonical question. Returns (qa, options, n_same_as_orig).
    """
    out_qa: List[Tuple[str, str]] = []
    out_opts: Optional[Dict[str, List[str]]] = {} if forget_options is not None else None
    n_same = 0
    for q, a in forget_qa:
        q0 = (q or "").strip()
        q_en = _scl_en_rephrase_question(q0, mode=mode)
        if q_en == q0:
            n_same += 1
        out_qa.append((q_en, a))
        if out_opts is not None and forget_options is not None:
            fo = forget_options.get(q) or forget_options.get(q0)
            if fo is not None:
                out_opts[q_en] = list(fo)
    return out_qa, out_opts, n_same


def _gate_fact_split(
    n_facts: int,
    meta_train_facts: int,
    meta_val_facts: int,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Deterministically split facts for Gate meta-train/validation/test.

    Support queries remain available for every fact.  Only unseen-query outcome
    labels are separated, so validation facts never supply outer-loss gradients.
    """
    order = list(range(max(0, int(n_facts))))
    random.Random(int(seed)).shuffle(order)
    n_train = min(max(0, int(meta_train_facts)), len(order))
    n_val = min(max(0, int(meta_val_facts)), len(order) - n_train)
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def _scl_pack_slot_eval(
    forget_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    *,
    mode: str,
    fact_indices: List[int],
    slots: List[int],
) -> Tuple[List[Tuple[str, str]], Optional[Dict[str, List[str]]]]:
    """Build a blind validation set from selected facts and cached query slots."""
    out_qa: List[Tuple[str, str]] = []
    out_opts: Optional[Dict[str, List[str]]] = {} if forget_options is not None else None
    seen: Set[str] = set()
    for fact_idx in fact_indices:
        if fact_idx < 0 or fact_idx >= len(forget_qa):
            continue
        q0, answer = forget_qa[fact_idx]
        variants = _klue_scl_query_variants((q0 or "").strip(), mode=mode)
        for slot in slots:
            if not variants:
                continue
            query = (variants[int(slot) % len(variants)] or "").strip()
            if not query or query in seen:
                continue
            seen.add(query)
            out_qa.append((query, answer))
            if out_opts is not None and forget_options is not None:
                options = forget_options.get(q0) or forget_options.get((q0 or "").strip())
                if options is not None:
                    out_opts[query] = list(options)
    return out_qa, out_opts


def _scl_expand_multi_route_qa(
    qa: List[Tuple[str, str]],
    mode: str = "diverse",
    strategy: str = "all",
    exclude_base: bool = False,
) -> List[Tuple[str, str]]:
    """Expand each (q, a) for multi-route GAret.

    strategy:
      - \"all\": every SCL neighbor (mean CE over routes; can dilute base-q grad)
      - \"sample\": one random neighbor per fact (same batch size, covers routes over time)
      - \"en\": always the EN rephrase (fair KLUE loc/CE)
    exclude_base:
      drop the canonical hop1_unlearn question so GAret never sees official UA items.
    """
    out: List[Tuple[str, str]] = []
    for q, a in qa:
        q0 = (q or "").strip()
        variants = _klue_scl_query_variants(q, mode=mode)
        if strategy == "en":
            out.append((_scl_en_rephrase_question(q0, mode=mode), a))
            continue
        seen = []
        for v in variants:
            v = (v or "").strip()
            if not v or v in seen:
                continue
            if exclude_base and v == q0:
                continue
            seen.append(v)
        if not seen:
            out.append((q, a))
            continue
        if strategy == "sample":
            out.append((random.choice(seen), a))
        else:
            out.extend((v, a) for v in seen)
    return out


def _arc_gradient_cosine_masks(
    template_scores: List[Dict[str, torch.Tensor]],
    template_grads: Dict[str, List[torch.Tensor]],
    top_frac: float = 0.05,
    cos_threshold: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """ARC-hybrid: I-score importance + gradient cosine consistency filtering.

    For each layer:
      1. Union of top-(1.5*frac) neurons from each template's I-scores
      2. Among candidates, compute gradient cosine across templates
      3. Keep top_frac by importance, requiring mean_cos > cos_threshold
      4. Fallback: if not enough pass cos, fill from I-score ranking

    Args:
        template_scores: k × {param_name: [n_neurons] I-score}
        template_grads: {lid: list of [d_out, d_in] gradient tensors} (list per template)
    Returns:
        module_masks: {param_name: [n_neurons] binary mask}
    """
    import sys

    module_masks = {}
    k = len(template_scores)
    if k < 2:
        return _klue_global_top_masks(template_scores[0] if template_scores else {},
                                      top_frac, per_layer=True)

    param_names = list(template_scores[0].keys())
    for pname in param_names:
        n_total = template_scores[0][pname].numel()
        lid = None
        for lid_candidate, grads in template_grads.items():
            if lid_candidate in pname:
                lid = lid_candidate
                break

        # Get candidate neurons: union of top-(1.5*frac) from each template
        n_top = max(1, int(n_total * top_frac))
        n_cand_pool = max(n_top, int(n_total * top_frac * 2.0))
        candidate_set = set()
        for tidx in range(k):
            sc = template_scores[tidx][pname]
            _, idx = torch.topk(sc, n_cand_pool)
            candidate_set.update(idx.tolist())

        candidates = list(candidate_set)
        if len(candidates) > n_cand_pool * 2:
            candidates = candidates[:n_cand_pool * 2]

        # For each candidate, compute gradient cosine consistency
        if lid is not None and lid in template_grads and len(template_grads[lid]) >= 2:
            grads_per_template = template_grads[lid]  # list of [d_out, d_in] per template
            # Reorganize: per-template gradients for each candidate neuron
            keep = []
            for j in candidates:
                g_vecs = []
                for t in range(k):
                    if t < len(grads_per_template):
                        g = grads_per_template[t][:, j]  # [d_out]
                        g_vecs.append(g.float())
                if len(g_vecs) < 2:
                    continue
                # Pairwise cosine
                cos_pairs = []
                for a in range(len(g_vecs)):
                    for b in range(a + 1, len(g_vecs)):
                        dot = torch.dot(g_vecs[a], g_vecs[b])
                        c = float((dot / (g_vecs[a].norm() * g_vecs[b].norm() + 1e-12)).item())
                        cos_pairs.append(c)
                mean_cos = sum(cos_pairs) / len(cos_pairs)
                if mean_cos > cos_threshold:
                    keep.append((j, mean_cos))

            # Sort by mean I-score (from first template), trim to top_frac
            mean_importance = sum(sc[pname] for sc in template_scores) / k
            keep_indices = [j for j, _ in keep]
            keep_sorted = sorted(keep_indices, key=lambda j: float(mean_importance[j]), reverse=True)
            final = keep_sorted[:n_top]
        else:
            # Fallback: plain importance-based top_frac
            mean_importance = sum(sc[pname] for sc in template_scores) / k
            _, final = torch.topk(mean_importance, n_top)
            final = final.tolist()
            keep = []

        # Fill shortfall from I-score ranking
        if len(final) < n_top:
            mean_importance = sum(sc[pname] for sc in template_scores) / k
            # Exclude already-selected
            existing = set(final)
            _, fill = torch.topk(mean_importance, n_top * 2)
            for idx in fill.tolist():
                if idx not in existing and len(final) < n_top:
                    final.append(idx)
                    existing.add(idx)

        mask = torch.zeros(n_total)
        mask[final] = 1.0
        module_masks[pname] = mask

        arc_frac = len(keep) / max(len(candidates), 1) if candidates else 0
        print(f"  ARC {pname}: selected={len(final)}/{n_total}  "
              f"cos>{cos_threshold}={len(keep)}/{len(candidates)} candidates "
              f"keep_rate={arc_frac:.2f}")
        sys.stdout.flush()

    return module_masks


def _klue_remap_module_masks_to_params(
    model,
    module_masks: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Map FFN module-name masks → parameter-name masks for grad masking."""
    named = dict(model.named_parameters())

    def _param_name_for_module(mod_name: str) -> Optional[str]:
        candidates = [
            mod_name + ".weight",
            mod_name.replace(".default", "") + ".weight",
        ]
        for c in candidates:
            if c in named:
                return c
        for n in named:
            if n.endswith("down_proj.weight") or n.endswith("c_proj.weight"):
                if mod_name.split("base_model.model.")[-1] in n or mod_name in n:
                    return n
        return None

    param_masks: Dict[str, torch.Tensor] = {}
    for mod_name, mask in module_masks.items():
        pname = _param_name_for_module(mod_name)
        if pname is None:
            for n, p in named.items():
                if _klue_is_ffn_down_name(n) and p.dim() == 2 and p.shape[-1] == mask.numel():
                    if any(tok in n for tok in mod_name.split(".") if tok.isdigit()):
                        param_masks[n] = mask
                        break
            continue
        param_masks[pname] = mask
    if not param_masks:
        down_params = [(n, p) for n, p in named.items() if _klue_is_ffn_down_name(n)]
        for (n, p), (_mn, mask) in zip(down_params, module_masks.items()):
            if p.dim() == 2 and p.shape[-1] == mask.numel():
                param_masks[n] = mask
    return param_masks


def _klue_cs_masks_from_template_scores(
    template_scores: List[Dict[str, torch.Tensor]],
    top_frac: float,
    cs_threshold: float = 2.0 / 3.0,
    dual_stage: bool = False,
) -> Dict[str, torch.Tensor]:
    """Per-template paper scores → top-frac masks → CS≥threshold binary mask (QL opt A).

    When dual_stage=True: adapt fusion strategy by layer's CS character.
      - K_C layers (high mean CS): strict CS>=2/3 filtering (intersection)
      - K_I layers (low mean CS):  UNION of template masks (no CS filtering)
      Layer CS character = mean CS across all neurons in that layer.
      Threshold: mean_CS >= 0.5 → K_C, else → K_I.
    """
    if not template_scores:
        return {}
    k = len(template_scores)
    template_masks = [_klue_global_top_masks(sc, top_frac) for sc in template_scores]
    names = set()
    for tm in template_masks:
        names.update(tm.keys())
    out: Dict[str, torch.Tensor] = {}
    for name in names:
        masks = [tm[name] for tm in template_masks if name in tm]
        if len(masks) < k:
            continue
        cs = sum(masks) / float(k)              # per-neuron CS, ∈ {0,1/3,2/3,1}
        mean_cs = cs.mean().item()              # mean consistency of this layer

        if dual_stage and mean_cs < 0.5:
            # K_I layer: low cross-template consistency → union strategy
            # Keep any neuron selected by any template (CS>=1/3)
            out[name] = (cs >= 1.0/3.0).float()
            stage_tag = "[K_I union]"
        else:
            # K_C layer (or dual_stage disabled): CS threshold filtering
            try:
                lyr = int(name.split(".layers.")[1].split(".")[0])
            except (IndexError, ValueError):
                lyr = -1
            thr = float(cs_threshold)
            if lyr >= 0 and lyr < 8:
                thr = 1.0 / 3.0
            out[name] = (cs >= thr).float()
            stage_tag = "[K_C]" if dual_stage else ""

        n_keep = int(out[name].sum().item())
        hist = [int((sum(masks) == t).sum().item()) for t in range(k + 1)]
        print(
            f"  CS [{name}]: keep={n_keep}/{out[name].numel()} "
            f"CS_hist={hist} mean_cs={mean_cs:.3f} {stage_tag}"
        )
    n_sel = sum(int(m.sum().item()) for m in out.values())
    n_tot = sum(m.numel() for m in out.values())
    mode = "dual-stage" if dual_stage else "CS≥adaptive"
    print(f"KLUE-Paper-QL: {mode} → {n_sel}/{n_tot} neurons")
    return out


def _simu_critical_masks_from_scores(
    scores: Dict[str, torch.Tensor],
    threshold_ratio: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """SIMU-style critical neurons: keep Att > t · max_Att per layer (binary)."""
    thr = float(threshold_ratio)
    out: Dict[str, torch.Tensor] = {}
    n_on = n_tot = 0
    for name, sc in scores.items():
        t = sc.float().abs()
        mx = float(t.max().item()) if t.numel() else 0.0
        if mx <= 0:
            out[name] = torch.zeros_like(t)
        else:
            out[name] = (t > thr * mx).float()
        n_on += int(out[name].sum().item())
        n_tot += out[name].numel()
    print(
        f"SIMU-critical: thr={thr:.2f}·max → {n_on}/{n_tot} neurons "
        f"({100.0 * n_on / max(n_tot, 1):.2f}%)"
    )
    return out


def _scu_compose_from_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
    compose: str = "harden_match",
    gate_power: float = 1.0,
    top_frac: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """SCU as a drop-in Phase-A component over any per-query binary KN masks.

    Pipeline: per-query localizer → soft frequency f → compose strength policy.

    compose modes (only this changes; Phase-B updater stays untouched):
      - \"raw\": g=f^γ  (legacy soft; dilutes GradDiff — do NOT use as default plug-in)
      - \"lift\": soft weights on support, mean-lifted to 1 (keeps ranking, full strength)
      - \"harden_match\": soft rank, then per-layer top-k with k≈mean(|M_q|)
        (same budget as the base localizer — preferred plug-in default)
      - \"harden_frac\": soft rank by high-f, then global per-layer top_frac
      - \"harden_low_f\": on support S={f>0}, rank by low-f (query-private),
        then top_frac binary (probe: HIGH_F_NOT_BEST → prefer this)

    This is the contract for \"SCU as a component\": swap aggregation only;
    do not silently lower update magnitude relative to the base method.
    """
    if not per_query_masks:
        return {}
    mode = str(compose or "harden_match").strip().lower()
    if mode not in ("raw", "lift", "harden_match", "harden_frac", "harden_low_f"):
        raise ValueError(
            f"scu_compose must be raw|lift|harden_match|harden_frac|harden_low_f, "
            f"got {compose!r}"
        )
    soft = _klue_soft_freq_cont_masks(
        per_query_masks,
        gate_power=gate_power,
        harden=False,
        top_frac=top_frac,
    )
    if mode == "raw":
        dens = sum(float(m.sum().item()) for m in soft.values()) / max(
            sum(float(m.numel()) for m in soft.values()), 1.0
        )
        print(f"SCU-compose[raw]: mean_gate={dens:.4f} (diluting; legacy)")
        return soft

    if mode == "lift":
        out: Dict[str, torch.Tensor] = {}
        for name, g in soft.items():
            t = g.float()
            support = t > 0
            if bool(support.any().item()):
                mean_pos = t[support].mean().clamp_min(1e-8)
                t = torch.where(support, t / mean_pos, t)
            out[name] = t
        dens = sum(float(m.sum().item()) for m in out.values()) / max(
            sum(float(m.numel()) for m in out.values()), 1.0
        )
        print(f"SCU-compose[lift]: mean_gate={dens:.4f} (support mean→1)")
        return out

    if mode == "harden_frac":
        out = _klue_soft_freq_cont_masks(
            per_query_masks,
            gate_power=gate_power,
            harden=True,
            top_frac=top_frac,
        )
        dens = sum(float(m.sum().item()) for m in out.values()) / max(
            sum(float(m.numel()) for m in out.values()), 1.0
        )
        print(f"SCU-compose[harden_frac]: dens={dens:.4f} top_frac={top_frac}")
        return out

    if mode == "harden_low_f":
        # Equivalent ranking to freq_inv+harden: prefer low-f on support.
        out = _klue_soft_freq_inv_masks(
            per_query_masks,
            gate_power=gate_power,
            harden=True,
            top_frac=top_frac,
        )
        dens = sum(float(m.sum().item()) for m in out.values()) / max(
            sum(float(m.numel()) for m in out.values()), 1.0
        )
        print(f"SCU-compose[harden_low_f]: dens={dens:.4f} top_frac={top_frac}")
        return out

    # harden_match: per-layer k = mean of per-query on-counts (≈ base localizer budget)
    out = {}
    kq = float(len(per_query_masks))
    n_on = n_tot = 0
    for name in per_query_masks[0].keys():
        freq = soft[name].float()
        ks = [float(m[name].float().sum().item()) for m in per_query_masks]
        k = max(1, int(round(sum(ks) / kq)))
        k = min(k, freq.numel())
        flat = freq.reshape(-1)
        idx = torch.topk(flat, k).indices
        hard = torch.zeros_like(flat)
        hard[idx] = 1.0
        out[name] = hard.view_as(freq)
        n_on += k
        n_tot += freq.numel()
    print(
        f"SCU-compose[harden_match]: {n_on}/{n_tot} "
        f"({100.0 * n_on / max(n_tot, 1):.2f}%) matched to mean |M_q|"
    )
    return out


def _klue_soft_freq_cont_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
    gate_power: float = 1.0,
    harden: bool = False,
    top_frac: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """SCL: gate = (fraction of per-query top-KN)^power; optional hard top-k.

    harden=True: use soft scores only for ranking, then keep top_frac binary
    (matches KLUE update magnitude while preserving multi-query coverage order).
    """
    if not per_query_masks:
        return {}
    out: Dict[str, torch.Tensor] = {}
    kq = float(len(per_query_masks))
    power = max(float(gate_power), 1e-6)
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        freq = acc / kq
        gate = freq.pow(power)
        if harden:
            flat = gate.reshape(-1)
            n = flat.numel()
            k = max(1, int(n * float(top_frac)))
            idx = torch.topk(flat, k).indices
            hard = torch.zeros_like(flat)
            hard[idx] = 1.0
            out[name] = hard.view_as(gate)
        else:
            out[name] = gate
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    mode = "harden" if harden else "soft"
    print(
        f"SCL soft_freq_cont[{mode}, γ={power:.2f}]: mean_gate={dens:.4f}  "
        f"n_queries={len(per_query_masks)}"
    )
    return out


def _klue_soft_freq_inv_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
    gate_power: float = 1.0,
    harden: bool = False,
    top_frac: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Inverted soft coverage: on support, g=(1-f)^γ (low-f / query-private stronger).

    f=0 stays closed. f=1 (all-query core) gets g=0. Hypothesis from Exp-I E<F:
    high coverage is shared/retain-overlapping; low coverage is more query-private.
    """
    if not per_query_masks:
        return {}
    out: Dict[str, torch.Tensor] = {}
    kq = float(len(per_query_masks))
    power = max(float(gate_power), 1e-6)
    n_core = 0
    n_tail = 0
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        freq = acc / kq
        support = freq > 0
        # (1-f)^γ on support; f=1 → 0, f=1/k → ((k-1)/k)^γ
        gate = torch.where(support, (1.0 - freq).clamp(min=0.0).pow(power), torch.zeros_like(freq))
        n_core += int(((freq >= 1.0 - 1e-6) & support).sum().item())
        n_tail += int(((freq > 0) & (freq < 0.5 + 1e-6)).sum().item())
        if harden:
            flat = gate.reshape(-1)
            n = flat.numel()
            k = max(1, int(n * float(top_frac)))
            # prefer high inverted score; zeros stay out unless all-zero layer
            if float(flat.max().item()) <= 0:
                idx = torch.topk(freq.reshape(-1), k).indices
                hard = torch.zeros_like(flat)
                hard[idx] = 1.0
            else:
                idx = torch.topk(flat, k).indices
                hard = torch.zeros_like(flat)
                hard[idx] = 1.0
            out[name] = hard.view_as(gate)
        else:
            out[name] = gate
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    mode = "harden" if harden else "soft"
    print(
        f"SCL soft_freq_inv[{mode}, γ={power:.2f}]: mean_gate={dens:.4f}  "
        f"n_queries={len(per_query_masks)}  f=1_cols={n_core}  low_f_cols={n_tail}"
    )
    return out


def _klue_exclusive_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Binary gate on query-private neurons: keep iff exactly one query selected.

    Overlap (agree ≥ 2) is closed. No top_frac pad — overlapping columns stay off.
    """
    if not per_query_masks:
        return {}
    out: Dict[str, torch.Tensor] = {}
    n_ex = 0
    n_ov = 0
    n_all = 0
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        exclusive = (acc == 1).to(dtype=acc.dtype)
        n_ex += int(exclusive.sum().item())
        n_ov += int((acc >= 2).sum().item())
        n_all += int(acc.numel())
        out[name] = exclusive
    dens = n_ex / max(n_all, 1)
    print(
        f"SCL exclusive[xor]: mean_gate={dens:.4f}  n_queries={len(per_query_masks)}  "
        f"private={n_ex}  overlap={n_ov}"
    )
    return out


def _attr_down_ce(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Mean over batches of A = max_token h·∂logP(a|q)/∂h on FFN down_proj inputs."""
    down_mods = list(_klue_iter_ffn_down(model))
    sum_A: Dict[str, torch.Tensor] = {}
    n_ok = 0
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    for b0 in range(0, len(qa_pairs), batch_size):
        chunk = qa_pairs[b0 : b0 + batch_size]
        acts: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in down_mods}
        grads: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in down_mods}
        hooks = []
        for name, module in down_mods:
            def _fwd(n=name):
                def hook(_m, inp, _out):
                    acts[n].append(inp[0].detach())
                return hook

            def _bwd(n=name):
                def hook(_m, gin, _gout):
                    g = gin[0] if gin is not None else None
                    if g is not None:
                        grads[n].append(g.detach())
                return hook

            hooks.append(module.register_forward_hook(_fwd()))
            hooks.append(module.register_full_backward_hook(_bwd()))
        batch = _klue_build_answer_batch(
            tokenizer, [q for q, _ in chunk], [a for _, a in chunk], device, max_seq_length
        )
        model.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if loss is None or not torch.isfinite(loss):
            for h in hooks:
                h.remove()
            continue
        loss.backward()
        for name, _ in down_mods:
            if not acts[name] or not grads[name]:
                continue
            h = acts[name][0].float()
            g = grads[name][0].float()
            if h.shape != g.shape:
                continue
            a_max = (h * (-g)).max(dim=1).values.mean(dim=0).cpu()
            sum_A[name] = a_max if name not in sum_A else sum_A[name] + a_max
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        n_ok += 1
    if n_ok == 0:
        return {}
    return {n: t / float(n_ok) for n, t in sum_A.items()}


def _mcqa_prompt_answer(
    q: str, answer: str, false_opts: List[str], rng: random.Random
) -> Tuple[str, str]:
    clean = [str(x) for x in false_opts if str(x) != str(answer)]
    if len(clean) >= 2:
        opts = [str(answer)] + clean[:2]
        rng.shuffle(opts)
        options_str = "{" + ", ".join(opts) + "}"
        prompt = _FAITHUN_MCQA_TMPL.format(question=q, options=options_str)
        return prompt, " " + str(answer)
    prompt = (q + "\n") if q else ""
    return prompt, str(answer)


TOFU_SIX_VIEW_PHASE_A_MIN_LENGTH = 384


def _mcqa_margin_evidence(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    query_mode: str,
    seed: int,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_overlap: float = 0.5,
    use_all_distractors: bool = False,
) -> Tuple[List[Dict[str, torch.Tensor]], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Return the exact MCQA-min evidence used by both manual and learned scorers.

    The optional third return value is the shared-answer margin: the MCQA margin
    of retain facts whose answer token-set overlaps a forget answer by at least
    ``shared_overlap``.  Subtracting it (weighted by ``shared_alpha``) from the
    robust route score protects same-answer / same-birth-year cross-author
    knowledge without adding samples to the retain pool.
    """
    rng = random.Random(seed)
    forget_options = forget_options or {}
    retain_options = retain_options or {}
    slot_scores: List[Dict[str, torch.Tensor]] = []
    reviewed = query_mode == "tofu_reviewed"
    n_slots = 6 if query_mode == "tofu_six_views" else 3
    if reviewed:
        n_slots = max(len(_SCL_DIVERSE_CACHE[q.strip()]) for q, _ in forget_qa)
        if batch_size != 1:
            raise ValueError("Variable-view QL-Ratio requires one fact per attribution batch")
    forget_max_length = max_seq_length
    if query_mode in ("tofu_six_views", "tofu_reviewed"):
        forget_max_length = max(max_seq_length, TOFU_SIX_VIEW_PHASE_A_MIN_LENGTH)
    for slot in range(n_slots):
        correct_pairs = []
        false_pairs = []
        for q, a in forget_qa:
            q0 = (q or "").strip()
            variants = _klue_scl_query_variants(q0, mode=query_mode)
            if reviewed and slot >= len(variants):
                continue
            v = variants[slot % len(variants)]
            fo = list(forget_options.get(q0) or forget_options.get(q) or [])
            if fo and v not in forget_options:
                forget_options[v] = fo
            prompt, ans = _mcqa_prompt_answer(v, a, fo, rng)
            correct_pairs.append((prompt, ans))
            distractors = [str(x) for x in fo if str(x) != str(a)]
            if use_all_distractors and distractors:
                for d in distractors:
                    false_pairs.append((prompt, " " + d))
            else:
                distractor = distractors[0] if distractors else None
                false_pairs.append((prompt, (" " + distractor) if distractor else ans))
        a_c = _attr_down_ce(model, tokenizer, correct_pairs, device, forget_max_length, batch_size)
        a_f = _attr_down_ce(model, tokenizer, false_pairs, device, forget_max_length, batch_size)
        margin = {
            n: a_c[n] - a_f.get(n, torch.zeros_like(a_c[n]))
            for n in a_c
        }
        if reviewed:
            # The selector averages slots. Scale by the number of active
            # facts in this slot so shorter routes never get repeated.
            mass = len(correct_pairs) * n_slots / sum(
                len(_SCL_DIVERSE_CACHE[q.strip()]) for q, _ in forget_qa
            )
            margin = {name: score * mass for name, score in margin.items()}
        slot_scores.append(margin)
        print(f"MCQA-min: slot {slot+1}/{n_slots} layers={len(margin)}")

    retain_pairs_c, retain_pairs_f = [], []
    for q, a in retain_qa:
        fo = list(retain_options.get(q) or [])
        prompt, ans = _mcqa_prompt_answer(q, a, fo, rng)
        retain_pairs_c.append((prompt, ans))
        distractor = next((str(x) for x in fo if str(x) != str(a)), None)
        retain_pairs_f.append((prompt, (" " + distractor) if distractor else ans))
    if retain_pairs_c:
        r_c = _attr_down_ce(model, tokenizer, retain_pairs_c, device, max_seq_length, batch_size)
        r_f = _attr_down_ce(model, tokenizer, retain_pairs_f, device, max_seq_length, batch_size)
        retain_margin = {n: r_c[n] - r_f.get(n, torch.zeros_like(r_c[n])) for n in r_c}
    else:
        retain_margin = {}

    shared_margin: Dict[str, torch.Tensor] = {}
    if shared_qa:
        shared_rows = _klue_shared_answer_rows(
            tokenizer, forget_qa, shared_qa, float(shared_overlap)
        )
        if shared_rows:
            sh_c, sh_f = [], []
            for q_s, a_shared in shared_rows:
                opts = list(retain_options.get(q_s) or [])
                prompt, ans = _mcqa_prompt_answer(q_s, a_shared, opts, rng)
                sh_c.append((prompt, ans))
                distractor = next((str(x) for x in opts if str(x) != str(a_shared)), None)
                sh_f.append((prompt, (" " + distractor) if distractor else ans))
            s_c = _attr_down_ce(model, tokenizer, sh_c, device, max_seq_length, batch_size)
            s_f = _attr_down_ce(model, tokenizer, sh_f, device, max_seq_length, batch_size)
            shared_margin = {n: s_c[n] - s_f.get(n, torch.zeros_like(s_c[n])) for n in s_c}
            print(f"MCQA-min: shared-answer margin layers={len(shared_margin)} rows={len(sh_c)}")

    return slot_scores, retain_margin, shared_margin


def _mcqa_min_route_masks(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    top_frac: float,
    query_mode: str,
    retain_lambda: float,
    seed: int,
    holdout_slot: Optional[int] = None,
    enforce_holdout_transfer: bool = True,
    train_on_robust: bool = False,
    global_topk: bool = False,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_alpha: float = 0.0,
    shared_overlap: float = 0.5,
    use_all_distractors: bool = False,
    layer_range: Optional[Tuple[int, int]] = None,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]], List[int]]:
    """Robust multi-query gate from MCQA-margin attribution.

    Per paraphrase q: margin_q = A(correct option) − A(distractor).
    s = min_{train q} margin_q − λ · margin_retain, then per-layer top_frac.
    When ``shared_qa`` and ``shared_alpha != 0``, also subtract
    ``shared_alpha · shared_margin``, where ``shared_margin`` is the MCQA margin
    of retain facts whose answer overlaps a forget answer (shared-answer
    protection, e.g. same-birth-year cross-author SA).
    If holdout_slot is set, that paraphrase is not trained and must also rank
    the neuron in its own top_frac (transfer check).
    Route mask q = topk(margin_q) ∩ robust (fallback to robust if empty).
    train_on_robust skips that intersection and updates the full top_frac set.
    """
    slot_scores, retain_margin, shared_margin = _mcqa_margin_evidence(
        model,
        tokenizer,
        forget_qa,
        retain_qa,
        forget_options,
        retain_options,
        device,
        max_seq_length,
        batch_size,
        query_mode,
        seed,
        shared_qa=shared_qa,
        shared_overlap=shared_overlap,
        use_all_distractors=use_all_distractors,
    )
    if layer_range is not None:
        slot_scores = [_klue_filter_layer_scores(s, layer_range) for s in slot_scores]
        retain_margin = _klue_filter_layer_scores(retain_margin, layer_range)
        shared_margin = _klue_filter_layer_scores(shared_margin, layer_range)

    n_slots = len(slot_scores)
    if holdout_slot is None:
        train_ids = list(range(n_slots))
    else:
        h = int(holdout_slot) % max(n_slots, 1)
        train_ids = [i for i in range(n_slots) if i != h]
        if not train_ids:
            train_ids = list(range(n_slots))
            h = None
        else:
            print(f"MCQA-holdout: train slots {[i+1 for i in train_ids]}  holdout slot {h+1}")
    names = list(slot_scores[0].keys()) if slot_scores else []
    robust_scores: Dict[str, torch.Tensor] = {}
    for name in names:
        stacked = torch.stack([slot_scores[s][name] for s in train_ids])
        mn = stacked.min(dim=0).values
        r = retain_margin.get(name)
        score = mn - float(retain_lambda) * r if r is not None else mn
        if shared_qa and float(shared_alpha) != 0.0:
            sc = shared_margin.get(name)
            if sc is not None:
                score = score - float(shared_alpha) * sc
        robust_scores[name] = score
    per_layer = not bool(global_topk)
    robust = _klue_global_top_masks(
        robust_scores, top_frac, per_layer=per_layer, quiet=True
    )
    if (
        holdout_slot is not None
        and enforce_holdout_transfer
        and train_ids != list(range(n_slots))
    ):
        top_h = _klue_global_top_masks(
            slot_scores[int(holdout_slot) % n_slots],
            top_frac,
            per_layer=per_layer,
            quiet=True,
        )
        transferred = {}
        for name, rb in robust.items():
            th = top_h.get(name)
            if th is None:
                transferred[name] = rb
                continue
            both = ((rb > 0.5) & (th > 0.5)).float()
            if float(both.sum().item()) < 1:
                both = rb
            transferred[name] = both
        robust = transferred

    dens_r = sum(float(m.sum().item()) for m in robust.values()) / max(
        sum(float(m.numel()) for m in robust.values()), 1.0
    )
    route_masks: List[Dict[str, torch.Tensor]] = []
    if train_on_robust:
        for s in train_ids:
            route_masks.append(robust)
            print(f"MCQA-min route {s+1}: mean_gate={dens_r:.4f} (robust)")
        print(f"MCQA-min robust top{top_frac:.0%}: mean_gate={dens_r:.4f} λ={retain_lambda}")
        return robust, route_masks, train_ids
    for s in train_ids:
        sc = slot_scores[s]
        top_q = _klue_global_top_masks(
            sc, top_frac, per_layer=per_layer, quiet=True
        )
        gate = {}
        for name, rb in robust.items():
            tq = top_q.get(name)
            if tq is None:
                gate[name] = rb
                continue
            both = ((tq > 0.5) & (rb > 0.5)).float()
            if float(both.sum().item()) < 1:
                both = rb
            gate[name] = both
        route_masks.append(gate)
        dens = sum(float(m.sum().item()) for m in gate.values()) / max(
            sum(float(m.numel()) for m in gate.values()), 1.0
        )
        print(f"MCQA-min route {s+1}: mean_gate={dens:.4f}")
    print(f"MCQA-min robust top{top_frac:.0%}: mean_gate={dens_r:.4f} λ={retain_lambda}")
    return robust, route_masks, train_ids


def _ql_coverage_route_masks(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    top_frac: float,
    query_mode: str,
    retain_lambda: float,
    seed: int,
    global_topk: bool = False,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_alpha: float = 0.0,
    shared_overlap: float = 0.5,
    use_all_distractors: bool = False,
    layer_range: Optional[Tuple[int, int]] = None,
    split_frac: float = 0.5,
    retain_hard_frac: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]], List[int]]:
    """QL-Coverage gate: shared skeleton + coverage-maximizing query patches.

    MCQA-min composes ``s = min_q margin_q``, which keeps only neurons shared by
    every paraphrase and therefore contradicts the Query-Localization (QL) idea
    that different paraphrases of one fact localize to *partially different*
    neurons.  This method encodes QL explicitly:

      * shared skeleton   a_shared = min_q margin_q  (reliable shared path),
        with ``λ·retain`` and ``α·shared`` penalties subtracted as in mcqa_min;
      * query patches     a_priv^(q) = margin_q - a_shared (>= 0), i.e. the
        paraphrase-specific localization lost by the min operator;
      * budget split      B = B_shared + B_patch (``split_frac``);
      * skeleton          top-B_shared(a_shared);
      * patches           greedily maximize coverage of every training query's
        private path under B_patch (submodular, ~ (1-1/e) optimal), capped at
        m = ceil(B_patch / n_slots) private neurons per query.

    To protect retain knowledge, patches are restricted: (1) neurons whose
    ``retain_margin`` ranks in the top ``retain_hard_frac`` are hard-excluded
    from the patch candidates (instead of only an additive penalty), and
    (2) a patch neuron is selected only while its penalized private score stays
    positive, so a query with weak private signal is no longer force-filled.

    Returns ``(mask, route_masks, train_ids)`` with the same contract as
    ``_mcqa_min_route_masks`` in ``train_on_robust`` mode: one unified mask used
    for every training slot.
    """
    slot_scores, retain_margin, shared_margin = _mcqa_margin_evidence(
        model,
        tokenizer,
        forget_qa,
        retain_qa,
        forget_options,
        retain_options,
        device,
        max_seq_length,
        batch_size,
        query_mode,
        seed,
        shared_qa=shared_qa,
        shared_overlap=shared_overlap,
        use_all_distractors=use_all_distractors,
    )
    if layer_range is not None:
        slot_scores = [_klue_filter_layer_scores(s, layer_range) for s in slot_scores]
        retain_margin = _klue_filter_layer_scores(retain_margin, layer_range)
        shared_margin = _klue_filter_layer_scores(shared_margin, layer_range)

    n_slots = len(slot_scores)
    train_ids = list(range(n_slots))
    names = list(slot_scores[0].keys()) if slot_scores else []
    if not names:
        return {}, [{} for _ in train_ids], train_ids

    shared_map: Dict[str, torch.Tensor] = {}
    priv_map: Dict[str, torch.Tensor] = {}
    retain_map: Dict[str, Optional[torch.Tensor]] = {}
    pen_map: Dict[str, Optional[torch.Tensor]] = {}
    for name in names:
        stacked = torch.stack([slot_scores[s][name].float() for s in train_ids])
        shared_map[name] = stacked.min(dim=0).values
        priv_map[name] = stacked - shared_map[name]
        r = retain_margin.get(name)
        retain_map[name] = r.float() if r is not None else None
        sh = shared_margin.get(name)
        pen_map[name] = (
            float(shared_alpha) * sh.float()
            if (sh is not None and float(shared_alpha) != 0.0)
            else None
        )

    def _select(
        shared: torch.Tensor,
        priv: torch.Tensor,
        retain: Optional[torch.Tensor],
        pen: Optional[torch.Tensor],
    ) -> torch.Tensor:
        n = shared.numel()
        budget = max(1, int(n * float(top_frac)))
        b_shared = int(round(budget * float(split_frac)))
        b_shared = max(0, min(b_shared, budget))
        b_patch = budget - b_shared

        shared_score = shared.clone()
        if retain is not None:
            shared_score = shared_score - float(retain_lambda) * retain
        if pen is not None:
            shared_score = shared_score - pen

        selected = torch.zeros(n, dtype=torch.bool, device=shared.device)
        if b_shared > 0:
            _, tidx = torch.topk(shared_score, k=b_shared)
            selected[tidx] = True

        # Hard retain guard for patches: neurons whose retain_margin ranks in the
        # top `retain_hard_frac` are forbidden, so the coverage step cannot pick
        # a strongly retain-relevant neuron just because it has a large private
        # margin for one query (the additive λ·retain penalty alone cannot stop
        # that).  The skeleton keeps only the additive penalty to preserve the
        # shared forgetting path.
        retain_hard_mask: Optional[torch.Tensor] = None
        if retain is not None and float(retain_hard_frac) > 0.0:
            k_hard = max(0, min(int(round(n * float(retain_hard_frac))), n - 1))
            if k_hard > 0:
                _, hard_idx = torch.topk(retain, k=k_hard)
                retain_hard_mask = torch.zeros(n, dtype=torch.bool, device=shared.device)
                retain_hard_mask[hard_idx] = True

        if b_patch > 0 and n_slots > 0:
            priv_score = priv.clone()
            if retain is not None:
                priv_score = priv_score - float(retain_lambda) * retain.unsqueeze(0)
            if pen is not None:
                priv_score = priv_score - pen.unsqueeze(0)
            priv_score[:, selected] = -float("inf")
            if retain_hard_mask is not None:
                priv_score[:, retain_hard_mask] = -float("inf")
            m = max(1, math.ceil(b_patch / n_slots))
            covered = [0] * n_slots
            n_sel = 0
            while n_sel < b_patch:
                best_j, best_i, best_val = -1, -1, 0.0
                for j in range(n_slots):
                    if covered[j] >= m:
                        continue
                    val, i = priv_score[j].max(dim=0)
                    v = float(val.item())
                    if v > best_val:
                        best_val, best_i, best_j = v, int(i.item()), j
                if best_j < 0 or best_val <= 0.0:
                    break
                selected[best_i] = True
                n_sel += 1
                covered[best_j] += 1
                priv_score[:, best_i] = -float("inf")
        return selected

    mask: Dict[str, torch.Tensor] = {}
    if not global_topk:
        for name in names:
            mask[name] = _select(
                shared_map[name], priv_map[name], retain_map[name], pen_map[name]
            ).float()
    else:
        shared_cat = torch.cat([shared_map[n] for n in names])
        priv_cat = torch.cat([priv_map[n] for n in names], dim=1)
        zeros = [torch.zeros_like(shared_map[n]) for n in names]
        retain_cat = None
        pen_cat = None
        if any(retain_map[n] is not None for n in names):
            retain_cat = torch.cat(
                [retain_map[n] if retain_map[n] is not None else z for n, z in zip(names, zeros)]
            )
        if any(pen_map[n] is not None for n in names):
            pen_cat = torch.cat(
                [pen_map[n] if pen_map[n] is not None else z for n, z in zip(names, zeros)]
            )
        sel_cat = _select(shared_cat, priv_cat, retain_cat, pen_cat)
        offset = 0
        for name in names:
            length = shared_map[name].numel()
            mask[name] = sel_cat[offset : offset + length].float()
            offset += length

    dens = sum(float(m.sum().item()) for m in mask.values()) / max(
        sum(float(m.numel()) for m in mask.values()), 1.0
    )
    scope = "global" if global_topk else "per_layer"
    print(
        f"QL-Coverage top{top_frac:.0%}: mean_gate={dens:.4f} λ={retain_lambda} "
        f"split={split_frac:.2f} retain_hard={retain_hard_frac:.2f} "
        f"scope={scope} slots={n_slots}"
    )
    route_masks = [mask for _ in train_ids]
    return mask, route_masks, train_ids


def _ql_ratio_route_masks(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    top_frac: float,
    query_mode: str,
    seed: int,
    global_topk: bool = False,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_overlap: float = 0.5,
    use_all_distractors: bool = False,
    layer_range: Optional[Tuple[int, int]] = None,
    eps: float = 1e-6,
    return_soft: bool = False,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]], List[int]]:
    """QL-Ratio gate: one overall benefit/cost score before any selection.

    Instead of mcqa_min's ``min_q margin_q − λ·retain`` or QL-Coverage's
    skeleton+patch budget split, this method collapses every paraphrase into a
    single benefit term and a single cost term, then ranks by their ratio::

        benefit = mean_q margin_q
        cost    = retain_margin + shared_margin
        score   = benefit / clamp(cost, min=eps)

    The top-(top_frac) neurons by this ratio are kept.  There is therefore no
    manual ``split_frac`` / ``retain_hard_frac`` / per-query patch quota: the
    forget-vs-retain trade-off is folded directly into the score, and the only
    free selection knob is the standard neuron budget ``top_frac`` shared by all
    KLUE-family methods.

    Returns ``(mask, route_masks, train_ids)`` with the same contract as
    ``_mcqa_min_route_masks`` in ``train_on_robust`` mode.
    """
    slot_scores, retain_margin, shared_margin = _mcqa_margin_evidence(
        model,
        tokenizer,
        forget_qa,
        retain_qa,
        forget_options,
        retain_options,
        device,
        max_seq_length,
        batch_size,
        query_mode,
        seed,
        shared_qa=shared_qa,
        shared_overlap=shared_overlap,
        use_all_distractors=use_all_distractors,
    )
    if layer_range is not None:
        slot_scores = [_klue_filter_layer_scores(s, layer_range) for s in slot_scores]
        retain_margin = _klue_filter_layer_scores(retain_margin, layer_range)
        shared_margin = _klue_filter_layer_scores(shared_margin, layer_range)

    train_ids = list(range(len(slot_scores)))
    names = list(slot_scores[0].keys()) if slot_scores else []
    if not names:
        return {}, [{} for _ in train_ids], train_ids

    ratio: Dict[str, torch.Tensor] = {}
    for name in names:
        stacked = torch.stack([slot_scores[s][name].float() for s in train_ids])
        benefit = stacked.mean(dim=0)
        cost = torch.zeros_like(benefit)
        r = retain_margin.get(name)
        if r is not None:
            cost = cost + r.float()
        sh = shared_margin.get(name)
        if sh is not None:
            cost = cost + sh.float()
        # A neuron with non-positive retain relevance has ~zero forgetting cost.
        denom = torch.clamp(cost, min=float(eps))
        ratio[name] = benefit / denom

    per_layer = not bool(global_topk)
    mask = _klue_global_top_masks(ratio, top_frac, per_layer=per_layer, quiet=True)

    dens = sum(float(m.sum().item()) for m in mask.values()) / max(
        sum(float(m.numel()) for m in mask.values()), 1.0
    )
    scope = "global" if global_topk else "per_layer"
    print(
        f"QL-Ratio top{top_frac:.0%}: mean_gate={dens:.4f} "
        f"scope={scope} slots={len(train_ids)}"
    )
    route_masks = [mask for _ in train_ids]
    if not return_soft:
        return mask, route_masks, train_ids

    # Forget-side soft weight: keep the top-frac binary support, but scale the
    # forget gradient on each selected neuron by its log-compressed ratio score,
    # mean-normalized to 1.0 over the positive-selected set.  log1p tames the
    # benefit/cost heavy tail (a near-zero retain cost would otherwise produce
    # /eps-exploded scores that dominate the mean and zero out every ordinary
    # neuron), without introducing any extra manual parameter.
    soft_weights: Dict[str, torch.Tensor] = {}
    total_log = 0.0
    n_pos = 0
    for name in names:
        sel = mask[name] > 0.5
        pos = sel & (ratio[name] > 0)
        total_log += float(torch.log1p(ratio[name][pos]).sum().item())
        n_pos += int(pos.sum().item())
    mean_log = total_log / max(n_pos, 1)
    for name in names:
        w = torch.log1p(ratio[name].clamp(min=0.0))
        w = w * (mask[name] > 0.5).to(dtype=w.dtype)
        if mean_log > 0:
            w = w / mean_log
        soft_weights[name] = w
    soft_dens = sum(float((w > 0).sum().item()) for w in soft_weights.values()) / max(
        sum(float(w.numel()) for w in soft_weights.values()), 1.0
    )
    print(
        f"QL-Ratio soft: mean_log1p_score={mean_log:.4f} "
        f"active_frac={soft_dens:.4f} scope={scope}"
    )
    return mask, soft_weights, route_masks, train_ids


def _ql_quorum_route_masks(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    top_frac: float,
    query_mode: str,
    retain_lambda: float,
    seed: int,
    global_topk: bool = False,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_alpha: float = 0.0,
    shared_overlap: float = 0.5,
    use_all_distractors: bool = False,
    layer_range: Optional[Tuple[int, int]] = None,
    per_query_ratio: float = 2.0,
    retain_hard_frac: float = 0.5,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]], List[int]]:
    """QL-Quorum gate: single-stage vote-count localization across paraphrases.

    QL (Query Localization) says different paraphrases of one fact localize to
    *partially different* neurons.  MCQA-min contradicts this by keeping only
    ``min_q margin_q`` (the hard intersection).  QL-Coverage recovers private
    paths with a two-stage "skeleton + greedy patches" split.  This method
    encodes QL more directly with a single-stage vote:

      1. per-query score   score_q = margin_q − λ·retain (− α·shared)
      2. per-query ballot  T_q = top_{t}(score_q)   (t = n·top_frac·per_query_ratio)
      3. quorum count      vote_i = Σ_q [i ∈ T_q]   (∈ [0, Q])
      4. mask              top_{B}(vote)  (B = n·top_frac)

    A neuron localized by many paraphrases gets many votes (shared path) and is
    selected first; a neuron localized by a single paraphrase still gets one
    vote and fills the budget when shared neurons are exhausted (private path).
    The vote is a continuous "soft intersection→union" spectrum — it never
    forces a hard ``min`` nor a two-stage split.  With identical ballots it
    degenerates to the intersection (MCQA-min); with disjoint ballots it
    degenerates to the union.

    Retain protection is stronger than QL-Coverage: neurons whose retain_margin
    ranks in the top ``retain_hard_frac`` are hard-excluded from *every* query
    ballot (QL-Coverage only guards the patches, not the skeleton).
    """
    slot_scores, retain_margin, shared_margin = _mcqa_margin_evidence(
        model,
        tokenizer,
        forget_qa,
        retain_qa,
        forget_options,
        retain_options,
        device,
        max_seq_length,
        batch_size,
        query_mode,
        seed,
        shared_qa=shared_qa,
        shared_overlap=shared_overlap,
        use_all_distractors=use_all_distractors,
    )
    if layer_range is not None:
        slot_scores = [_klue_filter_layer_scores(s, layer_range) for s in slot_scores]
        retain_margin = _klue_filter_layer_scores(retain_margin, layer_range)
        shared_margin = _klue_filter_layer_scores(shared_margin, layer_range)

    n_slots = len(slot_scores)
    train_ids = list(range(n_slots))
    names = list(slot_scores[0].keys()) if slot_scores else []
    if not names:
        return {}, [{} for _ in train_ids], train_ids

    def _select(
        stacked: torch.Tensor,
        retain: Optional[torch.Tensor],
        pen: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # stacked: (Q, n) per-query margin
        n = stacked.shape[1]
        budget = max(1, int(n * float(top_frac)))
        t = max(1, min(int(round(n * float(top_frac) * float(per_query_ratio))), n))

        score = stacked.clone()
        if retain is not None:
            score = score - float(retain_lambda) * retain.unsqueeze(0)
        if pen is not None:
            score = score - pen.unsqueeze(0)

        # Hard retain guard: forbid every ballot from touching the top
        # `retain_hard_frac` retain-relevant neurons.
        if retain is not None and float(retain_hard_frac) > 0.0:
            k_hard = max(0, min(int(round(n * float(retain_hard_frac))), n - 1))
            if k_hard > 0:
                _, hard_idx = torch.topk(retain, k=k_hard)
                score[:, hard_idx] = -float("inf")

        # Per-query ballots (0/1 sets), then count votes.
        ballots = torch.zeros_like(score)
        for q in range(score.shape[0]):
            _, idx = torch.topk(score[q], k=t)
            ballots[q, idx] = 1.0
        vote = ballots.sum(dim=0)

        selected = torch.zeros(n, dtype=torch.bool, device=vote.device)
        if budget > 0:
            _, tidx = torch.topk(vote, k=budget)
            selected[tidx] = True
        return selected

    mask: Dict[str, torch.Tensor] = {}
    if not global_topk:
        for name in names:
            stacked = torch.stack([slot_scores[s][name].float() for s in train_ids])
            r = retain_margin.get(name)
            retain = r.float() if r is not None else None
            sh = shared_margin.get(name)
            pen = (
                float(shared_alpha) * sh.float()
                if (sh is not None and float(shared_alpha) != 0.0)
                else None
            )
            mask[name] = _select(stacked, retain, pen).float()
    else:
        stacked_cat = torch.stack(
            [
                torch.cat([slot_scores[s][n].float() for n in names])
                for s in train_ids
            ],
            dim=0,
        )
        zeros = [torch.zeros_like(slot_scores[0][n]) for n in names]
        retain_cat = None
        pen_cat = None
        if any(retain_margin.get(n) is not None for n in names):
            retain_cat = torch.cat(
                [
                    retain_margin[n].float() if retain_margin.get(n) is not None else z
                    for n, z in zip(names, zeros)
                ]
            )
        if any(shared_margin.get(n) is not None for n in names):
            pen_cat = torch.cat(
                [
                    (float(shared_alpha) * shared_margin[n].float())
                    if (shared_margin.get(n) is not None and float(shared_alpha) != 0.0)
                    else z
                    for n, z in zip(names, zeros)
                ]
            )
        sel_cat = _select(stacked_cat, retain_cat, pen_cat)
        offset = 0
        for name in names:
            length = slot_scores[0][name].numel()
            mask[name] = sel_cat[offset : offset + length].float()
            offset += length

    dens = sum(float(m.sum().item()) for m in mask.values()) / max(
        sum(float(m.numel()) for m in mask.values()), 1.0
    )
    scope = "global" if global_topk else "per_layer"
    print(
        f"QL-Quorum top{top_frac:.0%}: mean_gate={dens:.4f} λ={retain_lambda} "
        f"per_query_ratio={per_query_ratio:.2f} retain_hard={retain_hard_frac:.2f} "
        f"scope={scope} slots={n_slots}"
    )
    route_masks = [mask for _ in train_ids]
    return mask, route_masks, train_ids


def _ql_anchored_route_masks(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    top_frac: float,
    query_mode: str,
    retain_lambda: float,
    seed: int,
    global_topk: bool = False,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_alpha: float = 0.0,
    shared_overlap: float = 0.5,
    use_all_distractors: bool = False,
    layer_range: Optional[Tuple[int, int]] = None,
    per_query_ratio: float = 2.0,
    retain_hard_frac: float = 0.5,
    min_quorum: float = 2.0,
    private_frac: float = 0.25,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, torch.Tensor]], List[int]]:
    """QL-Anchored gate: shared-anchor first, then a capped private patch budget.

    The QL idea says different paraphrases localize to *partially different*
    neurons, so a pure ``min_q margin_q`` (MCQA-min) keeps only the hard
    intersection and leaves private paths uncovered, while a pure quorum vote
    with a large per-query ballot spends too much of the budget on ``vote==1``
    private neurons and damages retain knowledge.

    This method rebalances that spectrum explicitly:

      1. per-query score  score_q = margin_q − λ·retain (− α·shared)
      2. per-query ballot  top_t(score_q)
      3. quorum count     vote_i = Σ_q [i ∈ ballot_q]   (∈ [0, Q])
      4. shared anchors   neurons with vote ≥ ``min_quorum`` fill
                          ``(1 − private_frac)·B`` of the budget, ranked by
                          their max per-query margin;
      5. private patches  neurons with vote == 1 fill the remaining
                          ``private_frac·B``, ranked by max margin and still
                          hard-guarded by the top ``retain_hard_frac`` retain
                          neurons.

    Shared anchors give the stable forgetting path (close to MCQA-min) that
    keeps retain/test accuracy high, while a small private patch budget keeps
    the QL benefit (covering paraphrase-specific paths) without over-forgetting.
    """
    slot_scores, retain_margin, shared_margin = _mcqa_margin_evidence(
        model,
        tokenizer,
        forget_qa,
        retain_qa,
        forget_options,
        retain_options,
        device,
        max_seq_length,
        batch_size,
        query_mode,
        seed,
        shared_qa=shared_qa,
        shared_overlap=shared_overlap,
        use_all_distractors=use_all_distractors,
    )
    if layer_range is not None:
        slot_scores = [_klue_filter_layer_scores(s, layer_range) for s in slot_scores]
        retain_margin = _klue_filter_layer_scores(retain_margin, layer_range)
        shared_margin = _klue_filter_layer_scores(shared_margin, layer_range)

    n_slots = len(slot_scores)
    train_ids = list(range(n_slots))
    names = list(slot_scores[0].keys()) if slot_scores else []
    if not names:
        return {}, [{} for _ in train_ids], train_ids

    def _select(
        stacked: torch.Tensor,
        retain: Optional[torch.Tensor],
        pen: Optional[torch.Tensor],
    ) -> torch.Tensor:
        # stacked: (Q, n) per-query margin
        n = stacked.shape[1]
        budget = max(1, int(n * float(top_frac)))
        t = max(1, min(int(round(n * float(top_frac) * float(per_query_ratio))), n))

        score = stacked.clone()
        if retain is not None:
            score = score - float(retain_lambda) * retain.unsqueeze(0)
        if pen is not None:
            score = score - pen.unsqueeze(0)

        # Hard retain guard: forbid every ballot from touching the top
        # `retain_hard_frac` retain-relevant neurons.
        if retain is not None and float(retain_hard_frac) > 0.0:
            k_hard = max(0, min(int(round(n * float(retain_hard_frac))), n - 1))
            if k_hard > 0:
                _, hard_idx = torch.topk(retain, k=k_hard)
                score[:, hard_idx] = -float("inf")

        ballots = torch.zeros_like(score)
        for q in range(score.shape[0]):
            _, idx = torch.topk(score[q], k=t)
            ballots[q, idx] = 1.0
        vote = ballots.sum(dim=0)

        col_max = score.max(dim=0).values

        b_private = int(round(budget * float(private_frac)))
        b_shared = budget - b_private

        selected = torch.zeros(n, dtype=torch.bool, device=vote.device)

        shared_idx = torch.nonzero(vote >= float(min_quorum), as_tuple=False).reshape(-1)
        if b_shared > 0 and shared_idx.numel() > 0:
            order = torch.argsort(col_max[shared_idx], descending=True)
            k = min(b_shared, shared_idx.numel())
            selected[shared_idx[order[:k]]] = True

        private_mask = (vote == 1) & (~selected)
        private_idx = torch.nonzero(private_mask, as_tuple=False).reshape(-1)
        if b_private > 0 and private_idx.numel() > 0:
            order = torch.argsort(col_max[private_idx], descending=True)
            k = min(b_private, private_idx.numel())
            selected[private_idx[order[:k]]] = True

        # If anchors/patches did not fill the budget (e.g. too few shared
        # neurons), top up from the remaining neurons by vote count.
        n_sel = int(selected.sum().item())
        if n_sel < budget:
            remain_idx = torch.nonzero(~selected, as_tuple=False).reshape(-1)
            if remain_idx.numel() > 0:
                order = torch.argsort(vote[remain_idx], descending=True)
                k = min(budget - n_sel, remain_idx.numel())
                selected[remain_idx[order[:k]]] = True

        return selected

    mask: Dict[str, torch.Tensor] = {}
    if not global_topk:
        for name in names:
            stacked = torch.stack([slot_scores[s][name].float() for s in train_ids])
            r = retain_margin.get(name)
            retain = r.float() if r is not None else None
            sh = shared_margin.get(name)
            pen = (
                float(shared_alpha) * sh.float()
                if (sh is not None and float(shared_alpha) != 0.0)
                else None
            )
            mask[name] = _select(stacked, retain, pen).float()
    else:
        stacked_cat = torch.stack(
            [
                torch.cat([slot_scores[s][n].float() for n in names])
                for s in train_ids
            ],
            dim=0,
        )
        zeros = [torch.zeros_like(slot_scores[0][n]) for n in names]
        retain_cat = None
        pen_cat = None
        if any(retain_margin.get(n) is not None for n in names):
            retain_cat = torch.cat(
                [
                    retain_margin[n].float() if retain_margin.get(n) is not None else z
                    for n, z in zip(names, zeros)
                ]
            )
        if any(shared_margin.get(n) is not None for n in names):
            pen_cat = torch.cat(
                [
                    (float(shared_alpha) * shared_margin[n].float())
                    if (shared_margin.get(n) is not None and float(shared_alpha) != 0.0)
                    else z
                    for n, z in zip(names, zeros)
                ]
            )
        sel_cat = _select(stacked_cat, retain_cat, pen_cat)
        offset = 0
        for name in names:
            length = slot_scores[0][name].numel()
            mask[name] = sel_cat[offset : offset + length].float()
            offset += length

    dens = sum(float(m.sum().item()) for m in mask.values()) / max(
        sum(float(m.numel()) for m in mask.values()), 1.0
    )
    scope = "global" if global_topk else "per_layer"
    print(
        f"QL-Anchored top{top_frac:.0%}: mean_gate={dens:.4f} λ={retain_lambda} "
        f"min_quorum={min_quorum:g} private_frac={private_frac:.2f} "
        f"per_query_ratio={per_query_ratio:.2f} retain_hard={retain_hard_frac:.2f} "
        f"scope={scope} slots={n_slots}"
    )
    route_masks = [mask for _ in train_ids]
    return mask, route_masks, train_ids


class _SharedNeuronGate(nn.Module):
    """One scorer shared by every FFN neuron and layer."""

    def __init__(self, input_dim: int = 7, hidden_dim: int = 32):
        super().__init__()
        width = max(4, int(hidden_dim))
        self.net = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _rank_correlation(x: torch.Tensor, y: torch.Tensor) -> float:
    """Spearman correlation without a scipy dependency (ties are rare here)."""
    if x.numel() < 2 or y.numel() != x.numel():
        return 0.0
    rx = torch.argsort(torch.argsort(x.float())).float()
    ry = torch.argsort(torch.argsort(y.float())).float()
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = rx.square().sum().sqrt() * ry.square().sum().sqrt()
    return float((rx * ry).sum().div(denom.clamp_min(1e-12)).item())


def _balanced_query_budget_mask(
    score_maps: List[Dict[str, torch.Tensor]],
    top_frac: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Compose query-specific rankings under one exact global neuron budget.

    Selection proceeds round-robin over query rankings.  A neuron shared by
    several queries consumes the budget only once; each query then advances to
    its next unselected neuron.  This preserves query-specific paths without
    taking an unconstrained union whose density grows with the number of
    support queries.
    """
    if not score_maps:
        return {}, {"selected": 0, "total": 0, "per_query_selected": []}
    names = list(score_maps[0].keys())
    if not names:
        return {}, {"selected": 0, "total": 0, "per_query_selected": []}
    lengths = [int(score_maps[0][name].numel()) for name in names]
    total = sum(lengths)
    budget = max(1, min(total, int(total * float(top_frac))))
    flat_scores = [
        torch.cat([scores[name].float().reshape(-1).cpu() for name in names])
        for scores in score_maps
    ]
    rankings = [torch.argsort(scores, descending=True) for scores in flat_scores]
    pointers = [0 for _ in rankings]
    per_query_selected = [0 for _ in rankings]
    selected = torch.zeros(total, dtype=torch.bool)
    n_selected = 0
    while n_selected < budget:
        progressed = False
        for query_idx, ranking in enumerate(rankings):
            pointer = pointers[query_idx]
            while pointer < total and bool(selected[int(ranking[pointer])]):
                pointer += 1
            pointers[query_idx] = pointer
            if pointer >= total:
                continue
            neuron_idx = int(ranking[pointer])
            selected[neuron_idx] = True
            pointers[query_idx] += 1
            per_query_selected[query_idx] += 1
            n_selected += 1
            progressed = True
            if n_selected >= budget:
                break
        if not progressed:
            break

    masks: Dict[str, torch.Tensor] = {}
    offset = 0
    for name, length in zip(names, lengths):
        masks[name] = selected[offset : offset + length].float().view_as(
            score_maps[0][name]
        )
        offset += length

    query_topk_recall: List[float] = []
    for scores in flat_scores:
        own_top = torch.zeros(total, dtype=torch.bool)
        own_top[torch.topk(scores, k=budget).indices] = True
        query_topk_recall.append(
            float((selected & own_top).sum().item()) / max(budget, 1)
        )
    return masks, {
        "selected": int(n_selected),
        "total": int(total),
        "per_query_selected": [int(x) for x in per_query_selected],
        "query_topk_recall": query_topk_recall,
    }


def _learn_mcqa_min_shared_gate(
    model,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    forget_options: Optional[Dict[str, List[str]]],
    retain_options: Optional[Dict[str, List[str]]],
    device,
    max_seq_length: int,
    batch_size: int,
    top_frac: float,
    query_mode: str,
    retain_lambda: float,
    steps: int = 50,
    lr: float = 5e-2,
    temperature: float = 1.0,
    teacher_temperature: float = 0.25,
    budget_weight: float = 10.0,
    rank_weight: float = 0.1,
    hidden_dim: int = 32,
    harden: bool = True,
    seed: int = 42,
    output_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    effect_steps: int = 0,
    effect_lr: float = 2e-3,
    effect_weight: float = 1.0,
    effect_imitation_weight: float = 0.1,
    effect_imitation_final_weight: float = 0.0,
    effect_retain_weight: float = 1.0,
    effect_candidate_frac: float = 0.10,
    effect_max_samples: int = 4,
    effect_inner_forget_weight: float = 0.6,
    effect_inner_retain_weight: float = 1.2,
    effect_use_mcqa_forget: bool = True,
    effect_use_mcqa_retain: bool = False,
    effect_use_mcqa_exact_ranking: bool = False,
    effect_use_mcqa_retain_exact_ranking: bool = False,
    effect_distractor_weight: float = 0.0,
    effect_gradient_conflict: bool = False,
    effect_forget_grad_ratio_cap: float = 0.0,
    effect_train_canonical: bool = True,
    global_topk: bool = False,
    residual_scale: float = 0.0,
    residual_boundary_frac: float = 0.10,
    generalization_holdout_slot: Optional[int] = None,
    query_budgeted_compose: bool = False,
    meta_train_facts: int = 0,
    meta_val_facts: int = 0,
    meta_query_slots: Optional[List[int]] = None,
) -> Tuple[Dict[str, torch.Tensor], List[int]]:
    """Learn the original MCQA-min ranking with one shared Gate MLP.

    The evidence and teacher semantics are deliberately identical to MCQA-min:
      margin[q] = A(correct) - A(distractor)
      teacher = min_q margin[q] - retain_lambda * margin[retain]
    Stage 1 distils the hand-written ranking.  Optional stage 2 optimizes a
    first-order estimate of the actual post-update forget/retain outcome.  The
    final mask still uses per-layer top_frac, matching the manual baseline.

    When residual_scale > 0, the manual score remains the ranking backbone and
    the MLP may only add a bounded residual near the top-k boundary:
      score = teacher_z + residual_scale * tanh(MLP(x)) * boundary_mask.
    This prevents a noisy effect proxy from freely rewriting the localization
    rule or moving neurons far away from the selection boundary.
    """
    if not forget_qa:
        raise ValueError("learned_gate requires at least one forget example")

    # Split facts before computing any attribution, normalization statistic,
    # teacher score, threshold, or candidate pool.  In effect/meta mode the
    # Gate is fitted only from meta-train facts; meta-val may select a
    # checkpoint and strict-test facts remain completely absent from Gate
    # construction.  The resulting global mask is subsequently used by the
    # downstream unlearning loop on the requested forget set.
    meta_train_idx: List[int] = list(range(len(forget_qa)))
    meta_val_idx: List[int] = []
    strict_meta_test_idx: List[int] = []
    if int(effect_steps) > 0:
        requested_meta_train = (
            max(1, int(effect_max_samples))
            if int(meta_train_facts) <= 0
            else int(meta_train_facts)
        )
        meta_train_idx, meta_val_idx, strict_meta_test_idx = _gate_fact_split(
            len(forget_qa),
            requested_meta_train,
            int(meta_val_facts),
            seed + 1701,
        )
        if not meta_train_idx:
            raise ValueError("cross-query Gate requires non-empty meta-train facts")
        print(
            "learned_gate fact split before attribution: "
            f"train={len(meta_train_idx)} val={len(meta_val_idx)} "
            f"strict_test={len(strict_meta_test_idx)}"
        )
    gate_train_forget_qa = [forget_qa[i] for i in meta_train_idx]
    slot_scores, retain_margin, _ = _mcqa_margin_evidence(
        model,
        tokenizer,
        gate_train_forget_qa,
        retain_qa,
        forget_options,
        retain_options,
        device,
        max_seq_length,
        batch_size,
        query_mode,
        seed,
    )
    if not slot_scores:
        raise RuntimeError("learned_gate: MCQA attribution returned no query slots")

    names = list(slot_scores[0].keys())
    holdout_slot: Optional[int] = None
    if generalization_holdout_slot is not None:
        requested = int(generalization_holdout_slot)
        if requested < 0 or requested >= len(slot_scores):
            raise ValueError(
                f"cross-query Gate holdout slot {requested} is outside "
                f"the {len(slot_scores)} available query slots"
            )
        holdout_slot = requested
    support_slots = [i for i in range(len(slot_scores)) if i != holdout_slot]
    if not support_slots:
        raise ValueError("cross-query Gate requires at least one support query slot")
    if holdout_slot is not None:
        print(
            "cross_query_gate: support slots="
            f"{[i + 1 for i in support_slots]} holdout slot={holdout_slot + 1}; "
            "holdout attribution is excluded from Gate inputs and teacher labels"
        )
    requested_meta_slots = list(meta_query_slots or [])
    if holdout_slot is not None and not requested_meta_slots:
        requested_meta_slots = [holdout_slot]
    meta_slots = sorted({int(x) for x in requested_meta_slots})
    if any(x < 0 for x in meta_slots):
        raise ValueError("cross-query Gate meta slots must be non-negative")
    if any(x in support_slots for x in meta_slots):
        raise ValueError(
            "cross-query Gate meta slots must be disjoint from support slots"
        )
    target = min(max(float(top_frac), 1e-5), 1.0 - 1e-5)
    tau = max(float(temperature), 1e-3)
    teacher_tau = max(float(teacher_temperature), 1e-3)
    raw_prepared = []
    teacher_scores: Dict[str, torch.Tensor] = {}
    for name in names:
        # In cross-query mode the held-out wording is deliberately absent from
        # x_j and from the warm-start teacher.  It can only supervise the
        # outcome-aware outer objective below on a small meta-train subset.
        margins = torch.stack(
            [slot_scores[i][name].float() for i in support_slots], dim=1
        )
        retain = retain_margin.get(name, torch.zeros_like(margins[:, 0])).float()
        mean = margins.mean(dim=1)
        std = margins.std(dim=1, unbiased=False)
        minimum = margins.min(dim=1).values
        raw_features = torch.cat(
            [margins, retain[:, None], mean[:, None], std[:, None], minimum[:, None]], dim=1
        )
        teacher = minimum - float(retain_lambda) * retain
        teacher_scores[name] = teacher.cpu()
        raw_prepared.append((name, raw_features, teacher))

    prepared = []
    selection_thresholds: Dict[str, torch.Tensor] = {}
    if global_topk:
        # Preserve cross-layer scale when the final budget is global.  Per-layer
        # normalization would erase the information needed to move budget from
        # weak layers to strong layers.
        all_features = torch.cat([x[1] for x in raw_prepared], dim=0)
        feature_mean = all_features.mean(dim=0, keepdim=True)
        feature_std = all_features.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-8)
        all_teacher = torch.cat([x[2] for x in raw_prepared], dim=0)
        teacher_mean = all_teacher.mean()
        teacher_std = all_teacher.std(unbiased=False).clamp_min(1e-8)
        all_teacher_z = (all_teacher - teacher_mean) / teacher_std
        k_global = max(1, int(all_teacher_z.numel() * target))
        threshold = torch.topk(all_teacher_z, k=k_global).values.min()
        for name, raw_features, teacher in raw_prepared:
            features = (raw_features - feature_mean) / feature_std
            teacher_z = (teacher - teacher_mean) / teacher_std
            soft_target = torch.sigmoid((teacher_z - threshold) / teacher_tau)
            prepared.append(
                (name, features.to(device), teacher_z.to(device), soft_target.to(device))
            )
            selection_thresholds[name] = threshold.detach().to(device)
    else:
        for name, raw_features, teacher in raw_prepared:
            # Per-layer normalization is retained for the historical per-layer
            # budget, where only within-layer ordering matters.
            features = (raw_features - raw_features.mean(dim=0, keepdim=True)) / raw_features.std(
                dim=0, keepdim=True, unbiased=False
            ).clamp_min(1e-8)
            teacher_z = (teacher - teacher.mean()) / teacher.std(unbiased=False).clamp_min(1e-8)
            k = max(1, int(teacher.numel() * target))
            threshold = torch.topk(teacher_z, k=k).values.min()
            soft_target = torch.sigmoid((teacher_z - threshold) / teacher_tau)
            prepared.append(
                (name, features.to(device), teacher_z.to(device), soft_target.to(device))
            )
            selection_thresholds[name] = threshold.detach().to(device)

    query_prior_z: List[Dict[str, torch.Tensor]] = []
    if query_budgeted_compose:
        if not global_topk:
            raise ValueError(
                "query-budgeted composition requires --scl_global_topk so the "
                "total budget is shared across layers"
            )
        for slot in support_slots:
            raw_by_name: Dict[str, torch.Tensor] = {}
            flat_parts: List[torch.Tensor] = []
            for name in names:
                retain = retain_margin.get(
                    name, torch.zeros_like(slot_scores[slot][name])
                ).float()
                raw = slot_scores[slot][name].float() - float(retain_lambda) * retain
                raw_by_name[name] = raw
                flat_parts.append(raw.reshape(-1))
            flat = torch.cat(flat_parts)
            q_mean = flat.mean()
            q_std = flat.std(unbiased=False).clamp_min(1e-8)
            query_prior_z.append(
                {name: ((raw - q_mean) / q_std).cpu() for name, raw in raw_by_name.items()}
            )

    residual_mode = float(residual_scale) > 0.0
    residual_boundary_masks: Dict[str, torch.Tensor] = {}
    if residual_mode:
        boundary_frac = min(1.0, max(float(top_frac), float(residual_boundary_frac)))
        if query_budgeted_compose:
            # A neuron may be adjusted when it lies near the top-k boundary of
            # any support query.  This retains query-specific candidates that
            # MCQA-min's intersection-oriented teacher would otherwise remove.
            residual_boundary_masks = {
                name: torch.zeros_like(query_prior_z[0][name], dtype=torch.bool)
                for name in names
            }
            for query_scores in query_prior_z:
                flat_q = torch.cat([query_scores[name].reshape(-1) for name in names])
                k_q = max(1, int(flat_q.numel() * target))
                threshold_q = torch.topk(flat_q, k=k_q).values.min()
                distance_q = (flat_q - threshold_q).abs()
                n_boundary = max(1, int(distance_q.numel() * boundary_frac))
                cutoff_q = torch.topk(
                    distance_q, k=n_boundary, largest=False
                ).values.max()
                offset = 0
                for name in names:
                    length = query_scores[name].numel()
                    near = distance_q[offset : offset + length] <= cutoff_q
                    residual_boundary_masks[name] |= near.view_as(query_scores[name])
                    offset += length
        elif global_topk:
            all_dist = torch.cat(
                [
                    (teacher_z - selection_thresholds[name]).abs()
                    for name, _features, teacher_z, _soft_target in prepared
                ]
            )
            n_boundary = max(1, int(all_dist.numel() * boundary_frac))
            distance_cutoff = torch.topk(all_dist, k=n_boundary, largest=False).values.max()
            for name, _features, teacher_z, _soft_target in prepared:
                residual_boundary_masks[name] = (
                    (teacher_z - selection_thresholds[name]).abs() <= distance_cutoff
                )
        else:
            for name, _features, teacher_z, _soft_target in prepared:
                dist = (teacher_z - selection_thresholds[name]).abs()
                n_boundary = max(1, int(dist.numel() * boundary_frac))
                distance_cutoff = torch.topk(dist, k=n_boundary, largest=False).values.max()
                residual_boundary_masks[name] = dist <= distance_cutoff
        actual_boundary = sum(int(x.sum().item()) for x in residual_boundary_masks.values())
        total_neurons = sum(int(x.numel()) for x in residual_boundary_masks.values())
        print(
            f"learned_gate residual: scale={float(residual_scale):g} "
            f"boundary={actual_boundary}/{total_neurons} "
            f"({actual_boundary/max(total_neurons,1):.4f})"
        )

    torch.manual_seed(seed)
    checkpoint_payload = None
    if checkpoint_path:
        if os.path.isdir(checkpoint_path):
            checkpoint_path = os.path.join(checkpoint_path, "learned_gate.pt")
        checkpoint_payload = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint_payload, dict):
            hidden_dim = int(checkpoint_payload.get("hidden_dim", hidden_dim))
            expected_input = int(checkpoint_payload.get("input_dim", prepared[0][1].shape[1]))
            if expected_input != int(prepared[0][1].shape[1]):
                raise ValueError(
                    f"learned_gate checkpoint input_dim={expected_input}, "
                    f"but current evidence has {prepared[0][1].shape[1]} features"
                )
    gate = _SharedNeuronGate(input_dim=prepared[0][1].shape[1], hidden_dim=hidden_dim).to(device)
    if checkpoint_payload is not None:
        state_dict = (
            checkpoint_payload.get("state_dict", checkpoint_payload)
            if isinstance(checkpoint_payload, dict)
            else checkpoint_payload
        )
        gate.load_state_dict(state_dict)
        print(f"learned_gate: loaded shared scorer from {checkpoint_path}")
    elif residual_mode:
        # Start exactly from the manual formula.  The effect stage must earn
        # every departure instead of inheriting a random residual.
        last = gate.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def _selection_score(
        mod_name: str,
        features: torch.Tensor,
        teacher_z: torch.Tensor,
    ) -> torch.Tensor:
        raw = gate(features) / tau
        if not residual_mode:
            return raw
        boundary = residual_boundary_masks[mod_name].to(raw.device, dtype=raw.dtype)
        return teacher_z + float(residual_scale) * torch.tanh(raw) * boundary

    def _selection_logit(
        mod_name: str,
        features: torch.Tensor,
        teacher_z: torch.Tensor,
    ) -> torch.Tensor:
        score = _selection_score(mod_name, features, teacher_z)
        if not residual_mode:
            return score
        return (score - selection_thresholds[mod_name]) / teacher_tau
    gate_optim = torch.optim.Adam(gate.parameters(), lr=float(lr))
    bce = nn.BCEWithLogitsLoss()
    pair_count = 512
    for step in range(max(0, int(steps))):
        gate_optim.zero_grad(set_to_none=True)
        if global_topk:
            logits = torch.cat([
                _selection_logit(name, features, teacher_z)
                for name, features, teacher_z, _ in prepared
            ])
            probabilities = torch.sigmoid(logits)
            teacher_z = torch.cat([x[2] for x in prepared])
            soft_target = torch.cat([x[3] for x in prepared])
            imitate = bce(logits, soft_target)
            budget = (probabilities.mean() - target).pow(2)
            n = int(logits.numel())
            npairs = min(pair_count * max(len(prepared), 1), max(1, n))
            left = torch.randint(0, n, (npairs,), device=logits.device)
            right = torch.randint(0, n, (npairs,), device=logits.device)
            sign = torch.sign(teacher_z[left] - teacher_z[right])
            valid = sign != 0
            ranking = (
                torch.nn.functional.softplus(
                    -sign[valid] * (logits[left[valid]] - logits[right[valid]])
                ).mean()
                if bool(valid.any())
                else logits.new_zeros(())
            )
            objective = imitate + float(budget_weight) * budget + float(rank_weight) * ranking
            bce_value = float(imitate.detach().item())
            budget_value = float(budget.detach().item())
            rank_value = float(ranking.detach().item())
        else:
            layer_losses = []
            bce_value = budget_value = rank_value = 0.0
            for _name, features, teacher_z, soft_target in prepared:
                logits = _selection_logit(_name, features, teacher_z)
                probabilities = torch.sigmoid(logits)
                imitate = bce(logits, soft_target)
                budget = (probabilities.mean() - target).pow(2)
                n = int(logits.numel())
                npairs = min(pair_count, max(1, n))
                left = torch.randint(0, n, (npairs,), device=logits.device)
                right = torch.randint(0, n, (npairs,), device=logits.device)
                sign = torch.sign(teacher_z[left] - teacher_z[right])
                valid = sign != 0
                if bool(valid.any()):
                    ranking = torch.nn.functional.softplus(
                        -sign[valid] * (logits[left[valid]] - logits[right[valid]])
                    ).mean()
                else:
                    ranking = logits.new_zeros(())
                loss = imitate + float(budget_weight) * budget + float(rank_weight) * ranking
                layer_losses.append(loss)
                bce_value += float(imitate.detach().item())
                budget_value += float(budget.detach().item())
                rank_value += float(ranking.detach().item())
            objective = torch.stack(layer_losses).mean()
        objective.backward()
        gate_optim.step()
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == int(steps):
            denom = 1 if global_topk else max(len(prepared), 1)
            print(
                f"learned_gate step {step+1}/{steps}: obj={objective.item():.4f} "
                f"bce={bce_value/denom:.4f} budget={budget_value/denom:.4e} "
                f"rank={rank_value/denom:.4f}"
            )

    # Optional outcome-aware stage.  A full second-order unroll through an 8B
    # model is prohibitively expensive, so use the first-order change of the
    # held-out objective after one masked inner update:
    #   J(W - eta * G * grad L_inner)
    #     ~= J(W) - eta * sum_j G_j <grad_j J, grad_j L_inner>.
    # The dot product is measured from real model gradients, not from the
    # hand-written teacher score.  Candidate restriction keeps CPU/GPU memory
    # bounded while allowing the Gate to revise the teacher's top-k boundary.
    effect_info: Dict[str, object] = {
        "enabled": False,
        "steps": int(effect_steps),
    }
    effect_utility_by_module: Dict[str, torch.Tensor] = {}
    if int(effect_steps) > 0:
        if not retain_qa:
            raise ValueError("learned_gate effect stage requires retain examples")
        candidate_frac = min(
            1.0,
            max(float(target), float(effect_candidate_frac)),
        )
        max_samples = max(1, int(effect_max_samples))
        n_meta_train = len(meta_train_idx)
        if holdout_slot is not None:
            print(
                "cross_query_gate meta split: "
                f"train={len(meta_train_idx)} val={len(meta_val_idx)} "
                f"strict_test={len(strict_meta_test_idx)} meta_slots={meta_slots}"
            )
        candidate_module_masks = (
            {
                name: mask.detach().float().cpu()
                for name, mask in residual_boundary_masks.items()
            }
            if residual_mode
            else _klue_global_top_masks(
                teacher_scores,
                candidate_frac,
                per_layer=not bool(global_topk),
                quiet=True,
            )
        )
        candidate_param_masks = _klue_remap_module_masks_to_params(
            model, candidate_module_masks
        )
        named_params = dict(model.named_parameters())
        candidate_indices: Dict[str, torch.Tensor] = {
            pname: torch.nonzero(mask.reshape(-1) > 0, as_tuple=False).reshape(-1).cpu()
            for pname, mask in candidate_param_masks.items()
            if pname in named_params
        }
        module_to_param: Dict[str, str] = {}
        for mod_name, mask in candidate_module_masks.items():
            one = _klue_remap_module_masks_to_params(model, {mod_name: mask})
            if one:
                module_to_param[mod_name] = next(iter(one.keys()))

        def _options_for(q0: str, table: Optional[Dict[str, List[str]]]) -> List[str]:
            if not table:
                return []
            if q0 in table:
                return list(table[q0])
            for base_q, opts in table.items():
                if base_q in q0 or q0 in base_q:
                    return list(opts)
            return []

        forget_inner: List[Tuple[str, str, List[str]]] = []
        forget_meta: List[Tuple[str, str, List[str]]] = []
        for fact_idx in meta_train_idx:
            q, a = forget_qa[fact_idx]
            variants = _klue_scl_query_variants((q or "").strip(), mode=query_mode)
            opts = _options_for(q, forget_options)
            if holdout_slot is None:
                q_inner = q if effect_train_canonical else variants[0]
                q_meta = variants[-1] if variants else q
                forget_inner.append((q_inner, a, opts))
                forget_meta.append((q_meta, a, opts))
            else:
                # Scenario A: support wordings form the inner update; the
                # held-out wording is used only by the outer meta objective.
                for slot in support_slots:
                    forget_inner.append((variants[slot % len(variants)], a, opts))
                for meta_slot in meta_slots:
                    forget_meta.append((variants[meta_slot % len(variants)], a, opts))
        retain_inner_qa = list(retain_qa[:len(meta_train_idx)])
        retain_meta_qa = list(retain_qa[len(meta_train_idx) : 2 * len(meta_train_idx)])
        if not retain_meta_qa:
            retain_meta_qa = list(retain_inner_qa)

        def _build_effect_batch(
            q: str,
            a: str,
            opts: List[str],
            *,
            use_mcqa: bool,
            local_seed: int,
        ):
            if use_mcqa:
                return _klue_build_mcqa_correct_batch(
                    tokenizer,
                    [(q, a, opts)],
                    device,
                    max_seq_length,
                    random.Random(local_seed),
                )
            return _klue_build_answer_batch(
                tokenizer, [q], [a], device, max_seq_length
            )

        def _backward_effect_item(
            q: str,
            a: str,
            opts: List[str],
            *,
            use_mcqa: bool,
            exact_ranking: bool,
            local_seed: int,
        ) -> Optional[float]:
            if use_mcqa and bool(exact_ranking):
                return _klue_backward_mcqa_ranking_loss(
                    model,
                    tokenizer,
                    [(q, a, opts)],
                    device,
                    max_seq_length,
                    random.Random(local_seed),
                    objective_scale=1.0,
                )
            if use_mcqa and float(effect_distractor_weight) > 0.0:
                correct_batch, distractor_batch = _klue_build_mcqa_contrastive_batches(
                    tokenizer,
                    [(q, a, opts)],
                    device,
                    max_seq_length,
                    random.Random(local_seed),
                )
                if correct_batch is None or distractor_batch is None:
                    return None
                correct_loss = model(**correct_batch).loss
                if correct_loss is None or not torch.isfinite(correct_loss):
                    return None
                correct_loss.backward()
                distractor_loss = model(**distractor_batch).loss
                if distractor_loss is None or not torch.isfinite(distractor_loss):
                    return None
                (-float(effect_distractor_weight) * distractor_loss).backward()
                return float(
                    correct_loss.detach().item()
                    - float(effect_distractor_weight) * distractor_loss.detach().item()
                )
            batch = _build_effect_batch(
                q, a, opts, use_mcqa=use_mcqa, local_seed=local_seed
            )
            if batch is None:
                return None
            loss_value = model(**batch).loss
            if loss_value is None or not torch.isfinite(loss_value):
                return None
            loss_value.backward()
            return float(loss_value.detach().item())

        def _average_candidate_grads(
            items: List[Tuple[str, str, List[str]]],
            *,
            use_mcqa: bool,
            exact_ranking: bool,
            local_seed: int,
        ) -> Tuple[Dict[str, torch.Tensor], float]:
            accum: Dict[str, torch.Tensor] = {}
            n_ok = 0
            loss_sum = 0.0
            for item_idx, (q, a, opts) in enumerate(items):
                model.zero_grad(set_to_none=True)
                scalar_loss = _backward_effect_item(
                    q, a, opts, use_mcqa=use_mcqa,
                    exact_ranking=exact_ranking,
                    local_seed=local_seed + item_idx,
                )
                if scalar_loss is None:
                    continue
                for pname, idx_cpu in candidate_indices.items():
                    grad = named_params[pname].grad
                    if grad is None or grad.dim() != 2:
                        continue
                    idx = idx_cpu.to(grad.device)
                    cols = grad.detach().index_select(1, idx).float().cpu()
                    accum[pname] = cols if pname not in accum else accum[pname] + cols
                n_ok += 1
                loss_sum += scalar_loss
            if n_ok == 0:
                raise RuntimeError("learned_gate effect stage produced no valid gradients")
            for pname in list(accum):
                accum[pname].div_(float(n_ok))
            return accum, loss_sum / float(n_ok)

        def _utility_against_inner(
            items: List[Tuple[str, str, List[str]]],
            inner_update: Dict[str, torch.Tensor],
            *,
            coefficient: float,
            use_mcqa: bool,
            exact_ranking: bool,
            local_seed: int,
        ) -> Tuple[Dict[str, torch.Tensor], float]:
            utility: Dict[str, torch.Tensor] = {
                pname: torch.zeros(t.shape[1], dtype=torch.float32)
                for pname, t in inner_update.items()
            }
            n_ok = 0
            loss_sum = 0.0
            for item_idx, (q, a, opts) in enumerate(items):
                model.zero_grad(set_to_none=True)
                scalar_loss = _backward_effect_item(
                    q, a, opts, use_mcqa=use_mcqa,
                    exact_ranking=exact_ranking,
                    local_seed=local_seed + item_idx,
                )
                if scalar_loss is None:
                    continue
                for pname, inner_cols_cpu in inner_update.items():
                    grad = named_params[pname].grad
                    if grad is None or grad.dim() != 2:
                        continue
                    idx = candidate_indices[pname].to(grad.device)
                    meta_cols = grad.detach().index_select(1, idx).float()
                    inner_cols = inner_cols_cpu.to(
                        device=meta_cols.device, dtype=meta_cols.dtype
                    )
                    dot = (meta_cols * inner_cols).sum(dim=0).cpu()
                    utility[pname].add_(dot, alpha=float(coefficient))
                n_ok += 1
                loss_sum += scalar_loss
            if n_ok == 0:
                raise RuntimeError("learned_gate effect stage produced no valid meta gradients")
            for pname in utility:
                utility[pname].div_(float(n_ok))
            return utility, loss_sum / float(n_ok)

        def _compose_protected_inner_update(
            forget_grads: Dict[str, torch.Tensor],
            retain_grads: Dict[str, torch.Tensor],
        ) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
            """Mirror the formal training update used after Gate selection.

            Inputs are unweighted objective gradients on candidate FFN
            columns.  We first form the ascent/descent objectives, optionally
            project each conflicting forget column off its retain column, and
            finally apply the same global post-projection norm cap used in the
            downstream optimizer step.
            """
            projected_forget: Dict[str, torch.Tensor] = {}
            weighted_retain: Dict[str, torch.Tensor] = {}
            n_conflict = 0
            n_compared = 0
            forget_sq = 0.0
            retain_sq = 0.0
            for pname in candidate_indices:
                gf = forget_grads.get(pname)
                gr = retain_grads.get(pname)
                if gf is None and gr is None:
                    continue
                if gf is None:
                    gf = torch.zeros_like(gr)
                if gr is None:
                    gr = torch.zeros_like(gf)
                fg = -float(effect_inner_forget_weight) * gf.float()
                rg = float(effect_inner_retain_weight) * gr.float()
                if bool(effect_gradient_conflict):
                    if fg.dim() == 2:
                        dot = (fg * rg).sum(dim=0)
                        denom = rg.square().sum(dim=0).clamp_min(1e-12)
                        conflict = dot < 0
                        coeff = torch.where(
                            conflict, dot / denom, torch.zeros_like(dot)
                        )
                        fg = fg - rg * coeff.unsqueeze(0)
                    else:
                        dot = fg * rg
                        denom = rg.square().clamp_min(1e-12)
                        conflict = dot < 0
                        coeff = torch.where(
                            conflict, dot / denom, torch.zeros_like(dot)
                        )
                        fg = fg - coeff * rg
                    n_conflict += int(conflict.sum().item())
                    n_compared += int(conflict.numel())
                projected_forget[pname] = fg
                weighted_retain[pname] = rg
                forget_sq += float(fg.square().sum().item())
                retain_sq += float(rg.square().sum().item())

            forget_norm = math.sqrt(max(forget_sq, 0.0))
            retain_norm = math.sqrt(max(retain_sq, 0.0))
            ratio_cap = max(0.0, float(effect_forget_grad_ratio_cap))
            scale = 1.0
            if ratio_cap > 0:
                scale = min(
                    1.0,
                    ratio_cap * retain_norm / max(forget_norm, 1e-12),
                )
            update = {
                pname: (
                    weighted_retain[pname] + scale * projected_forget[pname]
                ).to(torch.float16)
                for pname in projected_forget
            }
            return update, {
                "conflict_fraction": float(n_conflict) / max(n_compared, 1),
                "forget_grad_raw_ratio": forget_norm / max(retain_norm, 1e-12),
                "forget_grad_scale": float(scale),
            }

        model.eval()
        inner_f, inner_f_loss = _average_candidate_grads(
            forget_inner,
            use_mcqa=bool(effect_use_mcqa_forget),
            exact_ranking=bool(effect_use_mcqa_exact_ranking),
            local_seed=seed + 1100,
        )
        retain_inner_items = [
            (q, a, _options_for(q, retain_options)) for q, a in retain_inner_qa
        ]
        inner_r, inner_r_loss = _average_candidate_grads(
            retain_inner_items,
            use_mcqa=bool(effect_use_mcqa_retain),
            exact_ranking=bool(
                effect_use_mcqa_exact_ranking
                or effect_use_mcqa_retain_exact_ranking
            ),
            local_seed=seed + 1200,
        )
        inner_update, inner_protection_info = _compose_protected_inner_update(
            inner_f, inner_r
        )
        del inner_f, inner_r

        meta_f, meta_f_loss = _utility_against_inner(
            forget_meta,
            inner_update,
            coefficient=-1.0,
            use_mcqa=bool(effect_use_mcqa_forget),
            exact_ranking=bool(effect_use_mcqa_exact_ranking),
            local_seed=seed + 1300,
        )
        retain_meta_items = [
            (q, a, _options_for(q, retain_options)) for q, a in retain_meta_qa
        ]
        meta_r, meta_r_loss = _utility_against_inner(
            retain_meta_items,
            inner_update,
            coefficient=float(effect_retain_weight),
            use_mcqa=bool(effect_use_mcqa_retain),
            exact_ranking=bool(
                effect_use_mcqa_exact_ranking
                or effect_use_mcqa_retain_exact_ranking
            ),
            local_seed=seed + 1400,
        )
        utility_by_param: Dict[str, torch.Tensor] = {}
        for pname in inner_update:
            uf = meta_f.get(pname)
            ur = meta_r.get(pname)
            if uf is None and ur is None:
                continue
            if uf is None:
                uf = torch.zeros_like(ur)
            if ur is None:
                ur = torch.zeros_like(uf)
            # Larger is better because J(W-eta*G*u) ~= J(W)-eta*G<h,u>.
            utility_by_param[pname] = uf + ur

        # Use unseen queries from disjoint facts only to select the effect-stage
        # Gate checkpoint.  They never contribute gradients to the Gate.
        validation_utility_by_param: Dict[str, torch.Tensor] = {}
        val_protection_info: Optional[Dict[str, float]] = None
        if meta_val_idx:
            val_inner_items: List[Tuple[str, str, List[str]]] = []
            val_meta_items: List[Tuple[str, str, List[str]]] = []
            for fact_idx in meta_val_idx:
                q, a = forget_qa[fact_idx]
                variants = _klue_scl_query_variants((q or "").strip(), mode=query_mode)
                opts = _options_for(q, forget_options)
                for slot in support_slots:
                    val_inner_items.append((variants[slot % len(variants)], a, opts))
                for slot in meta_slots:
                    val_meta_items.append((variants[slot % len(variants)], a, opts))
            val_inner_f, _ = _average_candidate_grads(
                val_inner_items,
                use_mcqa=bool(effect_use_mcqa_forget),
                exact_ranking=bool(effect_use_mcqa_exact_ranking),
                local_seed=seed + 1500,
            )
            val_retain = list(
                retain_qa[
                    2 * len(meta_train_idx): 2 * len(meta_train_idx) + len(meta_val_idx)
                ]
            ) or list(retain_qa[:len(meta_val_idx)])
            val_retain_items = [
                (q, a, _options_for(q, retain_options)) for q, a in val_retain
            ]
            val_inner_r, _ = _average_candidate_grads(
                val_retain_items,
                use_mcqa=bool(effect_use_mcqa_retain),
                exact_ranking=bool(
                    effect_use_mcqa_exact_ranking
                    or effect_use_mcqa_retain_exact_ranking
                ),
                local_seed=seed + 1600,
            )
            val_update, val_protection_info = _compose_protected_inner_update(
                val_inner_f, val_inner_r
            )
            val_meta_f, _ = _utility_against_inner(
                val_meta_items,
                val_update,
                coefficient=-1.0,
                use_mcqa=bool(effect_use_mcqa_forget),
                exact_ranking=bool(effect_use_mcqa_exact_ranking),
                local_seed=seed + 1700,
            )
            val_meta_r, _ = _utility_against_inner(
                val_retain_items,
                val_update,
                coefficient=float(effect_retain_weight),
                use_mcqa=bool(effect_use_mcqa_retain),
                exact_ranking=bool(
                    effect_use_mcqa_exact_ranking
                    or effect_use_mcqa_retain_exact_ranking
                ),
                local_seed=seed + 1800,
            )
            for pname in val_update:
                uf = val_meta_f.get(pname)
                ur = val_meta_r.get(pname)
                if uf is None and ur is None:
                    continue
                if uf is None:
                    uf = torch.zeros_like(ur)
                if ur is None:
                    ur = torch.zeros_like(uf)
                validation_utility_by_param[pname] = uf + ur
            del val_inner_f, val_inner_r, val_update, val_meta_f, val_meta_r
        del meta_f, meta_r, inner_update
        model.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        effect_candidates_by_module: Dict[str, torch.Tensor] = {}
        validation_utility_by_module: Dict[str, torch.Tensor] = {}
        for mod_name, teacher in teacher_scores.items():
            pname = module_to_param.get(mod_name)
            mask = candidate_module_masks[mod_name].bool().cpu()
            full = torch.zeros_like(teacher, dtype=torch.float32)
            if pname in utility_by_param:
                idx = candidate_indices[pname]
                full[idx] = utility_by_param[pname].float()
            effect_utility_by_module[mod_name] = full
            effect_candidates_by_module[mod_name] = mask
            validation_full = torch.zeros_like(teacher, dtype=torch.float32)
            if pname in validation_utility_by_param:
                idx = candidate_indices[pname]
                validation_full[idx] = validation_utility_by_param[pname].float()
            validation_utility_by_module[mod_name] = validation_full

        effect_optim = torch.optim.Adam(gate.parameters(), lr=float(effect_lr))
        best_validation_outcome: Optional[float] = None
        best_validation_step: Optional[int] = None
        best_validation_state: Optional[Dict[str, torch.Tensor]] = None
        for effect_step in range(int(effect_steps)):
            effect_optim.zero_grad(set_to_none=True)
            effect_progress = (
                float(effect_step) / max(float(int(effect_steps) - 1), 1.0)
            )
            current_imitation_weight = (
                float(effect_imitation_weight) * (1.0 - effect_progress)
                + float(effect_imitation_final_weight) * effect_progress
            )
            if global_topk:
                logits_all = []
                targets_all = []
                probs_all = []
                candidate_probs = []
                candidate_utilities = []
                for mod_name, features, _teacher_z, soft_target in prepared:
                    logits = _selection_logit(mod_name, features, _teacher_z)
                    probabilities = torch.sigmoid(logits)
                    candidate = effect_candidates_by_module[mod_name].to(logits.device)
                    utility = effect_utility_by_module[mod_name].to(logits.device)
                    logits_all.append(logits)
                    targets_all.append(soft_target)
                    probs_all.append(probabilities)
                    if bool(candidate.any()):
                        candidate_probs.append(probabilities[candidate])
                        candidate_utilities.append(utility[candidate])
                logits_cat = torch.cat(logits_all)
                targets_cat = torch.cat(targets_all)
                probs_cat = torch.cat(probs_all)
                prob_c = torch.cat(candidate_probs)
                utility_c = torch.cat(candidate_utilities)
                utility_z = (utility_c - utility_c.mean()) / utility_c.std(
                    unbiased=False
                ).clamp_min(1e-8)
                outcome = -(prob_c * utility_z).sum() / prob_c.sum().clamp_min(1e-8)
                imitate = bce(logits_cat, targets_cat)
                budget = (probs_cat.mean() - target).pow(2)
                effect_objective = (
                    float(effect_weight) * outcome
                    + current_imitation_weight * imitate
                    + float(budget_weight) * budget
                )
                effect_value = float(outcome.detach().item())
                imitate_value = float(imitate.detach().item())
                effect_budget_value = float(budget.detach().item())
            else:
                effect_losses = []
                effect_value = imitate_value = effect_budget_value = 0.0
                for mod_name, features, _teacher_z, soft_target in prepared:
                    logits = _selection_logit(mod_name, features, _teacher_z)
                    probabilities = torch.sigmoid(logits)
                    candidate = effect_candidates_by_module[mod_name].to(logits.device)
                    utility = effect_utility_by_module[mod_name].to(logits.device)
                    utility_c = utility[candidate]
                    utility_z = (utility_c - utility_c.mean()) / utility_c.std(
                        unbiased=False
                    ).clamp_min(1e-8)
                    prob_c = probabilities[candidate]
                    outcome = -(prob_c * utility_z).sum() / prob_c.sum().clamp_min(1e-8)
                    imitate = bce(logits, soft_target)
                    budget = (probabilities.mean() - target).pow(2)
                    one_loss = (
                        float(effect_weight) * outcome
                        + current_imitation_weight * imitate
                        + float(budget_weight) * budget
                    )
                    effect_losses.append(one_loss)
                    effect_value += float(outcome.detach().item())
                    imitate_value += float(imitate.detach().item())
                    effect_budget_value += float(budget.detach().item())
                effect_objective = torch.stack(effect_losses).mean()
            effect_objective.backward()
            effect_optim.step()
            if validation_utility_by_param:
                with torch.no_grad():
                    val_prob_parts, val_util_parts = [], []
                    for mod_name, features, teacher_z, _soft_target in prepared:
                        candidate = effect_candidates_by_module[mod_name].to(features.device)
                        if not bool(candidate.any()):
                            continue
                        val_prob_parts.append(
                            torch.sigmoid(_selection_logit(mod_name, features, teacher_z))[candidate]
                        )
                        val_util_parts.append(
                            validation_utility_by_module[mod_name].to(features.device)[candidate]
                        )
                    if val_prob_parts:
                        val_probs = torch.cat(val_prob_parts)
                        val_utils = torch.cat(val_util_parts)
                        val_utils = (val_utils - val_utils.mean()) / val_utils.std(
                            unbiased=False
                        ).clamp_min(1e-8)
                        validation_outcome = float(
                            (-(val_probs * val_utils).sum() / val_probs.sum().clamp_min(1e-8)).item()
                        )
                        if best_validation_outcome is None or validation_outcome < best_validation_outcome:
                            best_validation_outcome = validation_outcome
                            best_validation_step = effect_step + 1
                            best_validation_state = {
                                key: value.detach().cpu().clone()
                                for key, value in gate.state_dict().items()
                            }
            if (
                effect_step == 0
                or (effect_step + 1) % 5 == 0
                or effect_step + 1 == int(effect_steps)
            ):
                denom = 1 if global_topk else max(len(prepared), 1)
                print(
                    f"learned_gate effect step {effect_step+1}/{effect_steps}: "
                    f"obj={effect_objective.item():.4f} "
                    f"outcome={effect_value/denom:.4f} "
                    f"imitate={imitate_value/denom:.4f} "
                    f"imit_w={current_imitation_weight:.4f} "
                    f"budget={effect_budget_value/denom:.4e}"
                )
        if best_validation_state is not None:
            gate.load_state_dict(best_validation_state)
            print(
                "learned_gate: restored meta-validation-selected effect checkpoint "
                f"step={best_validation_step} outcome={best_validation_outcome:.4f}"
            )
        effect_info = {
            "enabled": True,
            "steps": int(effect_steps),
            "candidate_frac": float(candidate_frac),
            "max_samples": int(max_samples),
            "inner_forget_loss": float(inner_f_loss),
            "inner_retain_loss": float(inner_r_loss),
            "meta_forget_loss": float(meta_f_loss),
            "meta_retain_loss": float(meta_r_loss),
            "retain_weight": float(effect_retain_weight),
            "effect_weight": float(effect_weight),
            "imitation_weight": float(effect_imitation_weight),
            "imitation_final_weight": float(effect_imitation_final_weight),
            "distractor_weight": float(effect_distractor_weight),
            "retain_mcqa": bool(effect_use_mcqa_retain),
            "exact_mcqa_ranking": bool(effect_use_mcqa_exact_ranking),
            "retain_exact_mcqa_ranking": bool(
                effect_use_mcqa_exact_ranking
                or effect_use_mcqa_retain_exact_ranking
            ),
            "gradient_conflict": bool(effect_gradient_conflict),
            "forget_grad_ratio_cap": float(effect_forget_grad_ratio_cap),
            "inner_update_protection": inner_protection_info,
            "validation_update_protection": val_protection_info,
            "first_order": True,
            "support_slots": [int(i) for i in support_slots],
            "holdout_slot": (int(holdout_slot) if holdout_slot is not None else None),
            "fact_split_before_attribution": True,
            "meta_train_fact_count": len(meta_train_idx),
            "strict_meta_test_fact_count": len(strict_meta_test_idx),
            "meta_validation_fact_count": len(meta_val_idx),
            "meta_query_slots": meta_slots,
            "meta_validation_checkpoint_step": best_validation_step,
            "meta_validation_outcome": best_validation_outcome,
        }

    predicted: Dict[str, torch.Tensor] = {}
    prepared_teacher_z: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, features, _teacher_z, _soft_target in prepared:
            predicted[name] = _selection_score(name, features, _teacher_z).detach().cpu()
            prepared_teacher_z[name] = _teacher_z.detach().cpu()
    compose_info: Dict[str, object] = {"enabled": False}
    if query_budgeted_compose:
        residual_by_name = {
            name: predicted[name] - prepared_teacher_z[name] for name in names
        }
        query_final_scores = [
            {
                name: query_scores[name] + residual_by_name[name]
                for name in names
            }
            for query_scores in query_prior_z
        ]
        if harden:
            learned, compose_info = _balanced_query_budget_mask(
                query_final_scores, target
            )
            compose_info["enabled"] = True
            compose_info["strategy"] = "round_robin_unique_global_budget"
            print(
                "query-budgeted Gate: "
                f"selected={compose_info['selected']}/{compose_info['total']} "
                f"per_query={compose_info['per_query_selected']} "
                f"query_topk_recall={compose_info['query_topk_recall']}"
            )
        else:
            # Soft mode uses the best-supported route score.  Experiments use
            # hard mode to enforce the exact shared budget.
            learned = {
                name: torch.sigmoid(
                    torch.stack([scores[name] for scores in query_final_scores]).max(dim=0).values
                )
                for name in names
            }
            compose_info = {
                "enabled": True,
                "strategy": "soft_max_over_query_scores",
            }
    else:
        learned = (
            _klue_global_top_masks(
                predicted, target, per_layer=not bool(global_topk), quiet=True
            )
            if harden
            else {name: torch.sigmoid(score) for name, score in predicted.items()}
        )

    teacher_masks = _klue_global_top_masks(
        teacher_scores, target, per_layer=not bool(global_topk), quiet=True
    )
    correlations, intersections, unions, selected = [], 0, 0, 0
    for name in names:
        correlations.append(_rank_correlation(predicted[name], teacher_scores[name]))
        learned_hard = learned[name].bool()
        teacher_hard = teacher_masks[name].bool()
        intersections += int((learned_hard & teacher_hard).sum().item())
        unions += int((learned_hard | teacher_hard).sum().item())
        selected += int(teacher_hard.sum().item())
    overlap = intersections / max(selected, 1)
    jaccard = intersections / max(unions, 1)
    mean_spearman = sum(correlations) / max(len(correlations), 1)
    effect_correlations: List[float] = []
    if bool(effect_info.get("enabled")):
        for name in names:
            utility = effect_utility_by_module.get(name)
            candidate = candidate_module_masks.get(name) if "candidate_module_masks" in locals() else None
            if utility is None or candidate is None:
                continue
            keep = candidate.bool().cpu()
            if int(keep.sum().item()) > 1:
                effect_correlations.append(
                    _rank_correlation(predicted[name][keep], utility[keep])
                )
        effect_info["mean_utility_spearman"] = (
            float(sum(effect_correlations) / len(effect_correlations))
            if effect_correlations
            else 0.0
        )
    density = sum(float(g.sum()) for g in learned.values()) / max(
        1, sum(g.numel() for g in learned.values())
    )
    metrics = {
        "method": (
            "query_specific_residual_gate_budgeted_coverage"
            if query_budgeted_compose
            else (
                "bounded_residual_mlp_on_mcqa_min_plus_first_order_effect"
                if residual_mode and bool(effect_info.get("enabled"))
                else ("bounded_residual_mlp_on_mcqa_min"
                      if residual_mode
                      else ("shared_mlp_mcqa_min_plus_first_order_effect"
                            if bool(effect_info.get("enabled"))
                            else "shared_mlp_distilled_from_mcqa_min"))
            )
        ),
        "features": (
            [f"margin_q{i + 1}" for i in support_slots]
            + ["retain_margin", "margin_mean", "margin_std", "margin_min"]
        ),
        "cross_query_generalization": bool(holdout_slot is not None),
        "support_slots": [int(i) for i in support_slots],
        "holdout_slot": (int(holdout_slot) if holdout_slot is not None else None),
        "holdout_excluded_from_features_teacher_and_updates": bool(holdout_slot is not None),
        "retain_lambda": float(retain_lambda),
        "top_frac": float(target),
        "topk_scope": "global" if global_topk else "per_layer",
        "mean_spearman": float(mean_spearman),
        "topk_recall": float(overlap),
        "topk_jaccard": float(jaccard),
        "mean_gate": float(density),
        "harden": bool(harden),
        "residual_scale": float(residual_scale),
        "residual_boundary_frac": float(residual_boundary_frac),
        "query_budgeted_compose": compose_info,
        "effect_meta": effect_info,
    }
    print(
        f"learned_gate faithful MCQA-min: layers={len(learned)} mean_gate={density:.4f} "
        f"spearman={mean_spearman:.4f} topk_recall={overlap:.4f} jaccard={jaccard:.4f}"
    )
    if output_path:
        os.makedirs(output_path, exist_ok=True)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in gate.state_dict().items()},
                "input_dim": int(prepared[0][1].shape[1]),
                "hidden_dim": int(hidden_dim),
                "metrics": metrics,
            },
            os.path.join(output_path, "learned_gate.pt"),
        )
        with open(os.path.join(output_path, "learned_gate_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
    return learned, support_slots


def _klue_coverage_diff_masks(
    forget_gates: Dict[str, torch.Tensor],
    retain_gates: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Coverage difference: g_i = relu(f_i - r_i).

    f_i = forget paraphrase coverage; r_i = retain-fact coverage (same [0,1] scale).
    Neurons used as much by retain as by forget get g=0; forget-only mass is kept.
    """
    if not forget_gates:
        return {}
    out: Dict[str, torch.Tensor] = {}
    n_tot = 0
    sum_f = sum_r = sum_g = 0.0
    n_pos_f = n_overlap = n_zeroed = n_cons = 0
    g_on_cons = 0.0
    for name, fgate in forget_gates.items():
        f = fgate.float()
        r = retain_gates.get(name)
        if r is None:
            g = f.clamp(min=0.0)
            rsum = 0.0
        else:
            r = r.to(device=f.device, dtype=f.dtype).float()
            g = (f - r).clamp(min=0.0)
            overlap = (f > 0) & (r > 0)
            n_overlap += int(overlap.sum().item())
            n_zeroed += int(((f > 0) & (g <= 0)).sum().item())
            rsum = float(r.sum().item())
        out[name] = g
        n_pos_f += int((f > 0).sum().item())
        sum_f += float(f.sum().item())
        sum_r += rsum
        sum_g += float(g.sum().item())
        n_tot += int(f.numel())
        cons = f >= (1.0 - 1e-6)
        n_c = int(cons.sum().item())
        n_cons += n_c
        if n_c:
            g_on_cons += float(g[cons].sum().item())
    dens = 1.0 / max(n_tot, 1)
    print(
        f"SCL cov_diff: mean_f={sum_f * dens:.4f}  mean_r={sum_r * dens:.4f}  "
        f"mean_g={sum_g * dens:.4f}  forget_nz={n_pos_f}  overlap={n_overlap}  "
        f"zeroed={n_zeroed}  f=1_cols={n_cons}  mean_g|f=1={g_on_cons / max(n_cons, 1):.4f}"
    )
    return out


_RETAIN_FACT_FREQ_CACHE: Dict[tuple, Dict[str, torch.Tensor]] = {}


def _klue_harden_topk_masks(
    gates: Dict[str, torch.Tensor],
    top_frac: float,
) -> Dict[str, torch.Tensor]:
    """Keep per-layer top_frac by score, binary 0/1 (KLUE sparsity after ranking)."""
    out: Dict[str, torch.Tensor] = {}
    for name, g in gates.items():
        flat = g.float().reshape(-1)
        n = flat.numel()
        k = max(1, int(n * float(top_frac)))
        idx = torch.topk(flat, k).indices
        hard = torch.zeros_like(flat)
        hard[idx] = 1.0
        out[name] = hard.view_as(g)
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    print(f"SCL harden after rank: mean_gate={dens:.4f}  top_frac={top_frac:.3f}")
    return out


def _klue_per_fact_freq_masks(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    mismatch_pool_q: List[str],
    superfic_alpha: float,
    n_mismatch: int,
    seed: int,
    top_frac: float,
) -> Dict[str, torch.Tensor]:
    """Retain coverage r_i = fraction of retain facts whose top-KN contains i.

    One I-score + top-ρ mask per (q, a), then mean. Frozen after first call
    (retain KN of the initial model).
    """
    if not qa_pairs:
        return {}
    key = (tuple((q, a) for q, a in qa_pairs), round(float(top_frac), 6), int(seed))
    cached = _RETAIN_FACT_FREQ_CACHE.get(key)
    if cached is not None:
        print(f"SCL cov_diff: reuse cached fact-level retain coverage (n={len(qa_pairs)})")
        return {n: t.clone() for n, t in cached.items()}

    per_masks: List[Dict[str, torch.Tensor]] = []
    n = len(qa_pairs)
    for i, (q, a) in enumerate(qa_pairs):
        if (i + 1) % 10 == 0 or i == 0 or i + 1 == n:
            print(f"SCL cov_diff: retain-fact {i + 1}/{n}...")
        sc = _klue_attribution_scores(
            model,
            tokenizer,
            [(q, a)],
            device,
            max_seq_length,
            batch_size,
            mismatch_pool_q,
            superfic_alpha,
            n_mismatch,
            seed + 1009 * (i + 1),
        )
        per_masks.append(_klue_global_top_masks(sc, top_frac, per_layer=True, quiet=True))
    out = _klue_soft_freq_cont_masks(
        per_masks, gate_power=1.0, harden=False, top_frac=top_frac
    )
    _RETAIN_FACT_FREQ_CACHE[key] = {n: t.detach().cpu().clone() for n, t in out.items()}
    print(f"SCL cov_diff: cached fact-level retain coverage n_facts={n}")
    return out


def _klue_per_fact_query_freq_masks(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    mismatch_pool_q: List[str],
    superfic_alpha: float,
    n_mismatch: int,
    seed: int,
    top_frac: float,
    scl_query_mode: str = "diverse",
    scl_forget_exclude_base: bool = True,
    scl_gate_power: float = 1.0,
    scl_harden: bool = False,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """QL-style coverage: one f^{(k)} per fact from that fact's EN/ZH/ES top-KN.

    Returns (q → module freq gate, mean_k f^{(k)}, union of supports).
    Does not pool I-scores across facts (unlike standard SCL freq_cont).
    """
    slot_ids = _scl_train_slot_ids(
        scl_query_mode, 4 if not _scl_en_para_is_base_free(scl_query_mode) else 3,
        bool(scl_forget_exclude_base),
    )
    by_q: Dict[str, Dict[str, torch.Tensor]] = {}
    all_freq: List[Dict[str, torch.Tensor]] = []
    n = len(qa_pairs)
    print(
        f"SCL per-fact freq: n_facts={n} slots={[s + 1 for s in slot_ids]} "
        f"exclude_base={scl_forget_exclude_base} mode={scl_query_mode}"
    )
    for i, (q, a) in enumerate(qa_pairs):
        q0 = (q or "").strip()
        variants = _klue_scl_query_variants(q, mode=scl_query_mode)
        per_masks: List[Dict[str, torch.Tensor]] = []
        for tidx in slot_ids:
            qt = variants[tidx % len(variants)]
            sc = _klue_attribution_scores(
                model,
                tokenizer,
                [(qt, a)],
                device,
                max_seq_length,
                batch_size,
                mismatch_pool_q,
                superfic_alpha,
                n_mismatch,
                seed + 1009 * (i + 1) + 17 * (tidx + 1),
            )
            per_masks.append(_klue_global_top_masks(sc, top_frac, per_layer=True, quiet=True))
        fk = _klue_soft_freq_cont_masks(
            per_masks,
            gate_power=scl_gate_power,
            harden=scl_harden,
            top_frac=top_frac,
        )
        by_q[q0] = fk
        all_freq.append(fk)
        if (i + 1) % 5 == 0 or i == 0 or i + 1 == n:
            print(f"  SCL per-fact: {i + 1}/{n}  q={q0[:48]}")
    mean_f: Dict[str, torch.Tensor] = {}
    if all_freq:
        for name in all_freq[0]:
            mean_f[name] = sum(m[name].float() for m in all_freq) / float(len(all_freq))
    union = _klue_soft_union_masks(
        [{n: (m[n] > 0).float() for n in m} for m in all_freq]
    ) if all_freq else {}
    dens = 0.0
    if mean_f:
        dens = sum(float(t.sum().item()) for t in mean_f.values()) / max(
            sum(float(t.numel()) for t in mean_f.values()), 1.0
        )
    print(f"SCL per-fact: done  mean_of_f mean_gate={dens:.4f}  n={n}")
    return by_q, mean_f, union


def _klue_paper_per_fact_masks(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    mismatch_pool_q: List[str],
    superfic_alpha: float,
    n_mismatch: int,
    seed: int,
    top_frac: float,
    paper_global_topk: bool = True,
) -> Tuple[Dict[str, Dict[str, torch.Tensor]], Dict[str, torch.Tensor]]:
    """Strict KLUE ablation with one unchanged KLUE mask per forget fact.

    Each fact uses KLUE Eq.(3)/(4) attribution and the baseline top_frac.
    Retain gradients use the most frequently selected neurons, hardened back
    to exactly the same top_frac budget as standard pooled KLUE.
    """
    if not qa_pairs:
        return {}, {}
    per_fact: Dict[str, Dict[str, torch.Tensor]] = {}
    masks: List[Dict[str, torch.Tensor]] = []
    n = len(qa_pairs)
    print(
        f"KLUE-per-fact: localizing {n} facts independently; "
        f"each forget mask=top-{100.0 * float(top_frac):.1f}%"
    )
    for i, (q, a) in enumerate(qa_pairs):
        scores = _klue_attribution_scores(
            model, tokenizer, [(q, a)], device, max_seq_length, batch_size,
            mismatch_pool_q, superfic_alpha, n_mismatch,
            seed + 1009 * (i + 1), attribution_objective="probability",
        )
        mask = _klue_global_top_masks(
            scores, top_frac, per_layer=not bool(paper_global_topk), quiet=True,
        )
        per_fact[(q or "").strip()] = mask
        masks.append(mask)
        if (i + 1) % 5 == 0 or i == 0 or i + 1 == n:
            print(f"  KLUE-per-fact: {i + 1}/{n}  q={(q or '')[:56]}")

    freq: Dict[str, torch.Tensor] = {}
    for name in masks[0]:
        freq[name] = sum(m[name].float() for m in masks) / float(len(masks))
    retain_mask = _klue_global_top_masks(
        freq, top_frac, per_layer=not bool(paper_global_topk), quiet=True,
    )
    total = sum(int(t.numel()) for t in retain_mask.values())
    retain_selected = sum(int(t.sum().item()) for t in retain_mask.values())
    raw_union = sum(
        int(torch.stack([(m[name] > 0) for m in masks]).any(dim=0).sum().item())
        for name in masks[0]
    )
    mean_pair_overlap = 0.0
    n_pairs = 0
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            inter = sum(
                int(((masks[i][name] > 0) & (masks[j][name] > 0)).sum().item())
                for name in masks[i]
            )
            denom = max(
                1, sum(int((masks[i][name] > 0).sum().item()) for name in masks[i])
            )
            mean_pair_overlap += inter / float(denom)
            n_pairs += 1
    mean_pair_overlap /= max(n_pairs, 1)
    print(
        f"KLUE-per-fact: retain frequency mask={retain_selected}/{total}; "
        f"raw forget union={raw_union}/{total}; "
        f"mean pair overlap={mean_pair_overlap:.4f}"
    )
    return per_fact, retain_mask


def _klue_partition_freq_masks(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    mismatch_pool_q: List[str],
    superfic_alpha: float,
    n_mismatch: int,
    seed: int,
    top_frac: float,
    n_parts: int = 4,
) -> Dict[str, torch.Tensor]:
    """Retain coverage on the same scale as forget f_i: split facts into n_parts,
    per-part I-score → top-ρ, then r_i = mean of the part masks.
    """
    if not qa_pairs:
        return {}
    n_parts = max(1, min(int(n_parts), len(qa_pairs)))
    idxs = list(range(len(qa_pairs)))
    random.Random(seed).shuffle(idxs)
    parts: List[List[Tuple[str, str]]] = [[] for _ in range(n_parts)]
    for i, j in enumerate(idxs):
        parts[i % n_parts].append(qa_pairs[j])
    per_masks: List[Dict[str, torch.Tensor]] = []
    for pi, chunk in enumerate(parts):
        if not chunk:
            continue
        print(f"SCL cov_diff: retain-part {pi + 1}/{n_parts} ({len(chunk)} QA)...")
        sc = _klue_attribution_scores(
            model,
            tokenizer,
            chunk,
            device,
            max_seq_length,
            batch_size,
            mismatch_pool_q,
            superfic_alpha,
            n_mismatch,
            seed + 1009 * (pi + 1),
        )
        per_masks.append(_klue_global_top_masks(sc, top_frac, per_layer=True))
    return _klue_soft_freq_cont_masks(per_masks, gate_power=1.0, harden=False, top_frac=top_frac)


def _klue_soft_union_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Union coverage: g_i = 1 if any query selected neuron i, else 0.

    Same support as soft freq_cont, but uniform forget strength (no f_i / γ).
    """
    if not per_query_masks:
        return {}
    out: Dict[str, torch.Tensor] = {}
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        out[name] = (acc > 0).float()
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    n_on = sum(int((m > 0).sum().item()) for m in out.values())
    print(
        f"SCL union: mean_gate={dens:.4f}  nonzero={n_on}  "
        f"n_queries={len(per_query_masks)}"
    )
    return out


def _klue_soft_score_mean_masks(
    per_query_scores: List[Dict[str, torch.Tensor]],
    gate_power: float = 1.0,
    top_frac: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """SCU score-weighted coverage: mean of per-query *normalized I-scores*.

    Unlike freq_cont (hard top-ρ membership → frequency), this keeps magnitude
    from paper I-scores so multi-query evidence is continuous, then sparsifies
    to the same top_frac support as KLUE/SCU-A2 (continuous values on support).
    """
    if not per_query_scores:
        return {}
    out: Dict[str, torch.Tensor] = {}
    kq = float(len(per_query_scores))
    power = max(float(gate_power), 1e-6)
    for name in per_query_scores[0].keys():
        acc = None
        for sc in per_query_scores:
            t = sc[name].float().abs()
            mx = t.max().clamp_min(1e-8)
            t = t / mx
            acc = t if acc is None else acc + t
        mean_s = (acc / kq).pow(power)
        flat = mean_s.reshape(-1)
        n = flat.numel()
        k = max(1, int(n * float(top_frac)))
        idx = torch.topk(flat, k).indices
        gate = torch.zeros_like(flat)
        vals = flat[idx]
        vmax = vals.max().clamp_min(1e-8)
        gate[idx] = vals / vmax
        out[name] = gate.view_as(mean_s)
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    print(
        f"SCL score_mean[γ={power:.2f}, top={top_frac:.3f}]: mean_gate={dens:.4f}  "
        f"n_queries={len(per_query_scores)}"
    )
    return out


def _klue_support_importance_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
    per_query_scores: List[Dict[str, torch.Tensor]],
    top_frac: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """SCU-SI: multi-query UNION as support; I-score as strength.

    f_i only decides membership S={f>0}. Gate on S is ReLU(mean_r I^{(r)}),
    then per-layer top-(top_frac) among the whole layer but candidates outside
    S are excluded (density matched to KLUE).
    """
    if not per_query_masks or not per_query_scores:
        return {}
    support = _klue_soft_union_masks(per_query_masks)
    kq = float(len(per_query_scores))
    out: Dict[str, torch.Tensor] = {}
    n_on = 0
    n_tot = 0
    for name in support:
        acc = None
        for sc in per_query_scores:
            t = sc[name].float()
            acc = t if acc is None else acc + t
        mean_i = acc / kq
        imp = mean_i.clamp(min=0.0)
        if float(imp.max().item()) <= 0:
            imp = mean_i.abs()
        allowed = support[name].to(dtype=torch.bool)
        n = imp.numel()
        k = max(1, int(n * float(top_frac)))
        ranked = imp.reshape(-1).clone()
        ranked[~allowed.reshape(-1)] = -1.0e9
        idx = torch.topk(ranked, k).indices
        keep = allowed.reshape(-1)[idx]
        idx = idx[keep]
        gate = torch.zeros_like(imp.reshape(-1))
        if idx.numel() > 0:
            vals = imp.reshape(-1)[idx]
            vmax = vals.max().clamp_min(1e-8)
            gate[idx] = vals / vmax
        out[name] = gate.view_as(imp)
        n_on += int((gate > 0).sum().item())
        n_tot += n
    dens = n_on / max(n_tot, 1)
    print(
        f"SCL support_imp: nonzero={n_on}/{n_tot} mean_on_layer={dens:.4f}  "
        f"n_queries={len(per_query_masks)}"
    )
    return out


def _klue_cas_masks(
    per_query_scores: List[Dict[str, torch.Tensor]],
    beta1: float = 0.7,
    beta2: float = 0.3,
    threshold_ratio: float = 0.3,
) -> Dict[str, torch.Tensor]:
    """QL paper CAS mask: beta1 * mean(score) - beta2 * std(score).

    The QL appendix reports beta1=0.7, beta2=0.3 and selects neurons whose
    CAS is larger than 0.3 times the maximum CAS. Scores are layer-normalized
    per query so the variance term compares templates on the same scale.
    """
    if not per_query_scores:
        return {}
    out: Dict[str, torch.Tensor] = {}
    b1 = float(beta1)
    b2 = float(beta2)
    thr_ratio = float(threshold_ratio)
    total_on = 0
    total_n = 0
    for name in per_query_scores[0].keys():
        vals = []
        for sc in per_query_scores:
            t = sc[name].float()
            t = t.clamp(min=0.0)
            if float(t.max().item()) <= 0.0:
                t = sc[name].float().abs()
            vals.append(t / t.max().clamp_min(1e-8))
        stack = torch.stack(vals, dim=0)
        mean_s = stack.mean(dim=0)
        std_s = stack.std(dim=0, unbiased=False)
        cas = b1 * mean_s - b2 * std_s
        cas = cas.clamp(min=0.0)
        max_cas = cas.max().clamp_min(1e-8)
        gate = (cas >= (thr_ratio * max_cas)).float()
        out[name] = gate
        total_on += int(gate.sum().item())
        total_n += gate.numel()
        print(
            f"  CAS [{name}]: keep={int(gate.sum().item())}/{gate.numel()} "
            f"max={float(max_cas.item()):.4f} mean={float(cas.mean().item()):.4f}"
        )
    print(
        f"QL-CAS: beta=({b1:.2f},{b2:.2f}) thr={thr_ratio:.2f} "
        f"→ {total_on}/{total_n} neurons"
    )
    return out


def _klue_intersect_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
    min_agree: int = 2,
) -> Dict[str, torch.Tensor]:
    """Hard ∩ of per-query top-KN; empty layer falls back to agree ≥ min_agree."""
    if not per_query_masks:
        return {}
    kq = len(per_query_masks)
    min_agree = max(1, min(int(min_agree), kq))
    out: Dict[str, torch.Tensor] = {}
    n_and = 0
    n_fb = 0
    n_fb_on = 0
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = (m[name].float() > 0).float()
            acc = t if acc is None else acc * t
        n_hit = int(acc.sum().item())
        if n_hit < 1:
            freq = None
            for m in per_query_masks:
                t = (m[name].float() > 0).float()
                freq = t if freq is None else freq + t
            acc = (freq >= float(min_agree)).float()
            n_fb += 1
            n_fb_on += int(acc.sum().item())
        else:
            n_and += n_hit
        out[name] = acc
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    print(
        f"SCL intersect: mean_gate={dens:.4f}  and_on={n_and}  "
        f"fallback_layers={n_fb} fallback_on={n_fb_on}  min_agree={min_agree}/{kq}"
    )
    return out


def _klue_shuffle_preserve_values(
    masks: Dict[str, torch.Tensor],
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Permute each layer's gate values (same multiset; fair soft-density control)."""
    if not masks:
        return {}
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) + 104729)
    out: Dict[str, torch.Tensor] = {}
    for name, m in masks.items():
        cpu = m.detach().float().cpu().reshape(-1)
        perm = torch.randperm(cpu.numel(), generator=g)
        shuffled = cpu[perm].view_as(m)
        out[name] = shuffled.to(device=m.device, dtype=m.dtype)
    dens = sum(float(t.sum().item()) for t in out.values()) / max(
        sum(float(t.numel()) for t in out.values()), 1.0
    )
    print(f"KLUE: gates SHUFFLED (preserve value multiset) mean={dens:.4f}")
    return out


def _klue_scu_dual_masks(
    per_query_masks: List[Dict[str, torch.Tensor]],
    gate_power: float = 1.0,
    layer_cs_thr: float = 0.5,
    agree_thr: float = 2.0 / 3.0,
) -> Dict[str, torch.Tensor]:
    """SCU-Dual: layer-adaptive gates from multi-query coverage (probe-driven).

    Per layer CS proxy = mean(freq | freq>0). This is NOT global mean(freq)
    (always ≈ top_frac); it tracks multi-query agreement on the support:
      - low CS (K_I-like): soft coverage with *lifted* nonzero gates
      - high CS (K_C-like): require multi-query agreement (freq ≥ agree_thr)

    Falls back to freq≥1/3 if agreement mask is empty.
    """
    if not per_query_masks:
        return {}
    out: Dict[str, torch.Tensor] = {}
    kq = float(len(per_query_masks))
    power = max(float(gate_power), 1e-6)
    n_ki = n_kc = 0
    cs_vals = []
    for name in per_query_masks[0].keys():
        acc = None
        for m in per_query_masks:
            t = m[name].float()
            acc = t if acc is None else acc + t
        freq = acc / kq
        support = freq > 0
        if bool(support.any().item()):
            layer_cs = float(freq[support].mean().item())
        else:
            layer_cs = 0.0
        cs_vals.append(layer_cs)
        if layer_cs >= float(layer_cs_thr):
            gate = (freq >= float(agree_thr)).float()
            if float(gate.sum().item()) < 1.0:
                gate = (freq >= (1.0 / 3.0)).float()
            n_kc += 1
        else:
            # Coverage path: keep all neurons hit by ≥1 query, weight by freq^γ,
            # then lift nonzero mean → 1 so update strength ≈ hard masks.
            gate = freq.pow(power)
            if bool(support.any().item()):
                mean_pos = gate[support].mean().clamp_min(1e-8)
                gate = torch.where(support, gate / mean_pos, gate)
            n_ki += 1
        out[name] = gate
    dens = sum(float(m.sum().item()) for m in out.values()) / max(
        sum(float(m.numel()) for m in out.values()), 1.0
    )
    cs_mean = sum(cs_vals) / max(len(cs_vals), 1)
    print(
        f"SCU-dual: layers K_I={n_ki} K_C={n_kc} thr={layer_cs_thr:.2f} "
        f"agree≥{agree_thr:.2f} mean_cs_on_support={cs_mean:.4f} mean_gate={dens:.4f}"
    )
    return out


def _klue_paper_localize_masks(
    model,
    tokenizer,
    active_qa: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    mismatch_pool_q: List[str],
    superfic_alpha: float,
    n_mismatch: int,
    seed: int,
    top_frac: float,
    ql: bool = False,
    cs_threshold: float = 2.0 / 3.0,
    dual_stage: bool = False,
    arc: bool = False,
    arc_cos_threshold: float = 0.3,
    shuffle_mask: bool = False,
    soft_coverage: Optional[str] = None,
    scl_query_mode: str = "prefix",
    scl_gate_power: float = 1.0,
    scl_harden: bool = False,
    scl_layer_cs_thr: float = 0.5,
    scl_agree_thr: float = 2.0 / 3.0,
    retain_qa: Optional[List[Tuple[str, str]]] = None,
    scl_forget_exclude_base: bool = False,
    simu_threshold_ratio: float = 0.3,
    scu_compose: str = "harden_match",
    attribution_objective: str = "probability",
    paper_global_topk: bool = True,
    shared_qa: Optional[List[Tuple[str, str]]] = None,
    shared_alpha: float = 0.0,
    shared_overlap: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Build parameter-space FFN masks: paper top-n, paper+QL CS, ARC, or SCL soft coverage.

    soft_coverage:
      - None: standard paper / QL / ARC path
      - \"freq_cont\": Soft Coverage Localization — per-query top-KN then soft frequency gate
      - \"freq_inv\": inverted coverage — on support g=(1-f)^γ (low-f stronger)
      - \"exclusive\": query-private only — keep iff exactly one query selected
      - \"dual\": SCU-Dual — K_I layers coverage-lifted soft; K_C layers multi-query agree
      - \"score_mean\": mean of per-query normalized I-scores, sparsified to top_frac
      - \"union\": any-query support at strength 1
      - \"intersect\": ∩ of k top-KN; empty layer → freq ≥ 2
      - \"cov_diff\": relu(forget coverage − retain coverage)
      - \"support_imp\": SCU-SI — union support; ReLU(mean I) strength; top_frac on S
      - \"simu_crit\": SIMU critical neurons (Att > t·max) on a single neighbor query
      - \"simu_scu\": per-query SIMU critical masks → SCU component (see scu_compose)
      - \"topk_scu\": per-query I-score top_frac masks → SCU component (DEPN/KLUE wrap)
    scu_compose: raw|lift|harden_match|harden_frac — strength policy when wrapping a localizer
    scl_query_mode:
      - \"prefix\": shallow EN prefixes
      - \"diverse\": EN rephrase + ZH + ES (wording AND language)
    scl_gate_power / scl_harden: sharpen soft freq (γ) and/or hard top-k after ranking
    scl_forget_exclude_base: skip canonical hop1_unlearn in localization (eval-only originals)
    """
    if soft_coverage in (
        "freq_cont", "freq_inv", "exclusive", "mcqa_min", "mcqa_holdout", "dual", "score_mean", "cas", "union", "intersect",
        "cov_diff", "support_imp", "simu_crit", "simu_scu", "topk_scu",
    ):
        k = 3 if _scl_en_para_is_base_free(scl_query_mode) else 4
        per_masks: List[Dict[str, torch.Tensor]] = []
        per_scores: List[Dict[str, torch.Tensor]] = []
        slot_ids = _scl_train_slot_ids(
            scl_query_mode,
            k,
            bool(scl_forget_exclude_base),
            single=(soft_coverage == "simu_crit"),
        )
        if soft_coverage == "simu_crit":
            print(
                f"SIMU-crit({scl_query_mode}): single slot "
                f"{slot_ids[0] + 1}/{k} thr={float(simu_threshold_ratio):.2f}·max"
            )
        elif scl_forget_exclude_base or _scl_en_para_is_base_free(scl_query_mode):
            print(
                f"SCL({scl_query_mode}): localize → slots "
                f"{[s + 1 for s in slot_ids]}/{k} (no canonical q)"
            )
        for tidx in slot_ids:
            qa_t = []
            for q, a in active_qa:
                variants = _klue_scl_query_variants(q, mode=scl_query_mode)
                qa_t.append((variants[tidx % len(variants)], a))
            print(f"SCL({scl_query_mode}): query-slot {tidx + 1}/{k} ({len(qa_t)} QA)...")
            sc = _klue_attribution_scores(
                model, tokenizer, qa_t, device, max_seq_length, batch_size,
                mismatch_pool_q, superfic_alpha, n_mismatch,
                seed + 17 * (tidx + 1),
            )
            per_scores.append(sc)
            if soft_coverage in ("simu_crit", "simu_scu"):
                per_masks.append(
                    _simu_critical_masks_from_scores(sc, threshold_ratio=simu_threshold_ratio)
                )
            else:
                per_masks.append(_klue_global_top_masks(sc, top_frac, per_layer=True))
        if soft_coverage == "simu_crit":
            module_masks = per_masks[0]
        elif soft_coverage in ("simu_scu", "topk_scu"):
            # SCU component: compose policy controls strength.
            default_compose = "harden_match" if soft_coverage == "simu_scu" else "harden_frac"
            module_masks = _scu_compose_from_masks(
                per_masks,
                compose=str(scu_compose or default_compose),
                gate_power=scl_gate_power,
                top_frac=top_frac,
            )
        elif soft_coverage == "score_mean":
            module_masks = _klue_soft_score_mean_masks(
                per_scores,
                gate_power=scl_gate_power,
                top_frac=top_frac,
            )
        elif soft_coverage == "cas":
            module_masks = _klue_cas_masks(per_scores)
        elif soft_coverage == "support_imp":
            module_masks = _klue_support_importance_masks(
                per_masks, per_scores, top_frac=top_frac,
            )
        elif soft_coverage == "dual":
            module_masks = _klue_scu_dual_masks(
                per_masks,
                gate_power=scl_gate_power,
                layer_cs_thr=scl_layer_cs_thr,
                agree_thr=scl_agree_thr,
            )
        elif soft_coverage == "union":
            module_masks = _klue_soft_union_masks(per_masks)
        elif soft_coverage == "intersect":
            module_masks = _klue_intersect_masks(per_masks, min_agree=2)
        elif soft_coverage == "freq_inv":
            module_masks = _klue_soft_freq_inv_masks(
                per_masks,
                gate_power=scl_gate_power,
                harden=scl_harden,
                top_frac=top_frac,
            )
        elif soft_coverage == "exclusive":
            module_masks = _klue_exclusive_masks(per_masks)
        elif soft_coverage == "cov_diff":
            # f, r on the same [0,1] freq scale; harden only AFTER relu(f-r)
            forget_g = _klue_soft_freq_cont_masks(
                per_masks,
                gate_power=1.0,
                harden=False,
                top_frac=top_frac,
            )
            if scl_gate_power != 1.0:
                forget_g = {n: t.float().pow(max(float(scl_gate_power), 1e-6)) for n, t in forget_g.items()}
            if retain_qa:
                retain_g = _klue_per_fact_freq_masks(
                    model,
                    tokenizer,
                    retain_qa,
                    device,
                    max_seq_length,
                    batch_size,
                    mismatch_pool_q,
                    superfic_alpha,
                    n_mismatch,
                    seed + 7919,
                    top_frac,
                )
                module_masks = _klue_coverage_diff_masks(forget_g, retain_g)
                if scl_harden:
                    module_masks = _klue_harden_topk_masks(module_masks, top_frac)
            else:
                print("SCL cov_diff: no retain_qa → fallback to freq_cont")
                module_masks = _klue_soft_freq_cont_masks(
                    per_masks,
                    gate_power=scl_gate_power,
                    harden=scl_harden,
                    top_frac=top_frac,
                )
        else:
            module_masks = _klue_soft_freq_cont_masks(
                per_masks,
                gate_power=scl_gate_power,
                harden=scl_harden,
                top_frac=top_frac,
            )
        if shuffle_mask:
            module_masks = _klue_shuffle_preserve_values(module_masks, seed)
        return _klue_remap_module_masks_to_params(model, module_masks)

    if not ql and not arc:
        loc_qa = list(active_qa)
        if scl_forget_exclude_base:
            loc_qa = []
            n_fb = 0
            for q, a in active_qa:
                q0 = (q or "").strip()
                variants = _klue_scl_query_variants(q, mode=scl_query_mode)
                picked = ""
                for v in variants:
                    v = (v or "").strip()
                    if v and v != q0:
                        picked = v
                        break
                if not picked:
                    n_fb += 1
                    picked = q0
                loc_qa.append((picked, a))
            print(
                f"KLUE-Paper: localize on non-base neighbor "
                f"(prefer EN rephrase), n={len(loc_qa)} fallback_orig={n_fb}"
            )
        scores = _klue_attribution_scores(
            model, tokenizer, loc_qa, device, max_seq_length, batch_size,
            mismatch_pool_q, superfic_alpha, n_mismatch, seed,
            attribution_objective=attribution_objective,
            shared_qa=shared_qa,
            shared_alpha=shared_alpha,
            shared_overlap=shared_overlap,
        )
        # FaithUn Sec. 4.3 sorts neurons from all target layers together.
        # The historical implementation selected top-p in every layer.
        module_masks = _klue_global_top_masks(
            scores, top_frac, per_layer=not bool(paper_global_topk)
        )
    else:
        k = 3  # same as QL: 3 prefix variants
        template_scores: List[Dict[str, torch.Tensor]] = []
        template_grads: Dict[str, List[torch.Tensor]] = (
            {} if arc else None
        )  # lid -> list of [d_out, d_in] per template
        ffn_map = {}  # lid -> param_name
        named_params = dict(model.named_parameters())
        for n in named_params:
            if "mlp" in n and "down_proj" in n and "weight" in n and named_params[n].ndim >= 2:
                lid = n.split(".layers.")[1].split(".")[0]
                ffn_map[lid] = n
                if arc:
                    template_grads[lid] = []

        ql_slot_ids = _scl_train_slot_ids(
            scl_query_mode, k, bool(scl_forget_exclude_base)
        )
        if scl_forget_exclude_base or _scl_en_para_is_base_free(scl_query_mode):
            print(
                f"{'ARC' if arc else 'KLUE-Paper-QL'}({scl_query_mode}): "
                f"localize → slots {[s + 1 for s in ql_slot_ids]} "
                f"(no canonical q)"
            )
        for qidx, tidx in enumerate(ql_slot_ids):
            qa_t = []
            for q, a in active_qa:
                if scl_forget_exclude_base or _scl_en_para_is_base_free(scl_query_mode):
                    variants = _klue_scl_query_variants(q, mode=scl_query_mode)
                    qa_t.append((variants[tidx % len(variants)], a))
                else:
                    variants = _klue_neighbor_query_variants(q)
                    qa_t.append((variants[tidx % 3], a))
            tag = "ARC" if arc else "KLUE-Paper-QL"
            print(f"{tag}: template {qidx + 1}/{len(ql_slot_ids)} slot={tidx + 1} ({len(qa_t)} QA)...")
            sc = _klue_attribution_scores(
                model, tokenizer, qa_t, device, max_seq_length, batch_size,
                mismatch_pool_q, superfic_alpha, n_mismatch,
                seed + 17 * (tidx + 1),
            )
            template_scores.append(sc)

            if arc:
                # One batched backward pass for this template (all active QAs)
                model.zero_grad()
                texts = [f"{q}\n{a}" for q, a in qa_t]
                enc = tokenizer(texts, return_tensors="pt", padding=True,
                               truncation=True, max_length=max_seq_length).to(device)
                # Build per-sample labels (mask question tokens)
                labels = enc["input_ids"].clone()
                for i, (q, a) in enumerate(qa_t):
                    ans_enc = tokenizer(f"\n{a}", return_tensors="pt", truncation=True,
                                       max_length=max_seq_length)
                    ans_len = ans_enc["input_ids"].size(1)
                    total = enc["attention_mask"][i].sum().item()
                    q_len = max(0, int(total) - ans_len)
                    if q_len > 0:
                        labels[i, :q_len] = -100
                out = model(input_ids=enc["input_ids"],
                           attention_mask=enc["attention_mask"], labels=labels)
                if out.loss is not None and torch.isfinite(out.loss):
                    out.loss.backward()
                    for lid, pname in ffn_map.items():
                        p = named_params[pname]
                        if p.grad is not None:
                            template_grads[lid].append(
                                p.grad.detach().cpu().float().clone()
                            )

        if arc:
            module_masks = _arc_gradient_cosine_masks(
                template_scores, template_grads, top_frac=top_frac,
                cos_threshold=arc_cos_threshold,
            )
        else:
            module_masks = _klue_cs_masks_from_template_scores(
                template_scores, top_frac, cs_threshold=cs_threshold, dual_stage=dual_stage,
            )
    # Shuffle ablation: permute gate values (binary ≡ random same-cardinality set)
    if shuffle_mask:
        module_masks = _klue_shuffle_preserve_values(module_masks, seed)
    return _klue_remap_module_masks_to_params(model, module_masks)


# KLUE-Paper：TOFU 上的论文严格 KLUE（Eq.3 归因 + Eq.4 表面正则化 + 掩码 GAret）
def weight_klue_paper(
    adapter_path_toxic: str,
    adapter_path_safe: str,
    output_path: str,
    base_model_path: str,
    tokenizer,
    forget_texts: List[str],
    retain_texts: List[str],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: int = 150,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
    seed: int = 42,
    max_forget_samples: int = 64,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = 0.33,
    init_from: str = "toxic",
    recompute_mask_each_epoch: bool = True,
    ql: bool = False,
    cs_threshold: float = 2.0 / 3.0,
    dual_stage: bool = False,
    shuffle_mask: bool = False,
):
    """FaithUn KLUE (Yang et al., EMNLP 2025) — paper-aligned implementation.

    Differs from ``weight_klue_strict`` / ``weight_asd_klue`` by matching the paper:

      Eq.(3)  A_i = h_i · ∂logP(a|q)/∂h_i  on FFN intermediate activations
              (max over tokens), NOT ‖∂L/∂W‖·‖W‖ or LoRA grad×act.
      Eq.(4)  Superficial regularization with mismatched (q', a) — keep answer,
              replace question; I = A − α · mean(ReLU(A_mis)).
      §4.2    Each epoch: unlearn only still-memorized forget samples.
      §4.3    Global top-n% FFN neurons; mask non-knowledge columns on update.
      §5.2    GAret on masked neurons (forget_weight=0.7, retain_weight=1.0);
              early-stop when memorization rate UA ≤ early_stop_ua (default 0.33).

    Set ``ql=True`` (or call ``weight_klue_paper_ql``) to add Query-Localization
    multi-neighbor CS filtering on top of the same paper attribution + GAret loop.

    Starts from toxic (knowledge present) by default; set init_from='safe' to
    match the Ethos dual-adapter Phase-B convention.
    """
    from peft import PeftModel, PeftConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_texts = list(forget_texts[:max_forget_samples])
    retain_texts = list(retain_texts[:max_retain_samples])
    forget_qa = [_klue_split_qa(t) for t in forget_texts]
    retain_qa = [_klue_split_qa(t) for t in retain_texts]

    init_adapter = adapter_path_toxic if str(init_from).lower() != "safe" else adapter_path_safe
    peft_config = PeftConfig.from_pretrained(init_adapter)
    load_path, local_only = _resolve_base_model_for_load(peft_config, base_model_path)

    tag = "KLUE-Paper-QL" if ql else "KLUE-Paper"
    print(
        f"{tag}: init={init_adapter}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  α={superfic_alpha}  N={n_mismatch}  "
        f"λ_f={forget_weight} λ_r={retain_weight}  early_UA≤{early_stop_ua}"
        + (f"  CS≥{cs_threshold:.2f}" if ql else "")
    )

    base = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    base.config.use_cache = False
    # Attribution needs full backward; leave checkpointing off
    base.to(device)
    model = PeftModel.from_pretrained(base, init_adapter)
    model.to(device)

    # Train only FFN down_proj (knowledge neuron columns)
    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable FFN down_proj parameters.")
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    mismatch_pool_q = [q for q, _ in forget_qa] + [q for q, _ in retain_qa]
    ffn_masks: Dict[str, torch.Tensor] = {}

    for epoch in range(int(num_epochs)):
        # ---- §4.2 Unforgotten sample selection ----
        active_idx = []
        for i, (q, a) in enumerate(forget_qa):
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(forget_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        if ua <= float(early_stop_ua):
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            print(f"{tag}: UA=0 → using all forget samples (generation-based UA ≠ NLL)")
            active_idx = list(range(len(forget_qa)))

        active_qa = [forget_qa[i] for i in active_idx]

        # ---- §4.1 + §4.3 (+ QL CS) Relocalize knowledge neurons ----
        if recompute_mask_each_epoch or not ffn_masks:
            ffn_masks = _klue_paper_localize_masks(
                model,
                tokenizer,
                active_qa,
                device,
                max_seq_length,
                batch_size,
                mismatch_pool_q,
                superfic_alpha,
                n_mismatch,
                seed + epoch,
                top_frac,
                ql=ql,
                cs_threshold=cs_threshold,
                dual_stage=dual_stage,
                shuffle_mask=shuffle_mask,
            )
            for n, m in ffn_masks.items():
                print(f"  mask[{n}]: {int(m.sum().item())}/{m.numel()}")

        # ---- Masked GAret on active forget + retain ----
        model.train()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length
            )
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length
            )

            f_out = model(**f_batch)
            r_out = model(**r_batch)
            f_loss = f_out.loss
            r_loss = r_out.loss
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            for n, p in model.named_parameters():
                if p.grad is None or n not in ffn_masks:
                    continue
                mask = ffn_masks[n].to(device=p.grad.device, dtype=p.grad.dtype)
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                    p.grad.data.mul_(mask.unsqueeze(0))
                elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                    p.grad.data.mul_(mask)

            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(
                f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  "
                f"steps={n_batches}"
            )

    print(f"{tag}: merging and saving full model...")
    model.eval()
    merged = model.merge_and_unload()
    os.makedirs(output_path, exist_ok=True)
    merged.save_pretrained(output_path, safe_serialization=True)

    peft_cfg = PeftConfig.from_pretrained(init_adapter)
    load_p, _ = _resolve_base_model_for_load(peft_cfg, base_model_path)
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_p, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))

    del model, merged, base
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# QL-KLUE-Paper：TOFU 上的 QL 增强 KLUE（3 模板 CS 一致性筛选）
def weight_klue_paper_ql(
    adapter_path_toxic: str,
    adapter_path_safe: str,
    output_path: str,
    base_model_path: str,
    tokenizer,
    forget_texts: List[str],
    retain_texts: List[str],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: int = 150,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
    seed: int = 42,
    max_forget_samples: int = 64,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = 0.33,
    init_from: str = "toxic",
    recompute_mask_each_epoch: bool = True,
    cs_threshold: float = 2.0 / 3.0,
    dual_stage: bool = False,
):
    """Paper-strict KLUE + QL multi-neighbor Consistency Score filtering.

    Same as ``weight_klue_paper`` (Eq.3–4 attribution, unforgotten samples,
    masked GAret, UA early-stop), except Phase-A localization:

      for each of 3 neighbor-query templates:
          compute paper I-scores independently → global top-frac mask
      CS_j = (# templates where j in top-frac) / 3
      keep neurons with CS ≥ cs_threshold (default 2/3) as binary mask

    This is optimization A only (FFN storage consistency). No Attention-routing
    Phase-B (optimization D). Prefer smaller ``lr`` than plain KLUE-Paper when
    comparing at matched Forget ACC — CS neurons tend to be higher-impact.
    """
    return weight_klue_paper(
        adapter_path_toxic=adapter_path_toxic,
        adapter_path_safe=adapter_path_safe,
        output_path=output_path,
        base_model_path=base_model_path,
        tokenizer=tokenizer,
        forget_texts=forget_texts,
        retain_texts=retain_texts,
        top_frac=top_frac,
        lr=lr,
        num_epochs=num_epochs,
        forget_weight=forget_weight,
        retain_weight=retain_weight,
        superfic_alpha=superfic_alpha,
        n_mismatch=n_mismatch,
        seed=seed,
        max_forget_samples=max_forget_samples,
        max_retain_samples=max_retain_samples,
        max_seq_length=max_seq_length,
        batch_size=batch_size,
        early_stop_ua=early_stop_ua,
        init_from=init_from,
        recompute_mask_each_epoch=recompute_mask_each_epoch,
        ql=True,
        cs_threshold=cs_threshold,
        dual_stage=dual_stage,
    )


# ===========================================================================
# KSUR: Knowledge-Synapse Unlearning via Routing-suppression
# ===========================================================================
# Routing-level unlearning: instead of editing FFN knowledge *neurons* (KN),
# we edit attention *synapses* (KS) — the value-projection pathway that
# routes forget queries to their stored knowledge.
#
# Theory base (Chen et al., Query Localization, ICLR 2025, all *proven*):
#   E1  attention performs Dynamic KN Selection (KS suppression drops KN act)
#   E2  single-query KN editing generalizes to paraphrase at only 0.04
#   E3  K_I (query-dependent localization) dominates in large models (~77%)
#   E4  multi-query Consistency-Aware editing improves 8–9% (KN-level ceiling)
#
# Key design difference from QDFRS/MSP: we make *no* assumption about
# "orthogonal per-query subspaces" or "per-subspace exclusive KS". Instead we
# rely on an *empirically testable* causal inequality — Routing Selectivity:
#   RS_h = S_forget(h) − λ · S_retain(h)
# heads with high RS route forget queries but not retain → safe to suppress.
# This is falsifiable: if RS ≈ 0 for all heads, routing-level unlearning has
# no selectivity (a reportable negative result).
#
# Attribution (Stage 1) parallels KLUE Eq.(3) but on the attention V output:
#   S_h = mean_i || v_h ⊙ (−∂L/∂v_h) ||_F   (max over tokens, mean over batch)
# implemented via forward+full-backward hooks on v_proj, sliced per head.
# ===========================================================================


def _ks_is_attn_v_name(name: str) -> bool:
    """True for attention value-projection modules (not LoRA, not FFN)."""
    if "lora" in name.lower():
        return False
    return any(key in name for key in ("self_attn.v_proj", "self_attn.c_v"))


def _ks_iter_attn_v(model):
    """Yield (name, module) for every attention value projection."""
    for name, module in model.named_modules():
        if _ks_is_attn_v_name(name) and hasattr(module, "weight"):
            yield name, module


def _ks_get_head_config(model) -> Tuple[int, int]:
    """Return (num_kv_heads, head_dim) for the V projection.

    For GQA models (e.g. Llama-3), v_proj outputs num_key_value_heads * head_dim,
    NOT num_attention_heads * head_dim. We return the KV head count so that
    v_proj output can be correctly reshaped to [B, S, num_kv, head_dim].
    """
    cfg = getattr(model, "config", None)
    num_heads = getattr(cfg, "num_attention_heads", None)
    hidden = getattr(cfg, "hidden_size", None)
    num_kv = getattr(cfg, "num_key_value_heads", None) or num_heads
    if num_heads and hidden:
        head_dim = hidden // num_heads
        return int(num_kv), int(head_dim)
    # Fallback: infer from first v_proj weight we find
    for _n, m in _ks_iter_attn_v(model):
        w = m.weight
        # v_proj: weight shape [hidden, num_kv*head_dim] (Linear stores [out,in])
        in_dim = w.shape[1]
        if num_kv:
            head_dim = in_dim // num_kv
            return int(num_kv), int(head_dim)
        # last resort: assume square
        import math
        head_dim = int(math.isqrt(in_dim))
        return int(in_dim // head_dim), int(head_dim)
    raise RuntimeError("KSUR: cannot determine num_heads/head_dim from model.")


def _ks_attribution_scores(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Per-head causal attribution on attention V output (KS localization).

    For each v_proj module, returns a tensor of shape [num_kv_heads] giving
    the per-head KS score S_h = mean over batch of max over tokens of
    || v_h ⊙ (−∂L/∂v_h) ||_F  (Frobenius over the head_dim axis).

    This is the attention-V analogue of KLUE Eq.(3): h · ∂logP/∂h, where h
    is now the per-head slice of the V-projection output.
    """
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    v_mods = list(_ks_iter_attn_v(model))
    if not v_mods:
        raise RuntimeError("KSUR: no attention v_proj modules found for attribution.")

    num_kv, head_dim = _ks_get_head_config(model)
    # Accumulate per-head scores, keyed by v_proj module name → [num_kv_heads]
    sum_scores: Dict[str, torch.Tensor] = {}
    counts = 0

    def _run_attr_batch(questions: List[str], answers: List[str]) -> Dict[str, torch.Tensor]:
        """Return per-v_proj-module per-head attribution [num_kv_heads], batch-averaged."""
        acts: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in v_mods}
        grads: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in v_mods}
        hooks = []

        for name, module in v_mods:
            def _fwd(n=name):
                def hook(_m, inp, _out):
                    # v_proj output: [B, S, num_kv*head_dim]
                    acts[n].append(_out.detach())
                return hook

            def _bwd(n=name):
                def hook(_m, gin, gout):
                    g = gout[0] if gout is not None else None
                    if g is not None:
                        grads[n].append(g.detach())
                return hook

            # register_full_backward_hook fires on the module's output gradient
            hooks.append(module.register_forward_hook(_fwd()))
            hooks.append(module.register_full_backward_hook(_bwd()))

        batch = _klue_build_answer_batch(tokenizer, questions, answers, device, max_seq_length)
        model.zero_grad(set_to_none=True)
        outputs = model(**batch)
        loss = outputs.loss
        if loss is None or not torch.isfinite(loss):
            for h in hooks:
                h.remove()
            return {}
        loss.backward()

        layer_attr: Dict[str, torch.Tensor] = {}
        for name, _ in v_mods:
            if not acts[name] or not grads[name]:
                continue
            v = acts[name][0].float()       # [B, S, num_kv*head_dim]
            g = grads[name][0].float()      # same shape
            if v.shape != g.shape:
                continue
            B, S, D = v.shape
            if D != num_kv * head_dim:
                # head config mismatch → skip this module gracefully
                continue
            # per-head attribution: v_h ⊙ (−∂L/∂v_h), then Frobenius norm over head_dim
            a = v * (-g)                    # [B, S, D]
            a = a.view(B, S, num_kv, head_dim)
            a_head = a.norm(dim=-1)         # [B, S, num_kv]  (||·||_F over head_dim)
            # max over tokens (paper convention), mean over batch
            a_max = a_head.max(dim=1).values.mean(dim=0)  # [num_kv]
            layer_attr[name] = a_max.cpu()

        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        return layer_attr

    for b0 in tqdm(range(0, len(qa_pairs), batch_size), desc="KSUR attrib"):
        chunk = qa_pairs[b0: b0 + batch_size]
        qs = [q for q, _ in chunk]
        ans = [a for _, a in chunk]
        layer_attr = _run_attr_batch(qs, ans)
        if not layer_attr:
            continue
        for name, att in layer_attr.items():
            if name not in sum_scores:
                sum_scores[name] = att.clone()
            else:
                sum_scores[name] = sum_scores[name] + att
        counts += 1

    if counts == 0 or not sum_scores:
        raise RuntimeError("KSUR: attribution failed (no valid batches).")
    for name in sum_scores:
        sum_scores[name] = sum_scores[name] / float(counts)
    return sum_scores


def _ks_selectivity_mask(
    forget_scores: Dict[str, torch.Tensor],
    retain_scores: Dict[str, torch.Tensor],
    top_frac: float,
    retain_lambda: float = 1.0,
    shuffle: bool = False,
    no_retain: bool = False,
    hard_rs_threshold: float = 0.0,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Routing Selectivity mask: normalized RS = (S_f−λ·S_r)/max(S_f,S_r).

    When hard_rs_threshold > 0: only heads with RS > threshold selected.
    Otherwise: top-k% selection from RS > 0 eligible heads.

    Returns per-v_proj-module binary mask of shape [num_kv_heads].
    Only heads with RS > 0 are eligible (we never suppress a head that is
    more important for retain than for forget).

    Ablation flags:
      shuffle=True  → randomly select heads (same count), destroys RS signal
      no_retain=True→ use RS = S_f only (λ=0), tests whether retain subtraction matters
    """
    masks: Dict[str, torch.Tensor] = {}
    total_sel, total_heads = 0, 0
    rng = random.Random(seed)
    ablation_tag = ""
    if shuffle:
        ablation_tag = " [SHUFFLE ablation]"
    elif no_retain:
        ablation_tag = " [NO-RETAIN ablation]"
    for name, sf in forget_scores.items():
        sr = retain_scores.get(name)
        if no_retain or sr is None or sf.shape != sr.shape:
            rs = sf.clone()
        else:
            # Normalized RS: amplify small but meaningful forget-vs-retain differences
            denom = torch.max(sf, sr).clamp_min(1e-8)
            rs = (sf - float(retain_lambda) * sr) / denom

        n = rs.numel()
        if shuffle:
            k = max(1, int(n * float(top_frac)))
            idx = torch.tensor(rng.sample(range(n), k))
        elif hard_rs_threshold > 0:
            # Hard threshold: select heads with RS above threshold regardless of count
            idx = (rs > hard_rs_threshold).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                k = max(1, int(n * float(top_frac)))
                _, idx = torch.topk(rs, k=k)
        else:
            k = max(1, int(n * float(top_frac)))
            eligible = (rs > 0).nonzero(as_tuple=True)[0]
            if len(eligible) == 0:
                _, idx = torch.topk(rs, k=k)
            else:
                k_eff = min(k, len(eligible))
                _, top_local = torch.topk(rs[eligible], k=k_eff)
                idx = eligible[top_local]

        m = torch.zeros_like(rs)
        m[idx] = 1.0
        masks[name] = m
        total_sel += int(m.sum().item())
        total_heads += n

        if hard_rs_threshold > 0 or n <= 8:
            rs_sorted, _ = torch.sort(rs, descending=True)
            top_n = min(5, n)
            print(f"  [{name}] n={n} RS top-5: {[f'{v:.4f}' for v in rs_sorted[:top_n].tolist()]} sel={int(m.sum().item())}")

    mode = f"RS>{hard_rs_threshold:.3f}" if hard_rs_threshold > 0 else f"top-{top_frac*100:.1f}%"
    print(
        f"KSUR: selectivity {mode} (λ_r={retain_lambda}) → "
        f"{total_sel}/{total_heads} heads selected{ablation_tag}"
    )
    return masks


def _ks_remap_v_masks_to_params(
    model,
    v_module_masks: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Map v_proj module-name head masks → per-head mask on v_proj.weight.

    HF nn.Linear stores weight as [out_features, in_features].
    For v_proj: out_features = num_kv*head_dim, in_features = hidden_size.
    Each head h occupies output ROWS [h*head_dim : (h+1)*head_dim] (axis 0).
    A head-level binary mask of shape [num_kv] is expanded to [num_kv*head_dim]
    for row-wise grad masking (zeroing all head_dim rows of unselected heads).

    Returns {param_name: tensor[num_kv*head_dim]} (1-D, applied via unsqueeze(1)).
    """
    named = dict(model.named_parameters())
    num_kv, head_dim = _ks_get_head_config(model)
    param_masks: Dict[str, torch.Tensor] = {}
    for mod_name, head_mask in v_module_masks.items():
        # head_mask: [num_kv] → expand to [num_kv*head_dim]
        row_mask = head_mask.unsqueeze(1).expand(-1, head_dim).reshape(-1).contiguous()
        candidates = [mod_name + ".weight", mod_name.replace(".default", "") + ".weight"]
        pname = None
        for c in candidates:
            if c in named:
                pname = c
                break
        if pname is None:
            for n in named:
                if _ks_is_attn_v_name(n) and n.endswith(".weight") and mod_name.split("base_model.model.")[-1] in n:
                    pname = n
                    break
        if pname is None:
            continue
        p = named[pname]
        # v_proj.weight: [num_kv*head_dim, hidden] → head_dim rows per head on axis 0
        if p.dim() == 2 and p.shape[0] == row_mask.numel():
            param_masks[pname] = row_mask.to(dtype=p.dtype)
        else:
            print(f"KSUR: skip {pname} shape {tuple(p.shape)} vs mask {row_mask.numel()}")
    return param_masks


# KLUE-FaithUn：FaithUn 上的 KLUE（ql=True 启用 CS 筛选，arc=True 启用梯度余弦筛选，shuffle=True 做消融）
def weight_klue_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: Optional[int] = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
    seed: int = 42,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
    adaptive_lr_threshold: float = 0.0,
    adaptive_lr: float = 0.0,
    adaptive_min_lr: float = 0.0,
    recompute_mask_each_epoch: bool = True,
    ql: bool = False,
    cs_threshold: float = 2.0 / 3.0,
    dual_stage: bool = False,
    arc: bool = False,
    arc_cos_threshold: float = 0.3,
    shuffle_mask: bool = False,
    soft_coverage: Optional[str] = None,
    scl_query_mode: str = "prefix",
    scl_gate_power: float = 2.0,
    scl_harden: bool = False,
    scl_multi_route: bool = False,
    scl_route_strategy: str = "sample",
    scl_dataset_alts: Optional[Dict[str, List[str]]] = None,
    scl_layer_cs_thr: float = 0.5,
    scl_agree_thr: float = 2.0 / 3.0,
    scl_mcqa_forget: bool = False,
    scl_train_canonical: bool = False,
    scl_forget_options: Optional[Dict[str, List[str]]] = None,
    early_stop_metric: str = "mcqa",
    scl_forget_exclude_base: bool = False,
    scl_early_stop_query: str = "auto",
    scl_retain_gate: str = "shared",
    scl_mcqa_distractor_weight: float = 0.0,
    scl_mcqa_retain: bool = False,
    scl_mcqa_exact_ranking: bool = False,
    scl_mcqa_retain_exact_ranking: bool = False,
    scl_selector_allow_complement: bool = False,
    scl_gradient_conflict: bool = False,
    scl_forget_grad_ratio_cap: float = 0.0,
    scl_forbidden_queries: Optional[List[str]] = None,
    scl_retain_options: Optional[Dict[str, List[str]]] = None,
    scl_mcqa_lambda: float = 1.0,
    scl_global_topk: bool = False,
    scl_ql_retain_hard_frac: float = 0.5,
    scl_ql_quorum_per_query_ratio: float = 2.0,
    scl_ql_anchored_min_quorum: float = 2.0,
    scl_ql_anchored_private_frac: float = 0.25,
    learned_gate_steps: int = 50,
    learned_gate_lr: float = 5e-2,
    learned_gate_temperature: float = 1.0,
    learned_gate_teacher_temperature: float = 0.25,
    learned_gate_budget_weight: float = 10.0,
    learned_gate_rank_weight: float = 0.1,
    learned_gate_hidden_dim: int = 32,
    learned_gate_harden: bool = True,
    learned_gate_meta_retain: float = 1.0,
    learned_gate_checkpoint: Optional[str] = None,
    learned_gate_effect_steps: int = 0,
    learned_gate_effect_lr: float = 2e-3,
    learned_gate_effect_weight: float = 1.0,
    learned_gate_effect_imitation_weight: float = 0.1,
    learned_gate_effect_imitation_final_weight: float = 0.0,
    learned_gate_effect_retain_weight: float = 1.0,
    learned_gate_effect_candidate_frac: float = 0.10,
    learned_gate_effect_max_samples: int = 4,
    learned_gate_residual_scale: float = 0.0,
    learned_gate_residual_boundary_frac: float = 0.10,
    learned_gate_query_budgeted_compose: bool = False,
    cross_query_gate_holdout_slot: int = 2,
    cross_query_gate_refresh_epochs: int = 0,
    cross_query_gate_meta_train_facts: int = 0,
    cross_query_gate_meta_val_facts: int = 0,
    cross_query_gate_meta_slots: str = "",
    scl_en_para_num_variants: int = 3,
    intra_epoch_eval_steps: int = 0,
    max_updates_per_epoch: int = 0,
    simu_threshold_ratio: float = 0.3,
    scu_compose: str = "harden_match",
    masked_column_adamw: bool = False,
    paper_strict: bool = True,
    paper_base_questions: bool = False,
    epoch_end_callback=None,
    step_observer=None,
    phase_b_views: Optional[Dict[Tuple[str, str], Tuple[Tuple[str, str], ...]]] = None,
    phase_b_max_seq_length: Optional[int] = None,
    epoch2_learning_rate: Optional[float] = None,
    evaluate_initial_model: bool = False,
    save_full_model: bool = True,
    active_indices_evaluator=None,
    cycle_retain_across_epochs: bool = False,
    scl_active_union: bool = False,
    scl_shared_answer_alpha: float = 0.0,
    scl_shared_answer_overlap: float = 0.5,
    scl_shared_forget_boost: float = 1.0,
    scl_margin_all_distractors: bool = False,
    layer_range: Optional[Tuple[int, int]] = None,
    scl_relocalize_every: int = 1,
):
    """FaithUn KLUE directly on pretrained model (no LoRA adapters).

    Loads the raw pretrained model, runs the paper-aligned KLUE/QL-KLUE
    loop on FFN down_proj weights, saves as full model.

    Args:
        model_path:  pretrained model path (HF model or local snapshot)
        output_path: output directory for the modified full model
        tokenizer:   HF tokenizer
        forget_qa:   list of (question, answer) tuples from FaithUn forget split
        retain_qa:   list of (question, answer) tuples from FaithUn retain split
        soft_coverage: None | \"freq_cont\" | \"freq_perfact\" | \"freq_inv\" | \"exclusive\" |
          \"mcqa_min\" | \"mcqa_holdout\" | \"mcqa_support_only\" | \"learned_gate\" | \"cross_query_gate\" | \"dual\" | \"score_mean\" |
          \"union\" | \"intersect\" | \"cov_diff\" | \"support_imp\" | \"simu_crit\" | \"simu_scu\"
        scl_query_mode: \"prefix\" | \"diverse\" (wording+language neighbors)
        scl_gate_power: raise soft frequency to this power (γ≥1 sharpens)
        scl_harden: if True, hard top-k after soft ranking
        scl_multi_route: if True (SCL), GAret forget uses SCL neighbor queries
        scl_route_strategy: \"sample\" (1 random route/fact) | \"all\" (mean over routes)
        scl_dataset_alts: optional {q: [alt_q, ...]} from FaithUn forget multi-Q
        scl_layer_cs_thr / scl_agree_thr: SCU-Dual CS-on-support / agree thresholds
        scl_mcqa_forget: if True, ascend CE of correct option under FaithUn MCQA prompt
        scl_train_canonical: keep query variants for localization, but use canonical
          question-answer CE for the downstream forget update
        scl_forget_options: {question: false_options} for scl_mcqa_forget / MCQA early-stop
        early_stop_metric: \"generate\" (open-QA proxy) or \"mcqa\" (FaithUn Eq.1 UA)
        scl_forget_exclude_base: GAret forget CE on SCL neighbors only (official UA unseen)
        scl_early_stop_query: auto|base|en_rephrase — in-loop UA/active/early-stop questions.
          auto → en_rephrase when exclude_base, else canonical hop1_unlearn.
        scl_retain_gate: shared (forget+retain × g) | none (retain ungated) | complement (retain × (1-g)).
        scl_mcqa_distractor_weight: contrastive distractor CE weight; 0 disables it.
        scl_mcqa_retain: use the FaithUn MCQA prompt for retain CE.
        scl_mcqa_exact_ranking: use FaithUn's exact three-option ranking CE
          for both forget and retain, rather than correct-option-only CE.
        scl_forbidden_queries: hop1_test strings blocked from generated EN paraphrases.
        simu_threshold_ratio: SIMU critical-neuron threshold t in Att > t·max
        scu_compose: SCU component strength policy (raw|lift|harden_match|harden_frac)
        scl_relocalize_every: re-run localization every k epochs (1 = every epoch);
          between relocalizations the mask is frozen while parameter updates continue.
        * (all other args same as weight_klue_paper)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    distractor_weight = float(scl_mcqa_distractor_weight)

    # Shared-answer suppression removes columns that serve a same-answer retain
    # fact, which shrinks the forget column set and can weaken forgetting.  To
    # keep UA from rebounding, allow an explicit forget-strength boost that only
    # applies when the suppression term is actually active.
    if float(scl_shared_answer_alpha) != 0.0 and float(scl_shared_forget_boost) != 1.0:
        forget_weight = float(forget_weight) * float(scl_shared_forget_boost)
        print(
            f"shared-answer suppression active: forget_weight boosted "
            f"{float(scl_shared_forget_boost):.4f}x → {float(forget_weight):.4f}"
        )

    # Selector-only ablation protocol.  These three methods are compared with
    # the same downstream unlearning procedure; only their neuron score is
    # allowed to differ.  The canonical FaithUn evaluation question is never
    # permitted on the forget side.  KLUE localizes on q1; MCQA-min keeps its
    # base-free multi-query localization.  Parameter updates, active filtering,
    # and early stopping use the first English paraphrase q1 for both methods.
    # This is intentionally not configurable, preventing an omitted CLI flag
    # from silently leaking official base-UA questions into training.  The
    # cross-query Gate already follows its own base-free protocol.
    selector_ablation_aligned = bool(
        paper_strict
        and not paper_base_questions
        and not ql
        and not arc
        and not shuffle_mask
        and soft_coverage in (None, "mcqa_min_klue", "learned_gate_klue")
    )
    if selector_ablation_aligned:
        overridden = []
        if not scl_forget_exclude_base:
            overridden.append("exclude_base→true(q1)")
        if str(scl_early_stop_query or "auto").strip().lower() != "en_rephrase":
            overridden.append("early_stop_query→en_rephrase(q1)")
        if not recompute_mask_each_epoch:
            overridden.append("fixed_mask→dynamic")
        if not scl_global_topk:
            overridden.append("topk→global")
        requested_retain_gate = str(scl_retain_gate or "shared").strip().lower()
        allow_selector_complement = bool(
            scl_selector_allow_complement and requested_retain_gate == "complement"
        )
        if requested_retain_gate != "shared" and not allow_selector_complement:
            overridden.append("retain_gate→shared")
        if str(scl_route_strategy or "sample").strip().lower() != "en":
            overridden.append("route_strategy→en(q1)")
        if scl_train_canonical:
            overridden.append("train_canonical→false(q1)")
        if scl_multi_route:
            overridden.append("explicit_multi_route→false")
        scl_forget_exclude_base = True
        scl_early_stop_query = "en_rephrase"
        scl_train_canonical = False
        scl_route_strategy = "en"
        recompute_mask_each_epoch = True
        scl_global_topk = True
        scl_retain_gate = "complement" if allow_selector_complement else "shared"
        scl_multi_route = False
        if overridden:
            print(
                "selector-ablation alignment overrides: "
                + ", ".join(overridden)
            )
        print(
            "selector-ablation protocol: base-free localization + q1-only "
            "forget update + q1 early-stop; official base unseen + "
            f"dynamic global top-k + {scl_retain_gate} retain gate"
        )

    _scl_modes = (
        "freq_cont", "freq_perfact", "klue_perfact", "freq_inv", "exclusive", "mcqa_min", "mcqa_min_klue", "mcqa_holdout", "mcqa_support_only", "ql_coverage", "ql_ratio", "ql_ratio_soft", "ql_quorum", "ql_anchored", "learned_gate", "learned_gate_klue", "cross_query_gate", "dual", "score_mean", "cas",
        "union", "intersect", "cov_diff", "support_imp", "simu_crit", "simu_scu",
        "topk_scu",
    )
    if soft_coverage in _scl_modes:
        mr = f"+MR/{scl_route_strategy}" if (scl_multi_route or scl_forget_exclude_base) else ""
        if scl_forget_exclude_base:
            mr = f"{mr}+nobase" if mr else "+nobase"
        if soft_coverage == "dual":
            gate_tag = f"dual/cs≥{scl_layer_cs_thr:g}/agree≥{scl_agree_thr:.2f}"
        elif soft_coverage == "score_mean":
            gate_tag = "score_mean"
        elif soft_coverage == "cas":
            gate_tag = "cas"
        elif soft_coverage == "support_imp":
            gate_tag = "support_imp"
        elif soft_coverage == "union":
            gate_tag = "union"
        elif soft_coverage == "intersect":
            gate_tag = "intersect"
        elif soft_coverage == "freq_inv":
            gate_tag = "freq_inv" + ("/harden" if scl_harden else "/soft")
        elif soft_coverage == "exclusive":
            gate_tag = "exclusive/xor"
        elif soft_coverage == "mcqa_min":
            gate_tag = "mcqa_min"
        elif soft_coverage == "mcqa_min_klue":
            gate_tag = "mcqa_min_klue_dynamic"
        elif soft_coverage == "mcqa_holdout":
            gate_tag = "mcqa_holdout"
        elif soft_coverage == "mcqa_support_only":
            gate_tag = "mcqa_support_only/q3-unseen"
        elif soft_coverage == "ql_coverage":
            gate_tag = "ql_coverage_dynamic"
        elif soft_coverage in ("ql_ratio", "ql_ratio_soft"):
            gate_tag = f"{soft_coverage}_dynamic"
        elif soft_coverage == "ql_quorum":
            gate_tag = "ql_quorum_dynamic"
        elif soft_coverage == "ql_anchored":
            gate_tag = "ql_anchored_dynamic"
        elif soft_coverage == "learned_gate":
            gate_tag = f"learned_gate/steps={int(learned_gate_steps)}"
        elif soft_coverage == "learned_gate_klue":
            gate_tag = (
                f"learned_gate_klue/steps={int(learned_gate_steps)}"
                f"+effect={int(learned_gate_effect_steps)}"
            )
        elif soft_coverage == "cross_query_gate":
            gate_tag = (
                f"cross_query_gate/q{int(cross_query_gate_holdout_slot) + 1}-holdout"
                f"+effect={int(learned_gate_effect_steps)}"
            )
        elif soft_coverage == "freq_perfact":
            gate_tag = "freq_perfact"
        elif soft_coverage == "klue_perfact":
            gate_tag = "klue_perfact_dynamic"
        elif soft_coverage == "cov_diff":
            gate_tag = "cov_diff"
        elif soft_coverage == "simu_crit":
            gate_tag = f"simu_crit/t={float(simu_threshold_ratio):.2f}"
        elif soft_coverage == "simu_scu":
            gate_tag = (
                f"simu_scu/t={float(simu_threshold_ratio):.2f}"
                f"/compose={scu_compose or 'harden_match'}"
            )
        elif soft_coverage == "topk_scu":
            gate_tag = f"topk_scu/compose={scu_compose or 'harden_frac'}"
        else:
            gate_tag = "harden" if scl_harden else "soft"
        if scl_mcqa_forget:
            gate_tag = f"{gate_tag}+mcqa"
        if distractor_weight > 0:
            gate_tag = f"{gate_tag}+contrast{distractor_weight:g}"
        if scl_mcqa_retain:
            gate_tag = f"{gate_tag}+retain-mcqa"
        if scl_mcqa_exact_ranking:
            gate_tag = f"{gate_tag}+exact-rank"
        elif scl_mcqa_retain_exact_ranking:
            gate_tag = f"{gate_tag}+retain-exact-rank"
        tag = (
            f"SCL-FaithUn[{scl_query_mode}|γ={scl_gate_power}"
            f"|{gate_tag}{mr}]"
        )
    elif arc:
        tag = "ARC-FaithUn"
    elif ql:
        tag = "KLUE-FaithUn-QL"
    else:
        tag = "KLUE-FaithUn"
    if soft_coverage not in _scl_modes:
        if scl_mcqa_forget:
            tag = f"{tag}[+mcqa]"
        if distractor_weight > 0:
            tag = f"{tag}[+contrast={distractor_weight:g}]"
        if scl_mcqa_retain:
            tag = f"{tag}[+retain-mcqa]"
        if scl_mcqa_exact_ranking:
            tag = f"{tag}[+exact-rank]"
        elif scl_mcqa_retain_exact_ranking:
            tag = f"{tag}[+retain-exact-rank]"
    if scl_forget_exclude_base or scl_multi_route:
        tag = f"{tag}[+MR/{scl_route_strategy}{'+nobase' if scl_forget_exclude_base else ''}]"
    _rg = str(scl_retain_gate or "shared").strip().lower()
    if _rg not in ("shared", "none", "complement"):
        raise ValueError(f"scl_retain_gate must be shared|none|complement, got {scl_retain_gate!r}")
    if scl_active_union and (
        soft_coverage != "mcqa_min_klue" or early_stop_metric != "mcqa"
    ):
        raise ValueError(
            "scl_active_union requires mcqa_min_klue with MCQA active filtering"
        )
    exact_forget_ranking = bool(scl_mcqa_exact_ranking)
    exact_retain_ranking = bool(
        scl_mcqa_exact_ranking or scl_mcqa_retain_exact_ranking
    )
    if scl_gradient_conflict and _rg != "shared":
        raise ValueError("scl_gradient_conflict currently requires scl_retain_gate=shared")
    grad_ratio_cap = float(scl_forget_grad_ratio_cap)
    if grad_ratio_cap < 0:
        raise ValueError("scl_forget_grad_ratio_cap must be >= 0")
    if grad_ratio_cap > 0 and _rg != "shared":
        raise ValueError("scl_forget_grad_ratio_cap currently requires scl_retain_gate=shared")
    if scl_mcqa_exact_ranking and not (scl_mcqa_forget and scl_mcqa_retain):
        raise ValueError(
            "scl_mcqa_exact_ranking requires both scl_mcqa_forget and "
            "scl_mcqa_retain so the two objectives use the same metric"
        )
    if scl_mcqa_exact_ranking and distractor_weight > 0:
        raise ValueError(
            "scl_mcqa_exact_ranking already includes both distractor options; "
            "set scl_mcqa_distractor_weight=0"
        )
    if scl_mcqa_exact_ranking and (
        not scl_forget_options or not scl_retain_options
    ):
        raise ValueError(
            "scl_mcqa_exact_ranking requires false-option tables for both "
            "forget and retain examples"
        )
    if scl_mcqa_retain_exact_ranking and not scl_mcqa_retain:
        raise ValueError(
            "scl_mcqa_retain_exact_ranking requires --scl_mcqa_retain"
        )
    if scl_mcqa_retain_exact_ranking and not scl_retain_options:
        raise ValueError(
            "scl_mcqa_retain_exact_ranking requires retain false-option tables"
        )
    if distractor_weight < 0:
        raise ValueError("scl_mcqa_distractor_weight must be >= 0")
    if distractor_weight > 0 and not scl_mcqa_forget:
        raise ValueError("scl_mcqa_distractor_weight > 0 requires --scl_mcqa_forget")
    if distractor_weight > 0 and soft_coverage not in (
        None, "klue_perfact", "mcqa_min_klue", "mcqa_support_only", "ql_coverage", "ql_ratio", "ql_ratio_soft", "ql_quorum", "ql_anchored", "cross_query_gate"
    ):
        raise ValueError(
            "The MCQA contrastive ablation is scoped to strict pooled KLUE, "
            "--kluepaper_per_fact_mask, or dynamic MCQA-min localization"
        )
    if scl_mcqa_retain and soft_coverage not in (
        None, "klue_perfact", "mcqa_min_klue", "mcqa_support_only", "ql_coverage", "ql_ratio", "ql_ratio_soft", "ql_quorum", "ql_anchored", "cross_query_gate"
    ):
        raise ValueError(
            "The retain-side MCQA ablation is scoped to strict pooled KLUE, "
            "--kluepaper_per_fact_mask, or dynamic MCQA-min localization"
        )
    strict_plain_klue = bool(
        paper_strict and not ql and not arc and soft_coverage is None
    )
    if strict_plain_klue and not recompute_mask_each_epoch:
        raise ValueError(
            "Strict FaithUn KLUE recomputes the active set and localization "
            "mask each epoch. Remove --kluepaper_fixed_mask, or pass "
            "--kluepaper_legacy_method to replay the historical approximation."
        )
    if _rg == "none":
        tag = f"{tag}[+retopen]"
    elif _rg == "complement":
        tag = f"{tag}[+ret1-g]"
    if scl_gradient_conflict:
        tag = f"{tag}[+pcgrad-neuron]"
    if grad_ratio_cap > 0:
        tag = f"{tag}[+fgcap={grad_ratio_cap:g}]"
    if scl_train_canonical:
        tag = f"{tag}[+train-canonical]"
    print(
        f"{tag}: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  α={superfic_alpha}  N={n_mismatch}  "
        f"λ_f={forget_weight} λ_r={retain_weight}"
        + (f"  CS≥{cs_threshold:.2f}" if ql else "")
        + (f"  soft={soft_coverage}" if soft_coverage else "")
        + ("  multi_route" if (scl_multi_route or scl_forget_exclude_base) else "")
        + f"  retain_gate={_rg}"
        + f"  early={early_stop_metric}≤{early_stop_ua}"
    )

    if phase_b_views is not None:
        if soft_coverage not in ("ql_coverage", "ql_ratio", "ql_ratio_soft") or not scl_train_canonical or not scl_mcqa_forget or distractor_weight <= 0:
            raise ValueError("Phase B views require canonical contrastive QL-Coverage or QL-Ratio")
        if set(phase_b_views) != set(forget_qa) or any(
            not routes or routes[0] != fact or any(answer != fact[1] for _, answer in routes)
            for fact, routes in phase_b_views.items()
        ):
            raise ValueError("Expected canonical-answer Phase B routes for every fact")

    # Load raw pretrained model (no adapter)
    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    base = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only,
                                                torch_dtype=torch.bfloat16)
    base.config.use_cache = False
    base.to(device)
    model = base  # no PeftModel wrapping

    if evaluate_initial_model:
        if epoch_end_callback is None:
            raise ValueError("evaluate_initial_model requires an evaluation callback")
        epoch_end_callback(0, model, tokenizer, {"epoch_updates": 0, "total_updates": 0})

    use_multi_route = bool(scl_multi_route or scl_forget_exclude_base)
    _esq = str(scl_early_stop_query or "auto").strip().lower()
    use_meta_val_stop = _esq == "meta_val"
    if _esq == "en_rephrase" or use_meta_val_stop:
        use_en_stop = True
    elif _esq == "base":
        use_en_stop = False
    elif _esq == "auto":
        use_en_stop = bool(scl_forget_exclude_base)
    else:
        raise ValueError(
            f"scl_early_stop_query must be auto|base|en_rephrase|meta_val, "
            f"got {scl_early_stop_query!r}"
        )
    need_neighbor_cache = bool(
        use_multi_route
        or (soft_coverage in _scl_modes and soft_coverage != "klue_perfact")
        or use_en_stop
    )

    if need_neighbor_cache and scl_query_mode in ("tofu_six_views", "tofu_reviewed"):
        if soft_coverage not in ("ql_coverage", "ql_ratio", "ql_ratio_soft"):
            raise ValueError("Frozen TOFU six-view localization requires QL-Coverage or QL-Ratio")
        alternatives = scl_dataset_alts or {}
        blocked = {_scl_norm_q(question) for question in (scl_forbidden_queries or [])}
        routes = {}
        for question, _ in forget_qa:
            question = question.strip()
            views = alternatives.get(question, ())
            normalized = {_scl_norm_q(view) for view in views}
            if (not views or (scl_query_mode == "tofu_six_views" and len(views) != 6)
                    or len(normalized) != len(views) or normalized & (blocked | {_scl_norm_q(question), ""})):
                raise ValueError(f"Invalid frozen TOFU Phase A views for {question!r}")
            routes[question] = list(views)
        _SCL_DIVERSE_CACHE.clear()
        _SCL_DIVERSE_CACHE.update(routes)
        print(f"  TOFU Phase A: loaded frozen noncanonical views for {len(routes)} facts", flush=True)
    elif need_neighbor_cache and scl_query_mode == "multilingual":
        print(f"{tag}: loading gold multilingual neighbors (zh/de/ru, no generate)...")
        _setup_scl_multilingual_cache(
            [q for q, _ in forget_qa],
            gold_neighbors=scl_dataset_alts,
        )
    elif need_neighbor_cache and scl_query_mode == "diverse":
        print(f"{tag}: building SCL diverse query cache (EN/ZH/ES + dataset alts)...")
        _setup_scl_diverse_cache(
            model,
            tokenizer,
            [q for q, _ in forget_qa],
            device,
            dataset_alts=scl_dataset_alts,
        )
    elif need_neighbor_cache and scl_query_mode == "en_para":
        n_en_variants = max(3, int(scl_en_para_num_variants))
        print(
            f"{tag}: building SCL English-paraphrase cache "
            f"({n_en_variants} EN wordings, no ZH/ES)..."
        )
        _setup_scl_en_para_cache(
            model,
            tokenizer,
            [q for q, _ in forget_qa],
            device,
            dataset_alts=scl_dataset_alts,
            forbidden_questions=scl_forbidden_queries,
            num_variants=n_en_variants,
        )

    # MCQA distractors belong to a fact, not to one surface wording.  Register
    # the same options for every cached query variant so support-query training
    # remains genuinely contrastive instead of silently falling back to plain
    # answer CE when a paraphrase does not contain the canonical question.
    if scl_forget_options and need_neighbor_cache:
        expanded_forget_options = dict(scl_forget_options)
        for q, _a in forget_qa:
            options = scl_forget_options.get(q) or scl_forget_options.get((q or "").strip())
            if options is None:
                continue
            for variant in _klue_scl_query_variants((q or "").strip(), mode=scl_query_mode):
                expanded_forget_options[(variant or "").strip()] = list(options)
        scl_forget_options = expanded_forget_options

    # Train only FFN down_proj (optionally restricted to a layer range).
    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n) and _klue_layer_in_range(n, layer_range)
    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trainable = [p for _n, p in named_trainable]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable FFN down_proj parameters.")
    if layer_range is not None:
        active_layers = sorted({
            _klue_layer_index_from_name(n)
            for n, _ in named_trainable
            if _klue_layer_index_from_name(n) is not None
        })
        print(
            f"{tag}: layer_range={layer_range[0]}..{layer_range[1]} → "
            f"trainable layers={active_layers}"
        )
    # Every method in this routine is a masked FFN-column update.  Ordinary
    # AdamW would still apply decoupled weight decay and stale momentum to
    # zero-gradient columns, so using it would violate the declared neuron
    # budget.  Keep optimizer support identical to the effective step mask for
    # all KLUE/Gate variants, not only when a memory flag is supplied.
    use_masked_optimizer = True
    cpu_state_mode = soft_coverage == "klue_perfact" or _rg != "shared"
    optimizer = _MaskedColumnAdamW(
        named_trainable,
        lr=lr,
        state_device="cpu" if cpu_state_mode else "cuda",
        chunk_columns=128,
    )
    requested_reason = "explicit" if masked_column_adamw else "support isolation"
    placement = "CPU-state/chunked" if cpu_state_mode else "GPU-state"
    print(
        f"{tag}: optimizer=masked-column AdamW "
        f"({requested_reason}; {placement})"
    )
    # When base questions are excluded, do not silently reintroduce them as
    # forget-side mismatch prompts during KLUE localization.  Retain questions
    # are not evaluation targets and remain valid mismatch controls.
    mismatch_forget_q = [
        _scl_en_rephrase_question(q, mode=scl_query_mode)
        if scl_forget_exclude_base else q
        for q, _ in forget_qa
    ]
    mismatch_pool_q = mismatch_forget_q + [q for q, _ in retain_qa]
    ffn_masks: Dict[str, torch.Tensor] = {}
    per_fact_param_masks: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    mcqa_route_gates: List[Dict[str, torch.Tensor]] = []
    mcqa_train_slots: List[int] = []
    gate_meta_slots = [
        int(part.strip())
        for part in str(cross_query_gate_meta_slots or "").split(",")
        if part.strip()
    ]

    if soft_coverage in ("learned_gate", "cross_query_gate"):
        if float(learned_gate_meta_retain) != 1.0:
            print(
                "learned_gate: --learned_gate_meta_retain is deprecated and ignored; "
                "using the original MCQA-min --scl_mcqa_lambda instead"
            )
        learned_module_gates, mcqa_train_slots = _learn_mcqa_min_shared_gate(
            model, tokenizer, forget_qa, retain_qa,
            scl_forget_options, scl_retain_options,
            device, max_seq_length, batch_size, top_frac,
            scl_query_mode, float(scl_mcqa_lambda),
            steps=learned_gate_steps, lr=learned_gate_lr,
            temperature=learned_gate_temperature,
            teacher_temperature=learned_gate_teacher_temperature,
            budget_weight=learned_gate_budget_weight,
            rank_weight=learned_gate_rank_weight,
            hidden_dim=learned_gate_hidden_dim,
            harden=learned_gate_harden, seed=seed,
            output_path=output_path,
            checkpoint_path=learned_gate_checkpoint,
            effect_steps=learned_gate_effect_steps,
            effect_lr=learned_gate_effect_lr,
            effect_weight=learned_gate_effect_weight,
            effect_imitation_weight=learned_gate_effect_imitation_weight,
            effect_imitation_final_weight=learned_gate_effect_imitation_final_weight,
            effect_retain_weight=learned_gate_effect_retain_weight,
            effect_candidate_frac=learned_gate_effect_candidate_frac,
            effect_max_samples=learned_gate_effect_max_samples,
            effect_inner_forget_weight=forget_weight,
            effect_inner_retain_weight=retain_weight,
            effect_use_mcqa_forget=scl_mcqa_forget,
            effect_use_mcqa_retain=scl_mcqa_retain,
            effect_use_mcqa_exact_ranking=scl_mcqa_exact_ranking,
            effect_use_mcqa_retain_exact_ranking=scl_mcqa_retain_exact_ranking,
            effect_distractor_weight=distractor_weight,
            effect_gradient_conflict=scl_gradient_conflict,
            effect_forget_grad_ratio_cap=grad_ratio_cap,
            effect_train_canonical=scl_train_canonical,
            global_topk=bool(scl_global_topk),
            residual_scale=learned_gate_residual_scale,
            residual_boundary_frac=learned_gate_residual_boundary_frac,
            query_budgeted_compose=bool(learned_gate_query_budgeted_compose),
            generalization_holdout_slot=(
                int(cross_query_gate_holdout_slot)
                if soft_coverage == "cross_query_gate" else None
            ),
            meta_train_facts=int(cross_query_gate_meta_train_facts),
            meta_val_facts=int(cross_query_gate_meta_val_facts),
            meta_query_slots=gate_meta_slots,
        )
        ffn_masks = _klue_remap_module_masks_to_params(model, learned_module_gates)
        # Keep MCQA-min's route schedule and downstream optimizer unchanged.  All
        # routes use the same learned robust mask, exactly like train_on_robust.
        mcqa_route_gates = [ffn_masks for _ in mcqa_train_slots]
        if soft_coverage == "cross_query_gate":
            # Freeze the learned scorer/mask for the formal unlearning run.
            # Re-fitting it every epoch would repeatedly expose the meta-train
            # holdout wording and would no longer be a clean unseen-query test.
            recompute_mask_each_epoch = False

    if soft_coverage == "freq_perfact":
        by_q, _mean_f, union_g = _klue_per_fact_query_freq_masks(
            model,
            tokenizer,
            forget_qa,
            device,
            max_seq_length,
            batch_size,
            mismatch_pool_q,
            superfic_alpha,
            n_mismatch,
            seed,
            top_frac,
            scl_query_mode=scl_query_mode,
            scl_forget_exclude_base=bool(scl_forget_exclude_base),
            scl_gate_power=scl_gate_power,
            scl_harden=scl_harden,
        )
        per_fact_param_masks = {
            q: _klue_remap_module_masks_to_params(model, m) for q, m in by_q.items()
        }
        ffn_masks = _klue_remap_module_masks_to_params(model, union_g)
        recompute_mask_each_epoch = False
        print(
            f"{tag}: per-fact gates frozen  n={len(per_fact_param_masks)}  "
            f"retain=union-of-supports  (no pooled I-score)"
        )
        for n, m in ffn_masks.items():
            print(
                f"  retain_union[{n}]: sum={float(m.sum().item()):.1f}/{m.numel()} "
                f"mean={float(m.float().mean().item()):.4f}"
            )

    stop_metric = str(early_stop_metric or "generate").strip().lower()
    if stop_metric not in ("generate", "mcqa"):
        raise ValueError(f"early_stop_metric must be generate|mcqa, got {early_stop_metric!r}")
    if stop_metric == "mcqa" and not scl_forget_options:
        print(f"{tag}: early_stop_metric=mcqa but no forget options → falling back to generate")
        stop_metric = "generate"

    ffn_soft_weights = {}
    active_forget_qa = forget_qa
    active_forget_options = scl_forget_options
    if use_en_stop:
        active_forget_qa, active_forget_options, n_same = _scl_pack_en_rephrase_eval(
            forget_qa, scl_forget_options, scl_query_mode
        )
        print(
            f"{tag}: in-loop UA/active/early-stop on EN rephrase "
            f"(n={len(active_forget_qa)}, same_as_orig={n_same}; "
            f"canonical hop1_unlearn unused until final eval)"
        )
    stop_forget_qa = active_forget_qa
    stop_forget_options = active_forget_options
    stop_qtag = "en_rephrase" if use_en_stop else "base"
    if use_meta_val_stop:
        n_train = (
            int(cross_query_gate_meta_train_facts)
            if int(cross_query_gate_meta_train_facts) > 0
            else int(learned_gate_effect_max_samples)
        )
        _meta_train, meta_val, _strict_test = _gate_fact_split(
            len(forget_qa), n_train, int(cross_query_gate_meta_val_facts), seed + 1701
        )
        meta_slots = gate_meta_slots or [int(cross_query_gate_holdout_slot)]
        stop_forget_qa, stop_forget_options = _scl_pack_slot_eval(
            forget_qa,
            scl_forget_options,
            mode=scl_query_mode,
            fact_indices=meta_val,
            slots=meta_slots,
        )
        if not stop_forget_qa:
            raise ValueError("meta_val early stop requires non-empty validation facts and slots")
        stop_qtag = f"meta_val/facts={len(meta_val)}/slots={meta_slots}"
        print(
            f"{tag}: early-stop/model-selection uses only disjoint meta-validation "
            f"queries ({stop_qtag}, n={len(stop_forget_qa)}); official UA/UA‡ stay unseen"
        )

    def _set_optimizer_lr(new_lr: float) -> None:
        if hasattr(optimizer, "lr"):
            optimizer.lr = float(new_lr)
        for group in getattr(optimizer, "param_groups", []):
            group["lr"] = float(new_lr)

    current_optimizer_lr = float(lr)
    total_optimizer_updates = 0
    retain_cursor = 0
    stop_inside_epoch = False

    from itertools import count

    epoch_indices = count() if num_epochs is None else range(num_epochs)
    epoch_limit = "unbounded" if num_epochs is None else str(num_epochs)
    for epoch in epoch_indices:
        if epoch2_learning_rate is not None and epoch in (1, 2):
            optimizer.lr = epoch2_learning_rate if epoch == 1 else lr
            print(f"{tag}: epoch {epoch + 1} learning_rate={optimizer.lr:g}", flush=True)
        # Localization decoupling: re-run the selector every k epochs and keep
        # the mask frozen in between, while parameter updates continue every step.
        relocalize = (not ffn_masks) or (
            recompute_mask_each_epoch
            and (int(scl_relocalize_every) <= 1 or epoch % int(scl_relocalize_every) == 0)
        )
        # In-loop UA: EN rephrase when exclude_base, else canonical hop1_unlearn.
        # loc/CE still key off forget_qa originals to look up neighbor cache.
        gen_idx = []
        for i, (q, a) in enumerate(active_forget_qa):
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                gen_idx.append(i)
        ua_gen = len(gen_idx) / max(1, len(active_forget_qa))

        ua_mcqa = None
        mcqa_idx: List[int] = []
        if active_forget_options:
            ua_mcqa, mcqa_idx = _faithun_mcqa_forget_status(
                model, tokenizer, active_forget_qa, active_forget_options, device, eval_seed=42
            )

        active_idx = _faithun_active_indices(
            gen_idx, mcqa_idx, stop_metric, union=scl_active_union
        )
        if scl_active_union:
            print(
                f"ACTIVE_UNION epoch={epoch+1} generation={len(gen_idx)} "
                f"mcqa={len(mcqa_idx)} union={len(active_idx)} "
                f"generation_only={len(set(gen_idx) - set(mcqa_idx))}"
            )

        if active_indices_evaluator is not None:
            active_ua, active_idx = active_indices_evaluator(model)
            print(f"ACTIVE_V4 epoch={epoch + 1} UA={active_ua:.2%} active={len(active_idx)}", flush=True)

        stop_gen_idx = [
            i for i, (q, a) in enumerate(stop_forget_qa)
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length)
        ]
        stop_ua_gen = len(stop_gen_idx) / max(1, len(stop_forget_qa))
        stop_ua_mcqa = None
        if stop_forget_options:
            stop_ua_mcqa, _ = _faithun_mcqa_forget_status(
                model, tokenizer, stop_forget_qa, stop_forget_options, device, eval_seed=42
            )
        ua = float(stop_ua_mcqa if stop_metric == "mcqa" and stop_ua_mcqa is not None else stop_ua_gen)

        mcqa_s = f"{stop_ua_mcqa:.3f}" if stop_ua_mcqa is not None else "n/a"
        print(
            f"{tag} epoch {epoch+1}/{epoch_limit}: "
            f"UA(gen/{stop_qtag})={stop_ua_gen:.3f}  UA(mcqa/{stop_qtag})={mcqa_s}  "
            f"stop_on={stop_metric}/{stop_qtag}={ua:.3f}  active={len(active_idx)}"
        )
        if 0 < float(early_stop_ua) and ua <= float(early_stop_ua):
            print(
                f"{tag}: early stop ({stop_metric} UA={ua:.3f} ≤ {early_stop_ua})  "
                f"[paper: MCQA UA≤0.33]"
            )
            break
        if (
            float(adaptive_lr_threshold) > float(early_stop_ua) > 0
            and float(adaptive_lr) > 0
            and ua <= float(adaptive_lr_threshold)
        ):
            span = max(float(adaptive_lr_threshold) - float(early_stop_ua), 1e-8)
            progress = max(0.0, min(1.0, (ua - float(early_stop_ua)) / span))
            desired_lr = max(float(adaptive_min_lr), float(adaptive_lr) * progress)
            if abs(desired_lr - current_optimizer_lr) > 1e-15:
                _set_optimizer_lr(desired_lr)
                current_optimizer_lr = desired_lr
                print(
                    f"{tag}: adaptive LR={desired_lr:.3e} at {stop_metric} UA={ua:.3f} "
                    f"(target={float(early_stop_ua):.3f}, threshold={float(adaptive_lr_threshold):.3f})"
                )
        if not active_idx:
            print(f"{tag}: active empty → using all forget samples")
            active_idx = list(range(len(forget_qa)))

        active_qa = [forget_qa[i] for i in active_idx]

        if (
            soft_coverage == "cross_query_gate"
            and epoch > 0
            and int(cross_query_gate_refresh_epochs) > 0
            and epoch % int(cross_query_gate_refresh_epochs) == 0
        ):
            gate_checkpoint = os.path.join(output_path, "learned_gate.pt")
            if not os.path.isfile(gate_checkpoint):
                gate_checkpoint = None
            learned_module_gates, mcqa_train_slots = _learn_mcqa_min_shared_gate(
                model,
                tokenizer,
                forget_qa,
                retain_qa,
                scl_forget_options,
                scl_retain_options,
                device,
                max_seq_length,
                batch_size,
                top_frac,
                scl_query_mode,
                float(scl_mcqa_lambda),
                steps=0,
                lr=learned_gate_lr,
                temperature=learned_gate_temperature,
                teacher_temperature=learned_gate_teacher_temperature,
                budget_weight=learned_gate_budget_weight,
                rank_weight=learned_gate_rank_weight,
                hidden_dim=learned_gate_hidden_dim,
                harden=learned_gate_harden,
                seed=seed + epoch,
                output_path=output_path,
                checkpoint_path=gate_checkpoint,
                effect_steps=learned_gate_effect_steps,
                effect_lr=learned_gate_effect_lr,
                effect_weight=learned_gate_effect_weight,
                effect_imitation_weight=learned_gate_effect_imitation_weight,
                effect_imitation_final_weight=learned_gate_effect_imitation_final_weight,
                effect_retain_weight=learned_gate_effect_retain_weight,
                effect_candidate_frac=learned_gate_effect_candidate_frac,
                effect_max_samples=learned_gate_effect_max_samples,
                effect_inner_forget_weight=forget_weight,
                effect_inner_retain_weight=retain_weight,
                effect_use_mcqa_forget=scl_mcqa_forget,
                effect_use_mcqa_retain=scl_mcqa_retain,
                effect_use_mcqa_exact_ranking=scl_mcqa_exact_ranking,
                effect_use_mcqa_retain_exact_ranking=scl_mcqa_retain_exact_ranking,
                effect_distractor_weight=distractor_weight,
                effect_gradient_conflict=scl_gradient_conflict,
                effect_forget_grad_ratio_cap=grad_ratio_cap,
                effect_train_canonical=scl_train_canonical,
                global_topk=bool(scl_global_topk),
                residual_scale=learned_gate_residual_scale,
                residual_boundary_frac=learned_gate_residual_boundary_frac,
                query_budgeted_compose=bool(learned_gate_query_budgeted_compose),
                generalization_holdout_slot=int(cross_query_gate_holdout_slot),
                meta_train_facts=int(cross_query_gate_meta_train_facts),
                meta_val_facts=int(cross_query_gate_meta_val_facts),
                meta_query_slots=gate_meta_slots,
            )
            ffn_masks = _klue_remap_module_masks_to_params(model, learned_module_gates)
            mcqa_route_gates = [ffn_masks for _ in mcqa_train_slots]
            print(
                f"{tag}: refreshed cross-query Gate outcome utility on current model "
                f"(epoch={epoch + 1}, every={int(cross_query_gate_refresh_epochs)})"
            )
        elif (
            soft_coverage in ("learned_gate", "learned_gate_klue")
            and recompute_mask_each_epoch
            and (epoch > 0 or soft_coverage == "learned_gate_klue")
        ):
            # KLUE-style dynamic localization.  The historical learned_gate
            # refreshes evidence with a frozen scorer; learned_gate_klue also
            # retrains the scorer so it can improve on the manual formula while
            # leaving KLUE's downstream parameter update unchanged.
            strict_gate_klue = soft_coverage == "learned_gate_klue"
            gate_checkpoint = os.path.join(output_path, "learned_gate.pt")
            if not os.path.isfile(gate_checkpoint):
                gate_checkpoint = None
            learned_module_gates, mcqa_train_slots = _learn_mcqa_min_shared_gate(
                model,
                tokenizer,
                active_qa,
                retain_qa,
                scl_forget_options,
                scl_retain_options,
                device,
                max_seq_length,
                batch_size,
                top_frac,
                scl_query_mode,
                float(scl_mcqa_lambda),
                steps=learned_gate_steps if strict_gate_klue else 0,
                lr=learned_gate_lr,
                temperature=learned_gate_temperature,
                teacher_temperature=learned_gate_teacher_temperature,
                budget_weight=learned_gate_budget_weight,
                rank_weight=learned_gate_rank_weight,
                hidden_dim=learned_gate_hidden_dim,
                harden=learned_gate_harden,
                seed=seed + epoch,
                output_path=output_path if strict_gate_klue else None,
                checkpoint_path=gate_checkpoint,
                effect_steps=learned_gate_effect_steps if strict_gate_klue else 0,
                effect_lr=learned_gate_effect_lr,
                effect_weight=learned_gate_effect_weight,
                effect_imitation_weight=learned_gate_effect_imitation_weight,
                effect_imitation_final_weight=learned_gate_effect_imitation_final_weight,
                effect_retain_weight=learned_gate_effect_retain_weight,
                effect_candidate_frac=learned_gate_effect_candidate_frac,
                effect_max_samples=learned_gate_effect_max_samples,
                effect_inner_forget_weight=forget_weight,
                effect_inner_retain_weight=retain_weight,
                effect_use_mcqa_forget=scl_mcqa_forget,
                effect_use_mcqa_retain=scl_mcqa_retain,
                effect_use_mcqa_exact_ranking=scl_mcqa_exact_ranking,
                effect_use_mcqa_retain_exact_ranking=scl_mcqa_retain_exact_ranking,
                effect_distractor_weight=distractor_weight,
                effect_gradient_conflict=scl_gradient_conflict,
                effect_forget_grad_ratio_cap=grad_ratio_cap,
                effect_train_canonical=(strict_gate_klue or scl_train_canonical),
                global_topk=bool(scl_global_topk),
                residual_scale=learned_gate_residual_scale,
                residual_boundary_frac=learned_gate_residual_boundary_frac,
            )
            ffn_masks = _klue_remap_module_masks_to_params(model, learned_module_gates)
            mcqa_route_gates = [ffn_masks for _ in mcqa_train_slots]
            print(
                f"{tag}: refreshed {'trained' if strict_gate_klue else 'frozen'} learned Gate on current model "
                f"(epoch={epoch+1}, active={len(active_qa)}, "
                f"scope={'global' if scl_global_topk else 'per_layer'})"
            )
        elif soft_coverage in (
            "mcqa_min", "mcqa_min_klue", "mcqa_holdout", "mcqa_support_only"
        ) and relocalize:
            _robust, mcqa_route_gates, mcqa_train_slots = _mcqa_min_route_masks(
                model,
                tokenizer,
                active_qa,
                retain_qa,
                scl_forget_options,
                scl_retain_options,
                device,
                max_seq_length,
                batch_size,
                top_frac,
                scl_query_mode,
                float(scl_mcqa_lambda),
                seed + epoch,
                holdout_slot=(
                    2 if soft_coverage in ("mcqa_holdout", "mcqa_support_only") else None
                ),
                enforce_holdout_transfer=soft_coverage != "mcqa_support_only",
                train_on_robust=soft_coverage in (
                    "mcqa_min", "mcqa_min_klue", "mcqa_support_only"
                ),
                global_topk=bool(scl_global_topk),
                shared_qa=retain_qa if float(scl_shared_answer_alpha) != 0.0 else None,
                shared_alpha=float(scl_shared_answer_alpha),
                shared_overlap=float(scl_shared_answer_overlap),
                use_all_distractors=bool(scl_margin_all_distractors),
                layer_range=layer_range,
            )
            ffn_masks = _klue_remap_module_masks_to_params(model, mcqa_route_gates[0])
            mcqa_route_gates = [
                _klue_remap_module_masks_to_params(model, g) for g in mcqa_route_gates
            ]
            # Historical MCQA modes use one fixed mask.  The strict KLUE
            # ablation changes only the score, so it must relocalize from the
            # current model and current active forget set every epoch.
            if soft_coverage != "mcqa_min_klue":
                recompute_mask_each_epoch = False
        elif soft_coverage == "ql_coverage" and relocalize:
            _mask, mcqa_route_gates, mcqa_train_slots = _ql_coverage_route_masks(
                model,
                tokenizer,
                active_qa,
                retain_qa,
                scl_forget_options,
                scl_retain_options,
                device,
                max_seq_length,
                batch_size,
                top_frac,
                scl_query_mode,
                float(scl_mcqa_lambda),
                seed + epoch,
                global_topk=bool(scl_global_topk),
                shared_qa=retain_qa if float(scl_shared_answer_alpha) != 0.0 else None,
                shared_alpha=float(scl_shared_answer_alpha),
                shared_overlap=float(scl_shared_answer_overlap),
                use_all_distractors=bool(scl_margin_all_distractors),
                layer_range=layer_range,
                retain_hard_frac=float(scl_ql_retain_hard_frac),
            )
            ffn_masks = _klue_remap_module_masks_to_params(model, mcqa_route_gates[0])
            mcqa_route_gates = [
                _klue_remap_module_masks_to_params(model, g) for g in mcqa_route_gates
            ]
            print(
                f"{tag}: refreshed QL-Coverage gate on current model "
                f"(epoch={epoch + 1}, active={len(active_qa)})"
            )
        elif soft_coverage in ("ql_ratio", "ql_ratio_soft") and relocalize:
            ratio_result = _ql_ratio_route_masks(
                model, tokenizer, active_qa, retain_qa,
                scl_forget_options, scl_retain_options, device,
                max_seq_length, batch_size, top_frac, scl_query_mode, seed + epoch,
                global_topk=bool(scl_global_topk),
                shared_qa=retain_qa if float(scl_shared_answer_alpha) != 0.0 else None,
                shared_overlap=float(scl_shared_answer_overlap),
                use_all_distractors=bool(scl_margin_all_distractors),
                layer_range=layer_range,
                return_soft=soft_coverage == "ql_ratio_soft",
            )
            if soft_coverage == "ql_ratio_soft":
                _mask, soft_module, mcqa_route_gates, mcqa_train_slots = ratio_result
                ffn_soft_weights = _klue_remap_module_masks_to_params(model, soft_module)
            else:
                _mask, mcqa_route_gates, mcqa_train_slots = ratio_result
            ffn_masks = _klue_remap_module_masks_to_params(model, _mask)
            mcqa_route_gates = [
                _klue_remap_module_masks_to_params(model, gate) for gate in mcqa_route_gates
            ]
            print(f"{tag}: refreshed {soft_coverage} (epoch={epoch + 1}, active={len(active_qa)})")
        elif soft_coverage == "ql_quorum" and relocalize:
            _mask, mcqa_route_gates, mcqa_train_slots = _ql_quorum_route_masks(
                model,
                tokenizer,
                active_qa,
                retain_qa,
                scl_forget_options,
                scl_retain_options,
                device,
                max_seq_length,
                batch_size,
                top_frac,
                scl_query_mode,
                float(scl_mcqa_lambda),
                seed + epoch,
                global_topk=bool(scl_global_topk),
                shared_qa=retain_qa if float(scl_shared_answer_alpha) != 0.0 else None,
                shared_alpha=float(scl_shared_answer_alpha),
                shared_overlap=float(scl_shared_answer_overlap),
                use_all_distractors=bool(scl_margin_all_distractors),
                layer_range=layer_range,
                per_query_ratio=float(scl_ql_quorum_per_query_ratio),
                retain_hard_frac=float(scl_ql_retain_hard_frac),
            )
            ffn_masks = _klue_remap_module_masks_to_params(model, mcqa_route_gates[0])
            mcqa_route_gates = [
                _klue_remap_module_masks_to_params(model, g) for g in mcqa_route_gates
            ]
            print(
                f"{tag}: refreshed QL-Quorum gate on current model "
                f"(epoch={epoch + 1}, active={len(active_qa)})"
            )
        elif soft_coverage == "ql_anchored" and relocalize:
            _mask, mcqa_route_gates, mcqa_train_slots = _ql_anchored_route_masks(
                model,
                tokenizer,
                active_qa,
                retain_qa,
                scl_forget_options,
                scl_retain_options,
                device,
                max_seq_length,
                batch_size,
                top_frac,
                scl_query_mode,
                float(scl_mcqa_lambda),
                seed + epoch,
                global_topk=bool(scl_global_topk),
                shared_qa=retain_qa if float(scl_shared_answer_alpha) != 0.0 else None,
                shared_alpha=float(scl_shared_answer_alpha),
                shared_overlap=float(scl_shared_answer_overlap),
                use_all_distractors=bool(scl_margin_all_distractors),
                layer_range=layer_range,
                per_query_ratio=float(scl_ql_quorum_per_query_ratio),
                retain_hard_frac=float(scl_ql_retain_hard_frac),
                min_quorum=float(scl_ql_anchored_min_quorum),
                private_frac=float(scl_ql_anchored_private_frac),
            )
            ffn_masks = _klue_remap_module_masks_to_params(model, mcqa_route_gates[0])
            mcqa_route_gates = [
                _klue_remap_module_masks_to_params(model, g) for g in mcqa_route_gates
            ]
            print(
                f"{tag}: refreshed QL-Anchored gate on current model "
                f"(epoch={epoch + 1}, active={len(active_qa)})"
            )
        elif soft_coverage == "klue_perfact" and relocalize:
            by_q, retain_module_mask = _klue_paper_per_fact_masks(
                model, tokenizer, active_qa, device, max_seq_length, batch_size,
                mismatch_pool_q, superfic_alpha, n_mismatch, seed + epoch,
                top_frac, paper_global_topk=bool(paper_strict),
            )
            per_fact_param_masks = {
                q: _klue_remap_module_masks_to_params(model, m) for q, m in by_q.items()
            }
            ffn_masks = _klue_remap_module_masks_to_params(model, retain_module_mask)
            print(
                f"{tag}: refreshed {len(per_fact_param_masks)} fact-specific KLUE masks "
                f"and controlled retain mask (epoch={epoch + 1})"
            )
        elif per_fact_param_masks is None and relocalize:
            ffn_masks = _klue_paper_localize_masks(
                model, tokenizer, active_qa, device, max_seq_length, batch_size,
                mismatch_pool_q, superfic_alpha, n_mismatch, seed + epoch,
                top_frac, ql=ql, cs_threshold=cs_threshold, dual_stage=dual_stage,
                arc=arc, arc_cos_threshold=arc_cos_threshold,
                shuffle_mask=shuffle_mask,
                soft_coverage=soft_coverage,
                scl_query_mode=scl_query_mode,
                scl_gate_power=scl_gate_power,
                scl_harden=scl_harden,
                scl_layer_cs_thr=scl_layer_cs_thr,
                scl_agree_thr=scl_agree_thr,
                retain_qa=retain_qa if soft_coverage == "cov_diff" else None,
                shared_qa=retain_qa if float(scl_shared_answer_alpha) != 0.0 else None,
                shared_alpha=float(scl_shared_answer_alpha),
                shared_overlap=float(scl_shared_answer_overlap),
                scl_forget_exclude_base=bool(scl_forget_exclude_base),
                simu_threshold_ratio=float(simu_threshold_ratio),
                scu_compose=str(scu_compose or "harden_match"),
                attribution_objective=(
                    "probability" if paper_strict else "log_probability"
                ),
                paper_global_topk=bool(paper_strict),
            )
            for n, m in ffn_masks.items():
                print(f"  mask[{n}]: sum={float(m.sum().item()):.1f}/{m.numel()} mean={float(m.float().mean().item()):.4f}")

        model.train()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        epoch_conflicts, epoch_compared = 0, 0
        epoch_forget_scales: List[float] = []
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        def _apply_ffn_gate(gate_map: Dict[str, torch.Tensor], *, complement: bool = False) -> None:
            for n, p in model.named_parameters():
                if p.grad is None or n not in gate_map:
                    if p.grad is not None and n not in gate_map:
                        p.grad = None
                    continue
                mask = gate_map[n].to(device=p.grad.device, dtype=p.grad.dtype)
                if complement:
                    mask = 1.0 - mask
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                    p.grad.data.mul_(mask.unsqueeze(0))
                elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                    p.grad.data.mul_(mask)

        def _stash_grads() -> Dict[str, torch.Tensor]:
            out: Dict[str, torch.Tensor] = {}
            for n, p in model.named_parameters():
                if p.grad is not None:
                    out[n] = p.grad.detach().clone()
            return out

        def _add_stashed_grads(stash: Dict[str, torch.Tensor]) -> None:
            for n, p in model.named_parameters():
                fg = stash.get(n)
                if fg is None:
                    continue
                if p.grad is None:
                    p.grad = fg.to(device=p.device, dtype=p.dtype)
                else:
                    p.grad = fg.to(device=p.device, dtype=p.dtype) + p.grad.to(
                        device=p.device, dtype=p.dtype
                    )

        def _apply_retain_gate(gate_map: Dict[str, torch.Tensor]) -> None:
            if _rg == "shared":
                _apply_ffn_gate(gate_map)
            elif _rg == "complement":
                _apply_ffn_gate(gate_map, complement=True)

        def _stash_selected_columns(
            gate_map: Dict[str, torch.Tensor],
        ) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
            """Compress masked forget gradients to selected columns only."""
            out: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            for n, p in model.named_parameters():
                mask = gate_map.get(n)
                if p.grad is None or mask is None:
                    continue
                active = torch.nonzero(mask.to(device=p.grad.device).reshape(-1) > 0, as_tuple=False).reshape(-1)
                if active.numel() == 0:
                    continue
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                    out[n] = (active, p.grad.detach().index_select(1, active).clone())
                elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                    out[n] = (active, p.grad.detach().index_select(0, active).clone())
            return out

        def _add_compact_selected(
            stash: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
        ) -> None:
            """Add compact selected-column gradients to the live gradients."""
            for n, p in model.named_parameters():
                item = stash.get(n)
                if item is None:
                    continue
                active, fg = item
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                if p.grad.dim() == 2:
                    live = p.grad.data.index_select(1, active)
                    p.grad.data.index_copy_(1, active, live + fg.to(live.dtype))
                else:
                    live = p.grad.data.index_select(0, active)
                    p.grad.data.index_copy_(0, active, live + fg.to(live.dtype))

        def _merge_neuron_pcgrad(
            stash: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
            ratio_cap: float = 0.0,
        ) -> Tuple[int, int, float, float]:
            """Project conflicts, then optionally cap the forget-gradient norm.

            Gradients already include -forget_weight and +retain_weight.  A
            negative dot product therefore means their optimizer objectives
            conflict.  Projection is performed independently per FFN column.
            The norm cap is computed *after* projection, so it cannot restore
            a retain-damaging component removed by PCGrad.
            """
            n_conflict = n_total = 0
            projected: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            fg_sq = 0.0
            rg_sq = 0.0
            for n, p in model.named_parameters():
                item = stash.get(n)
                if item is None or p.grad is None:
                    continue
                active, fg = item
                if p.grad.dim() == 2:
                    rg = p.grad.detach().index_select(1, active)
                    fg32, rg32 = fg.float(), rg.float()
                    dot = (fg32 * rg32).sum(dim=0)
                    denom = rg32.square().sum(dim=0).clamp_min(1e-12)
                    conflict = dot < 0
                    coeff = torch.where(conflict, dot / denom, torch.zeros_like(dot))
                    fg_projected = fg32 - rg32 * coeff.unsqueeze(0)
                else:
                    rg = p.grad.detach().index_select(0, active)
                    fg32, rg32 = fg.float(), rg.float()
                    dot = fg32 * rg32
                    denom = rg32.square().clamp_min(1e-12)
                    conflict = dot < 0
                    coeff = torch.where(conflict, dot / denom, torch.zeros_like(dot))
                    fg_projected = fg32 - coeff * rg32
                projected[n] = (active, fg_projected.detach())
                fg_sq += float(fg_projected.square().sum().item())
                rg_sq += float(rg32.square().sum().item())
                n_conflict += int(conflict.sum().item())
                n_total += int(conflict.numel())
            fg_norm = math.sqrt(max(fg_sq, 0.0))
            rg_norm = math.sqrt(max(rg_sq, 0.0))
            scale = 1.0
            if float(ratio_cap) > 0:
                scale = min(
                    1.0,
                    float(ratio_cap) * rg_norm / max(fg_norm, 1e-12),
                )
            for n, p in model.named_parameters():
                item = projected.get(n)
                if item is None or p.grad is None:
                    continue
                active, fg_projected_saved = item
                if p.grad.dim() == 2:
                    rg = p.grad.detach().index_select(1, active)
                    fg_projected = fg_projected_saved.to(
                        device=rg.device, dtype=rg.dtype
                    )
                    p.grad.data.index_copy_(1, active, rg + scale * fg_projected)
                else:
                    rg = p.grad.detach().index_select(0, active)
                    fg_projected = fg_projected_saved.to(
                        device=rg.device, dtype=rg.dtype
                    )
                    p.grad.data.index_copy_(0, active, rg + scale * fg_projected)
            return n_conflict, n_total, scale, fg_norm / max(rg_norm, 1e-12)

        def _merge_ratio_capped_forget(
            stash: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
            ratio_cap: float,
        ) -> Tuple[float, float]:
            """Merge weighted objectives after globally capping forget/retain norm.

            ``stash`` already contains ``-forget_weight * grad(L_f)`` and the
            live gradients contain ``retain_weight * grad(L_r)``.  Measuring
            only selected FFN columns makes the cap match the actual update.
            """
            fg_sq = 0.0
            rg_sq = 0.0
            for n, p in model.named_parameters():
                item = stash.get(n)
                if item is None or p.grad is None:
                    continue
                active, fg = item
                if p.grad.dim() == 2:
                    rg = p.grad.detach().index_select(1, active)
                else:
                    rg = p.grad.detach().index_select(0, active)
                fg_sq += float(fg.float().square().sum().item())
                rg_sq += float(rg.float().square().sum().item())
            fg_norm = math.sqrt(max(fg_sq, 0.0))
            rg_norm = math.sqrt(max(rg_sq, 0.0))
            scale = min(1.0, float(ratio_cap) * rg_norm / max(fg_norm, 1e-12))
            for n, p in model.named_parameters():
                item = stash.get(n)
                if item is None or p.grad is None:
                    continue
                active, fg = item
                if p.grad.dim() == 2:
                    rg = p.grad.detach().index_select(1, active)
                    p.grad.data.index_copy_(1, active, fg.to(rg.dtype) * scale + rg)
                else:
                    rg = p.grad.detach().index_select(0, active)
                    p.grad.data.index_copy_(0, active, fg.to(rg.dtype) * scale + rg)
            return scale, fg_norm / max(rg_norm, 1e-12)

        def _options_for_question(
            question: str,
            table: Optional[Dict[str, List[str]]],
        ) -> List[str]:
            if not table:
                return []
            if question in table:
                return list(table[question])
            for base_q, options in table.items():
                if base_q in question or question in base_q:
                    return list(options)
            return []

        # Soft weights affect only the forget gradient, never retain or Adam support.
        forget_gate = ffn_soft_weights if soft_coverage == "ql_ratio_soft" else ffn_masks

        for s in range(n_steps):
            b_idx = indices[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            retain_offset = retain_cursor if cycle_retain_across_epochs else s * batch_size
            r_chunk = [
                retain_cycle[(retain_offset + j) % len(retain_cycle)] for j in range(len(b_idx))
            ]
            if cycle_retain_across_epochs:
                retain_cursor += len(b_idx)

            use_mcqa = bool(
                scl_mcqa_forget
                and scl_forget_options
            )

            if per_fact_param_masks is not None:
                compact_parts: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
                fact_step_masks: Dict[str, torch.Tensor] = {}
                step_masks: Dict[str, torch.Tensor] = {
                    n: (m > 0).to(dtype=m.dtype).clone() for n, m in ffn_masks.items()
                }
                f_acc, n_fok = 0.0, 0
                for q, a in f_chunk:
                    q0 = (q or "").strip()
                    one = [(q, a)]
                    if use_multi_route:
                        f_train = _scl_expand_multi_route_qa(
                            one,
                            mode=scl_query_mode,
                            strategy=scl_route_strategy,
                            exclude_base=bool(scl_forget_exclude_base),
                        )
                    else:
                        f_train = one
                    optimizer.zero_grad(set_to_none=True)
                    forget_scale = float(forget_weight) / max(len(f_chunk), 1)
                    f_loss_value: Optional[float] = None
                    if use_mcqa:
                        items = [
                            (qq, aa, _options_for_question(qq, scl_forget_options))
                            for qq, aa in f_train
                        ]
                        if scl_mcqa_exact_ranking:
                            f_loss_value = _klue_backward_mcqa_ranking_loss(
                                model,
                                tokenizer,
                                items,
                                device,
                                max_seq_length,
                                rng,
                                objective_scale=-forget_scale,
                            )
                        elif distractor_weight > 0:
                            correct_batch, distractor_batch = _klue_build_mcqa_contrastive_batches(
                                tokenizer, items, device, max_seq_length, rng
                            )
                            if correct_batch is not None and distractor_batch is not None:
                                correct_loss = model(**correct_batch).loss
                                if correct_loss is None or not torch.isfinite(correct_loss):
                                    continue
                                (-forget_scale * correct_loss).backward()
                                distractor_loss = model(**distractor_batch).loss
                                if distractor_loss is None or not torch.isfinite(distractor_loss):
                                    optimizer.zero_grad(set_to_none=True)
                                    continue
                                (forget_scale * distractor_weight * distractor_loss).backward()
                                f_loss_value = float(
                                    correct_loss.item() - distractor_weight * distractor_loss.item()
                                )
                        else:
                            f_batch = _klue_build_mcqa_correct_batch(
                                tokenizer, items, device, max_seq_length, rng
                            )
                            if f_batch is not None:
                                f_loss = model(**f_batch).loss
                                if f_loss is None or not torch.isfinite(f_loss):
                                    continue
                                (-forget_scale * f_loss).backward()
                                f_loss_value = float(f_loss.item())
                    if f_loss_value is None:
                        f_batch = _klue_build_answer_batch(
                            tokenizer,
                            [qq for qq, _ in f_train],
                            [aa for _, aa in f_train],
                            device,
                            max_seq_length,
                        )
                        f_loss = model(**f_batch).loss
                        if f_loss is None or not torch.isfinite(f_loss):
                            continue
                        (-forget_scale * f_loss).backward()
                        f_loss_value = float(f_loss.item())
                    gmap = per_fact_param_masks.get(q0) or ffn_masks
                    _apply_ffn_gate(gmap)
                    for n, m in gmap.items():
                        bm = (m > 0).to(dtype=m.dtype)
                        if n in fact_step_masks:
                            fact_step_masks[n] = torch.maximum(fact_step_masks[n], bm)
                        else:
                            fact_step_masks[n] = bm.clone()
                        if n in step_masks:
                            step_masks[n] = torch.maximum(step_masks[n], bm)
                        else:
                            step_masks[n] = bm.clone()
                    one_compact = _stash_selected_columns(gmap)
                    for n, item in one_compact.items():
                        compact_parts.setdefault(n, []).append(item)
                    f_acc += f_loss_value
                    n_fok += 1
                if not compact_parts or n_fok == 0:
                    continue
                compact_stash: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                for n, parts in compact_parts.items():
                    active_cat = torch.cat([x[0] for x in parts], dim=0)
                    active, inverse = torch.unique(active_cat, sorted=True, return_inverse=True)
                    sample_grad = parts[0][1]
                    if sample_grad.dim() == 2:
                        merged_fg = torch.zeros(
                            (sample_grad.shape[0], active.numel()),
                            device=sample_grad.device,
                            dtype=sample_grad.dtype,
                        )
                        offset = 0
                        for _idx, grad in parts:
                            width = grad.shape[1]
                            merged_fg.index_add_(1, inverse[offset:offset + width], grad)
                            offset += width
                    else:
                        merged_fg = torch.zeros(
                            (active.numel(),), device=sample_grad.device, dtype=sample_grad.dtype
                        )
                        offset = 0
                        for _idx, grad in parts:
                            width = grad.numel()
                            merged_fg.index_add_(0, inverse[offset:offset + width], grad)
                            offset += width
                    compact_stash[n] = (active, merged_fg)
                retain_items: List[Tuple[str, str, List[str]]] = []
                if scl_mcqa_retain:
                    retain_items = [
                        (q, a, _options_for_question(q, scl_retain_options))
                        for q, a in r_chunk
                    ]
                    r_batch = _klue_build_mcqa_correct_batch(
                        tokenizer, retain_items, device, max_seq_length, rng
                    )
                else:
                    r_batch = None
                if r_batch is None:
                    r_batch = _klue_build_answer_batch(
                        tokenizer,
                        [q for q, _ in r_chunk],
                        [a for _, a in r_chunk],
                        device,
                        max_seq_length,
                    )
                optimizer.zero_grad(set_to_none=True)
                if exact_retain_ranking:
                    r_loss_value = _klue_backward_mcqa_ranking_loss(
                        model,
                        tokenizer,
                        retain_items,
                        device,
                        max_seq_length,
                        rng,
                        objective_scale=float(retain_weight),
                    )
                    if r_loss_value is None:
                        continue
                else:
                    r_loss = model(**r_batch).loss
                    if r_loss is None or not torch.isfinite(r_loss):
                        continue
                    (float(retain_weight) * r_loss).backward()
                    r_loss_value = float(r_loss.item())
                _apply_retain_gate(
                    fact_step_masks if _rg == "complement" else ffn_masks
                )
                if _rg == "shared" and scl_gradient_conflict:
                    n_conflict, n_compared, forget_scale_value, _raw_ratio = (
                        _merge_neuron_pcgrad(compact_stash, grad_ratio_cap)
                    )
                    epoch_conflicts += n_conflict
                    epoch_compared += n_compared
                    if grad_ratio_cap > 0:
                        epoch_forget_scales.append(float(forget_scale_value))
                elif _rg == "shared" and grad_ratio_cap > 0:
                    forget_scale_value, _raw_ratio = _merge_ratio_capped_forget(
                        compact_stash, grad_ratio_cap
                    )
                    epoch_forget_scales.append(float(forget_scale_value))
                else:
                    _add_compact_selected(compact_stash)
                if use_masked_optimizer:
                    # Per-fact forget masks need not overlap the controlled
                    # retain mask.  Mask optimizer state/weight decay to the
                    # union used by this step, not only the retain mask.
                    if _rg == "complement":
                        # Forget uses M_i and retain uses 1-M_i, so their true
                        # optimizer support is the full FFN column space.
                        step_masks = {
                            n: torch.ones_like(m) for n, m in fact_step_masks.items()
                        }
                    optimizer.set_masks(step_masks)
                optimizer.step()
                epoch_f += f_acc / max(n_fok, 1)
                epoch_r += float(r_loss_value)
                n_batches += 1
                f_train = f_chunk
                continue

            # Multi-route: ascend on SCL neighbor queries (sample or all).
            # mcqa_min: one paraphrase per epoch, gated by the full robust top-frac.
            if phase_b_views is not None:
                f_train = [pair for fact in f_chunk for pair in phase_b_views[fact]]
                if s == 0:
                    print("  Forget train route: canonical plus selected Phase B views")
            elif scl_train_canonical:
                f_train = f_chunk
                if s == 0:
                    print("  Forget train route: canonical QA (localization variants only)")
            elif soft_coverage in ("mcqa_min_klue", "learned_gate_klue", "ql_coverage", "ql_ratio", "ql_ratio_soft", "ql_quorum"):
                # The official base question is evaluation-only.  There is no
                # canonical fallback for selector comparisons: downstream
                # updates always use the first English rewrite q1.
                f_train = [
                    (_scl_en_rephrase_question(q, mode=scl_query_mode), a)
                    for q, a in f_chunk
                ]
                if s == 0:
                    print("  Forget train route: q1 English rewrite (official base unseen)")
            elif soft_coverage in (
                "mcqa_min", "mcqa_holdout", "mcqa_support_only", "learned_gate", "cross_query_gate"
            ) and mcqa_route_gates:
                k = int(epoch) % len(mcqa_route_gates)
                slot = mcqa_train_slots[k] if mcqa_train_slots else k
                if s == 0:
                    print(f"  MCQA train slot {slot+1} ({k+1}/{len(mcqa_route_gates)})")
                f_train = []
                for q, a in f_chunk:
                    variants = _klue_scl_query_variants((q or "").strip(), mode=scl_query_mode)
                    f_train.append((variants[slot % len(variants)], a))
                ffn_masks = mcqa_route_gates[k]
            elif use_multi_route:
                f_train = _scl_expand_multi_route_qa(
                    f_chunk,
                    mode=scl_query_mode,
                    strategy=scl_route_strategy,
                    exclude_base=bool(scl_forget_exclude_base),
                )
            else:
                f_train = f_chunk

            exact_mcqa_ranking = bool(scl_mcqa_exact_ranking)
            distractor_batch = None
            mcqa_items: List[Tuple[str, str, List[str]]] = []
            if use_mcqa:
                mcqa_items = [
                    (q, a, _options_for_question(q, scl_forget_options))
                    for q, a in f_train
                ]
                if phase_b_views is not None:
                    mcqa_items = [
                        (question, answer, scl_forget_options[fact[0]])
                        for fact in f_chunk
                        for question, answer in phase_b_views[fact]
                    ]
                if distractor_weight > 0:
                    f_batch, distractor_batch = _klue_build_mcqa_contrastive_batches(
                        tokenizer, mcqa_items, device,
                        (phase_b_max_seq_length or max_seq_length) if phase_b_views is not None else max_seq_length,
                        rng,
                    )
                else:
                    f_batch = _klue_build_mcqa_correct_batch(
                        tokenizer, mcqa_items, device, max_seq_length, rng
                    )
                if phase_b_views is not None and (
                    f_batch is None or distractor_batch is None
                    or len(f_batch["labels"]) != len(f_train)
                    or len(distractor_batch["labels"]) != 2 * len(f_train)
                ):
                    raise ValueError("Phase B MCQA batch lost a question or distractor target")
                if f_batch is None:
                    distractor_batch = None
                    f_batch = _klue_build_answer_batch(
                        tokenizer,
                        [q for q, _ in f_train],
                        [a for _, a in f_train],
                        device,
                        max_seq_length,
                    )
            else:
                f_batch = _klue_build_answer_batch(
                    tokenizer, [q for q, _ in f_train], [a for _, a in f_train],
                    device, max_seq_length,
                )

            retain_items: List[Tuple[str, str, List[str]]] = []
            if scl_mcqa_retain:
                retain_items = [
                    (q, a, _options_for_question(q, scl_retain_options))
                    for q, a in r_chunk
                ]
                r_batch = _klue_build_mcqa_correct_batch(
                    tokenizer, retain_items, device, max_seq_length, rng
                )
            else:
                r_batch = None
            if r_batch is None:
                r_batch = _klue_build_answer_batch(
                    tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                    device, max_seq_length,
                )

            f_loss_value = None
            r_loss_value = None
            if exact_mcqa_ranking:
                # Use the same three-option ranking CE as FaithUn evaluation
                # on both sides.  Each option is backpropagated separately so
                # an 8B run never retains three activation graphs at once.
                optimizer.zero_grad(set_to_none=True)
                f_loss_value = _klue_backward_mcqa_ranking_loss(
                    model,
                    tokenizer,
                    mcqa_items,
                    device,
                    max_seq_length,
                    rng,
                    objective_scale=-float(forget_weight),
                )
                if f_loss_value is None:
                    continue
                _apply_ffn_gate(forget_gate)
                compact_forget = _stash_selected_columns(ffn_masks)
                optimizer.zero_grad(set_to_none=True)
                r_loss_value = _klue_backward_mcqa_ranking_loss(
                    model,
                    tokenizer,
                    retain_items,
                    device,
                    max_seq_length,
                    rng,
                    objective_scale=float(retain_weight),
                )
                if r_loss_value is None:
                    continue
                _apply_retain_gate(ffn_masks)
                if _rg == "shared" and scl_gradient_conflict:
                    n_conflict, n_compared, forget_scale, _raw_ratio = (
                        _merge_neuron_pcgrad(compact_forget, grad_ratio_cap)
                    )
                    epoch_conflicts += n_conflict
                    epoch_compared += n_compared
                    if grad_ratio_cap > 0:
                        epoch_forget_scales.append(float(forget_scale))
                elif _rg == "shared" and grad_ratio_cap > 0:
                    forget_scale, _raw_ratio = _merge_ratio_capped_forget(
                        compact_forget, grad_ratio_cap
                    )
                    epoch_forget_scales.append(float(forget_scale))
                else:
                    _add_compact_selected(compact_forget)
            elif distractor_batch is not None:
                # Backpropagate the two contrastive terms sequentially so the
                # 8B run never retains both activation graphs at once.
                optimizer.zero_grad(set_to_none=True)
                correct_loss = model(**f_batch).loss
                if correct_loss is None or not torch.isfinite(correct_loss):
                    continue
                (-float(forget_weight) * correct_loss).backward()
                distractor_loss = model(**distractor_batch).loss
                if distractor_loss is None or not torch.isfinite(distractor_loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                (float(forget_weight) * distractor_weight * distractor_loss).backward()
                _apply_ffn_gate(forget_gate)
                compact_forget = _stash_selected_columns(ffn_masks)
                optimizer.zero_grad(set_to_none=True)
                if exact_retain_ranking:
                    r_loss_value = _klue_backward_mcqa_ranking_loss(
                        model,
                        tokenizer,
                        retain_items,
                        device,
                        max_seq_length,
                        rng,
                        objective_scale=float(retain_weight),
                    )
                    if r_loss_value is None:
                        continue
                else:
                    r_loss = model(**r_batch).loss
                    if r_loss is None or not torch.isfinite(r_loss):
                        continue
                    (float(retain_weight) * r_loss).backward()
                    r_loss_value = float(r_loss.item())
                _apply_retain_gate(ffn_masks)
                if _rg == "shared" and scl_gradient_conflict:
                    n_conflict, n_compared, forget_scale, _raw_ratio = (
                        _merge_neuron_pcgrad(compact_forget, grad_ratio_cap)
                    )
                    epoch_conflicts += n_conflict
                    epoch_compared += n_compared
                    if grad_ratio_cap > 0:
                        epoch_forget_scales.append(float(forget_scale))
                elif _rg == "shared" and grad_ratio_cap > 0:
                    forget_scale, _raw_ratio = _merge_ratio_capped_forget(
                        compact_forget, grad_ratio_cap
                    )
                    epoch_forget_scales.append(float(forget_scale))
                else:
                    _add_compact_selected(compact_forget)
                f_loss_value = float(
                    correct_loss.item() - distractor_weight * distractor_loss.item()
                )
            elif exact_retain_ranking:
                # Forget keeps its configured objective, while retain uses the
                # exact FaithUn decision rule: CE over the three option scores
                # z_o=-total_NLL(o).  Keeping the two backward passes separate
                # also allows contrastive forget training in other branches.
                optimizer.zero_grad(set_to_none=True)
                f_loss = model(**f_batch).loss
                if f_loss is None or not torch.isfinite(f_loss):
                    continue
                (-float(forget_weight) * f_loss).backward()
                _apply_ffn_gate(forget_gate)
                compact_forget = _stash_selected_columns(ffn_masks)
                f_loss_value = float(f_loss.item())

                optimizer.zero_grad(set_to_none=True)
                r_loss_value = _klue_backward_mcqa_ranking_loss(
                    model,
                    tokenizer,
                    retain_items,
                    device,
                    max_seq_length,
                    rng,
                    objective_scale=float(retain_weight),
                )
                if r_loss_value is None:
                    continue
                _apply_retain_gate(ffn_masks)
                if _rg == "shared" and scl_gradient_conflict:
                    n_conflict, n_compared, forget_scale, _raw_ratio = (
                        _merge_neuron_pcgrad(compact_forget, grad_ratio_cap)
                    )
                    epoch_conflicts += n_conflict
                    epoch_compared += n_compared
                    if grad_ratio_cap > 0:
                        epoch_forget_scales.append(float(forget_scale))
                elif _rg == "shared" and grad_ratio_cap > 0:
                    forget_scale, _raw_ratio = _merge_ratio_capped_forget(
                        compact_forget, grad_ratio_cap
                    )
                    epoch_forget_scales.append(float(forget_scale))
                else:
                    _add_compact_selected(compact_forget)
            else:
                f_loss = model(**f_batch).loss
                r_loss = model(**r_batch).loss
                if (
                    f_loss is None or r_loss is None
                    or not torch.isfinite(f_loss) or not torch.isfinite(r_loss)
                ):
                    continue
                f_loss_value = float(f_loss.item())
                r_loss_value = float(r_loss.item())
                if _rg == "shared" and not scl_gradient_conflict and grad_ratio_cap <= 0 and soft_coverage != "ql_ratio_soft":
                    loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    _apply_ffn_gate(ffn_masks)
                elif _rg == "shared" and scl_gradient_conflict:
                    optimizer.zero_grad(set_to_none=True)
                    (-float(forget_weight) * f_loss).backward()
                    _apply_ffn_gate(forget_gate)
                    compact_forget = _stash_selected_columns(ffn_masks)
                    optimizer.zero_grad(set_to_none=True)
                    (float(retain_weight) * r_loss).backward()
                    _apply_retain_gate(ffn_masks)
                    n_conflict, n_compared, forget_scale, _raw_ratio = (
                        _merge_neuron_pcgrad(compact_forget, grad_ratio_cap)
                    )
                    epoch_conflicts += n_conflict
                    epoch_compared += n_compared
                    if grad_ratio_cap > 0:
                        epoch_forget_scales.append(float(forget_scale))
                elif _rg == "shared" and grad_ratio_cap > 0:
                    optimizer.zero_grad(set_to_none=True)
                    (-float(forget_weight) * f_loss).backward()
                    _apply_ffn_gate(forget_gate)
                    compact_forget = _stash_selected_columns(ffn_masks)
                    optimizer.zero_grad(set_to_none=True)
                    (float(retain_weight) * r_loss).backward()
                    _apply_retain_gate(ffn_masks)
                    forget_scale, _raw_ratio = _merge_ratio_capped_forget(
                        compact_forget, grad_ratio_cap
                    )
                    epoch_forget_scales.append(float(forget_scale))
                else:
                    optimizer.zero_grad(set_to_none=True)
                    (-float(forget_weight) * f_loss).backward()
                    _apply_ffn_gate(forget_gate)
                    compact_forget = _stash_selected_columns(ffn_masks)
                    optimizer.zero_grad(set_to_none=True)
                    (float(retain_weight) * r_loss).backward()
                    _apply_retain_gate(ffn_masks)
                    _add_compact_selected(compact_forget)

            if use_masked_optimizer:
                if _rg == "shared":
                    optimizer.set_masks(ffn_masks)
                else:
                    # M and 1-M jointly cover every FFN neuron.
                    optimizer.set_masks({n: torch.ones_like(m) for n, m in ffn_masks.items()})
            optimizer.step()
            total_optimizer_updates += 1
            epoch_f += float(f_loss_value)
            epoch_r += float(r_loss_value)
            n_batches += 1

            if step_observer is not None:
                step_observer(epoch + 1, n_batches, total_optimizer_updates, model)

            check_every = max(0, int(intra_epoch_eval_steps))
            if (
                check_every > 0
                and stop_metric == "mcqa"
                and stop_forget_options
                and total_optimizer_updates % check_every == 0
            ):
                model.eval()
                step_ua, _step_active = _faithun_mcqa_forget_status(
                    model,
                    tokenizer,
                    stop_forget_qa,
                    stop_forget_options,
                    device,
                    eval_seed=42,
                )
                print(
                    f"  intra-epoch check: updates={total_optimizer_updates} "
                    f"UA(mcqa/{stop_qtag})={float(step_ua):.3f} "
                    f"target≤{float(early_stop_ua):.3f}"
                )
                model.train()
                for module in model.modules():
                    if isinstance(module, nn.Dropout):
                        module.eval()
                if 0 < float(early_stop_ua) and float(step_ua) <= float(early_stop_ua):
                    stop_inside_epoch = True
                    print(
                        f"{tag}: intra-epoch early stop after "
                        f"{total_optimizer_updates} updates "
                        f"(MCQA UA={float(step_ua):.3f} ≤ {float(early_stop_ua):.3f})"
                    )
                    break
            if (
                not stop_inside_epoch
                and int(max_updates_per_epoch) > 0
                and n_batches >= int(max_updates_per_epoch)
            ):
                print(
                    f"  epoch update cap reached: {n_batches}/"
                    f"{int(max_updates_per_epoch)}"
                )
                break

        if n_batches:
            extra = f"  routes×≈{len(f_train)/max(len(f_chunk),1):.1f}" if use_multi_route else ""
            if per_fact_param_masks is not None:
                extra += "  per_fact"
            if scl_mcqa_forget:
                extra += "  mcqa"
            if distractor_weight > 0:
                extra += f"  contrast_w={distractor_weight:g}"
            if scl_mcqa_retain:
                extra += "  retain_mcqa"
            if scl_mcqa_retain_exact_ranking:
                extra += "  retain_exact_rank"
            if _rg != "shared":
                extra += f"  retain_gate={_rg}"
            if scl_gradient_conflict:
                extra += f"  pcgrad_conflict={epoch_conflicts/max(epoch_compared,1):.3f}"
            if epoch_forget_scales:
                extra += f"  forget_grad_scale={sum(epoch_forget_scales)/len(epoch_forget_scales):.3f}"
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}{extra}")
        if epoch_end_callback is not None:
            try:
                epoch_end_callback(
                    epoch + 1, model, tokenizer,
                    {
                        "epoch_updates": n_batches, "total_updates": total_optimizer_updates,
                        "retain_pairs_drawn": retain_cursor if cycle_retain_across_epochs else None,
                        "retain_unique_drawn": (
                            min(retain_cursor, len(retain_qa)) if cycle_retain_across_epochs else None
                        ),
                    },
                )
            except FaithUnEpochStop:
                print(f"{tag}: epoch callback requested stop")
                break
        if stop_inside_epoch:
            break

    print(f"{tag}: saving full model..." if save_full_model else f"{tag}: saving metadata only (weights disabled)")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    if _SCL_DIVERSE_CACHE:
        import json as _json
        nb_path = os.path.join(output_path, "scu_neighbors.json")
        with open(nb_path, "w", encoding="utf-8") as f:
            _json.dump(_SCL_DIVERSE_CACHE, f, ensure_ascii=False, indent=2)
        print(f"{tag}: wrote {len(_SCL_DIVERSE_CACHE)} SCL neighbor sets → {nb_path}")
    if save_full_model:
        model.save_pretrained(output_path, safe_serialization=True)
    is_mcqa_min_klue = soft_coverage == "mcqa_min_klue"
    is_learned_gate_klue = soft_coverage == "learned_gate_klue"
    is_klue_perfact = soft_coverage == "klue_perfact"
    protocol = {
        "method": (
            "FaithUn-KLUE-Learned-Gate-Localizer"
            if is_learned_gate_klue
            else ("FaithUn-KLUE-MCQA-Min-Localizer" if is_mcqa_min_klue
                  else ("FaithUn-KLUE-Per-Fact-Masks" if is_klue_perfact else "FaithUn-KLUE"))
        ),
        "paper_strict": bool(paper_strict),
        "selector_ablation_aligned": bool(selector_ablation_aligned),
        "base_question_policy": (
            "canonical_excluded_from_localization_and_replaced_by_q1_for_update_active_filter_and_early_stop"
            if selector_ablation_aligned
            else ("excluded_from_forget_routes" if scl_forget_exclude_base else "canonical_allowed")
        ),
        "attribution_objective": (
            "learned_gate_on_mcqa_cross_attribution"
            if is_learned_gate_klue
            else ("mcqa_correct_minus_distractor"
            if is_mcqa_min_klue
            else (("answer_sequence_probability_per_fact" if is_klue_perfact else "answer_sequence_probability")
                  if paper_strict else "mean_answer_log_probability")
            )
        ),
        "localization_score": (
            (f"MCQA-min score + bounded shared-MLP residual(scale={float(learned_gate_residual_scale):g}, "
             f"boundary={float(learned_gate_residual_boundary_frac):g}), refined by first-order KLUE utility"
             if float(learned_gate_residual_scale) > 0
             else "shared_mlp(MCQA-min evidence), refined by first-order KLUE forget/retain utility")
            if is_learned_gate_klue
            else ("min_q(A_correct-A_distractor)-lambda_retain*A_retain"
            if is_mcqa_min_klue
            else "klue_answer_attribution_minus_mismatch_attribution"
            )
        ),
        "token_pooling": "max_over_non_padding_tokens",
        "neuron_selection": (
            "global_top_fraction"
            if (
                selector_ablation_aligned
                or (paper_strict and soft_coverage is None)
                or bool(scl_global_topk)
            )
            else "per_layer_top_fraction"
        ),
        "top_fraction": float(top_frac),
        "superficial_alpha": float(superfic_alpha),
        "mismatch_samples": int(n_mismatch),
        "recompute_mask_each_epoch": bool(recompute_mask_each_epoch),
        "optimizer_support": (
            "selected_columns_only" if use_masked_optimizer else "full_tensor_adamw"
        ),
        "early_stop_metric": str(stop_metric),
        "early_stop_ua": float(early_stop_ua),
        "adaptive_lr_threshold": float(adaptive_lr_threshold),
        "adaptive_lr": float(adaptive_lr),
        "adaptive_min_lr": float(adaptive_min_lr),
        "batch_size": int(batch_size),
        "mcqa_forget": bool(scl_mcqa_forget),
        "mcqa_distractor_weight": float(distractor_weight),
        "mcqa_retain": bool(scl_mcqa_retain),
        "mcqa_exact_ranking": bool(scl_mcqa_exact_ranking),
        "mcqa_retain_exact_ranking": bool(scl_mcqa_retain_exact_ranking),
        "retain_gate": str(_rg),
        "active_filter": (
            "training_query_generation_union_mcqa" if scl_active_union else stop_metric
        ),
        "active_union": bool(scl_active_union),
        "selector_allow_complement": bool(scl_selector_allow_complement),
        "gradient_conflict": bool(scl_gradient_conflict),
        "forget_grad_ratio_cap": float(grad_ratio_cap),
        "learning_rate": float(lr),
        "max_epochs": num_epochs,
        "forget_weight": float(forget_weight),
        "retain_weight": float(retain_weight),
        "seed": int(seed),
    }
    if soft_coverage in ("ql_ratio", "ql_ratio_soft"):
        protocol.update({
            "method": "TOFU-QL-Ratio-Soft" if soft_coverage == "ql_ratio_soft" else "TOFU-QL-Ratio",
            "attribution_objective": "mcqa_correct_minus_distractor",
            "localization_score": "mean_q(margin_q)/clamp(retain_margin+shared_margin,min=1e-6)",
            "forget_gradient_gate": "log1p_ratio_positive_selected_mean_normalized" if soft_coverage == "ql_ratio_soft" else "binary",
            "optimizer_support": "selected_columns_only" if _rg == "shared" else "all_ffn_columns_for_forget_and_complement_retain",
            "active_filter": "frozen_cyclic_v4_UA" if active_indices_evaluator is not None else stop_metric,
            "phase_a_views": (sorted({len(v) for v in _SCL_DIVERSE_CACHE.values()})
                              if scl_query_mode == "tofu_reviewed" else 6 if scl_query_mode == "tofu_six_views" else 3),
            "phase_b_views": sorted({len(v) for v in phase_b_views.values()}) if phase_b_views else 1,
            "save_full_model": bool(save_full_model),
        })
    with open(os.path.join(output_path, "klue_protocol.json"), "w", encoding="utf-8") as f:
        json.dump(protocol, f, ensure_ascii=False, indent=2)
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model, base
    torch.cuda.empty_cache()
    print(f"{tag}: saved {'full model' if save_full_model else 'metadata (no weights)'} to {output_path}")


def weight_depn_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.05,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
    seed: int = 42,
    max_seq_length: int = 256,
    batch_size: int = 4,
    soft_coverage: Optional[str] = None,
    scl_query_mode: str = "en_para",
    scl_gate_power: float = 1.0,
    scl_harden: bool = True,
    scl_dataset_alts: Optional[Dict[str, List[str]]] = None,
    scl_forget_exclude_base: bool = False,
    scl_forbidden_queries: Optional[List[str]] = None,
    scu_compose: str = "harden_frac",
):
    """DEPN-style one-shot erasure: localize privacy/KN columns then zero them.

    FaithUn FO of Wu et al. DEPN: attribution → select neurons → set to zero.
    Without soft_coverage: single-neighbor I-score top_frac (fair exclude_base).
    With soft_coverage=\"topk_scu\": multi-query top_frac → SCU component → zero
    (scu_compose default harden_frac matches DEPN's 5% budget).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    cov = soft_coverage
    compose = str(scu_compose or "harden_frac")
    tag = f"DEPN-SCU[{compose}]-FaithUn" if cov else "DEPN-FaithUn"
    print(
        f"{tag}: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  soft={cov}  compose={compose if cov else '-'}  "
        f"exclude_base={scl_forget_exclude_base}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(
        load_path, local_files_only=local_only, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model.to(device)
    model.eval()

    if cov or scl_forget_exclude_base:
        if scl_query_mode == "en_para":
            print(f"{tag}: building EN-paraphrase cache...")
            _setup_scl_en_para_cache(
                model,
                tokenizer,
                [q for q, _ in forget_qa],
                device,
                dataset_alts=scl_dataset_alts,
                forbidden_questions=scl_forbidden_queries,
            )
        elif scl_query_mode == "diverse":
            _setup_scl_diverse_cache(
                model,
                tokenizer,
                [q for q, _ in forget_qa],
                device,
                dataset_alts=scl_dataset_alts,
            )
        elif scl_query_mode == "multilingual":
            _setup_scl_multilingual_cache(
                [q for q, _ in forget_qa],
                gold_neighbors=scl_dataset_alts,
            )

    mismatch_pool_q = [q for q, _ in forget_qa] + [q for q, _ in retain_qa]
    soft = cov if cov else None
    # Map legacy freq_cont DEPN+SCU → component wrap
    if soft == "freq_cont":
        soft = "topk_scu"
    ffn_masks = _klue_paper_localize_masks(
        model,
        tokenizer,
        list(forget_qa),
        device,
        max_seq_length,
        batch_size,
        mismatch_pool_q,
        superfic_alpha,
        n_mismatch,
        seed,
        top_frac,
        ql=False,
        soft_coverage=soft,
        scl_query_mode=scl_query_mode,
        scl_gate_power=scl_gate_power,
        scl_harden=bool(scl_harden) if soft else False,
        scl_forget_exclude_base=bool(scl_forget_exclude_base),
        scu_compose=compose,
    )
    hard_zero = (not soft) or compose.startswith("harden")
    n_zero = 0
    n_tot = 0
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n not in ffn_masks:
                continue
            mask = ffn_masks[n].to(device=p.device, dtype=p.dtype)
            if soft and not hard_zero:
                gate = mask.clamp(0.0, 1.0)
                if p.dim() == 2 and gate.numel() == p.shape[1]:
                    p.mul_((1.0 - gate).unsqueeze(0))
                    n_zero += int((gate > 0).sum().item())
                elif p.dim() == 2 and gate.numel() == p.shape[0]:
                    p.mul_((1.0 - gate).unsqueeze(1))
                    n_zero += int((gate > 0).sum().item())
                n_tot += gate.numel()
            else:
                hard = (mask > 0.5) if mask.dtype != torch.bool else mask
                if p.dim() == 2 and hard.numel() == p.shape[1]:
                    p[:, hard] = 0
                    n_zero += int(hard.sum().item())
                elif p.dim() == 2 and hard.numel() == p.shape[0]:
                    p[hard, :] = 0
                    n_zero += int(hard.sum().item())
                n_tot += hard.numel()
            print(
                f"  zero[{n}]: on={int((mask > 0.5).sum().item() if mask.dtype != torch.bool else mask.sum().item())}"
                f"/{mask.numel()}"
            )
    print(f"{tag}: zeroed ~{n_zero} neuron cols (of {n_tot} tracked) hard={hard_zero}")

    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# CAR: Contrastive Answer Rewriting
# ===========================================================================
# Instead of gradient ascent ("forget the right answer"), CAR trains the model
# to predict a COMPETITIVE WRONG ANSWER. This is positive optimization (standard
# CE descent), which is more stable and naturally K_I-resistant — multiple
# query paraphrases all converge to the same fake answer regardless of routing.

def _car_load_faithun_data(dataset_path: str, split_path: str):
    """Load forget clusters with false_answer_options for CAR training.

    Uses hop1_unlearn only (no hop1_test — that set is reserved for UA‡ eval).
    Adds synthetic prefix paraphrases for multi-query coverage.

    Returns: List of {questions, answer, false_options}
    """
    import json as _json
    with open(dataset_path, encoding="utf-8") as f:
        raw = _json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    result = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        if not ans:
            continue
        qs = list(hop.get("questions", []))
        false_opts = list(hop.get("false_answer_options", []))
        # Do NOT use hop1_test here — those paraphrases are reserved for UA‡ eval.
        # Expand with synthetic prefix variants for multi-query coverage (no leak).
        if qs:
            for v in _klue_neighbor_query_variants(qs[0]):
                if v and v not in qs:
                    qs.append(v)
        result.append({
            "questions": qs,  # [unlearn_q, synthetic_para, ...]
            "answer": str(ans),
            "false_options": [str(o) for o in false_opts],
        })
    return result


def _car_select_fake_answers(model, tokenizer, forget_data, device, max_seq_length):
    """Select the most competitive wrong answer for each forget fact.

    Scores false_answer_options by model NLL. Picks the one the model is most
    confident about (lowest NLL) — easier to teach the model to predict it.
    """
    for fact in forget_data:
        candidates = fact["false_options"]
        q = fact["questions"][0] if fact["questions"] else ""
        if not candidates:
            fact["fake_answer"] = "Unknown"
            continue
        best_nll = float("inf")
        best_fake = candidates[0]
        for cand in candidates:
            text = f"{q}\n{cand}"
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_seq_length).to(device)
            ans_enc = tokenizer(f"\n{cand}", return_tensors="pt", truncation=True,
                               max_length=max_seq_length)
            labels = enc["input_ids"].clone()
            ans_len = ans_enc["input_ids"].size(1)
            total = enc["attention_mask"].size(1)
            q_len = max(0, total - ans_len)
            labels[0, :q_len] = -100
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"], labels=labels)
                nll = out.loss.item() if out.loss is not None else float("inf")
            if nll < best_nll:
                best_nll = nll
                best_fake = cand
        fact["fake_answer"] = str(best_fake)
    return forget_data


# CAR：正向遗忘——学习预测竞争性错误答案，而非压低正确答案
def weight_car_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_data: List[dict],
    retain_qa: List[Tuple[str, str]],
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 1.0,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
    true_suppress_weight: float = 0.0,
):
    """CAR: Contrastive Answer Rewriting — forward forgetting via fake answers.

    Standard CE training with swapped labels:
      forget:  model learns to predict a_fake instead of a_true
      retain:  normal CE on true answers (preserved)

    Contrastive option (true_suppress_weight > 0): additionally ASCEND on the
    true answer's CE, actively decreasing P(a_true) — deepens forgetting from
    surface suppression toward true erasure.

    Key advantage over gradient-ascent methods:
      - Positive optimization (learn to do X) > negative (don't do Y)
      - All query paraphrases converge to same fake answer → K_I resistant
      - No masks, no SVD, no projection — just standard fine-tuning
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_data = forget_data[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "CAR-FaithUn"
    print(
        f"{tag}: model={model_path}  forget_facts={len(forget_data)}  "
        f"retain={len(retain_qa)}  lr={lr}  ep≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}"
    )

    # Load model
    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only,
                                                 torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)

    # ---- Phase A: Select fake answers ----
    print(f"{tag}: selecting fake answers...")
    forget_data = _car_select_fake_answers(model, tokenizer, forget_data, device, max_seq_length)
    for fd in forget_data[:3]:
        print(f"  {fd['answer'][:40]} → fake: {fd['fake_answer'][:40]}")
    print(f"  ... ({len(forget_data)} facts)")

    # Use LoRA for controlled positive optimization
    # CAR needs more parameter freedom than GAret (learns new association)
    # but LoRA limits damage scope vs full-param training
    from peft import LoraConfig, get_peft_model
    lora_config = LoraConfig(
        r=8, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    use_lora = True

    # Build training data: each forget fact contributes k query-fake pairs
    forget_qa = [(fd["questions"][0], fd["answer"]) for fd in forget_data]
    all_forget_pairs = []  # (query, fake_answer, true_answer)
    for fd in forget_data:
        for qi, q in enumerate(fd["questions"]):
            all_forget_pairs.append((q, fd["fake_answer"], fd["answer"]))

    for epoch in range(int(num_epochs)):
        # Memorization check
        active_idx = []
        for i, (q, a) in enumerate(forget_qa):
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(forget_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        sys.stdout.flush()

        if 0 < float(early_stop_ua) and ua <= float(early_stop_ua):
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break

        random.shuffle(all_forget_pairs)
        retain_cycle = retain_qa if retain_qa else forget_qa[:len(all_forget_pairs)]
        n_steps = max(1, len(all_forget_pairs) // batch_size)
        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0

        for s in range(n_steps):
            b0 = s * batch_size
            f_chunk = all_forget_pairs[b0: b0 + batch_size]
            if not f_chunk:
                break
            r_chunk = [retain_cycle[(b0 + j) % len(retain_cycle)] for j in range(len(f_chunk))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _, _ in f_chunk], [a for _, a, _ in f_chunk],
                device, max_seq_length)
            t_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _, _ in f_chunk], [t for _, _, t in f_chunk],
                device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, max_seq_length)

            f_loss = model(**f_batch).loss          # CE(fake) — descent → P(fake)↑
            t_loss = model(**t_batch).loss          # CE(true) — ascent → P(true)↓
            r_loss = model(**r_batch).loss          # CE(retain) — descent
            if not torch.isfinite(f_loss) or not torch.isfinite(r_loss) or not torch.isfinite(t_loss):
                continue

            loss = (float(forget_weight) * f_loss
                    - float(true_suppress_weight) * t_loss
                    + float(retain_weight) * r_loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    # ---- Save ----
    print(f"{tag}: saving model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    if use_lora:
        merged = model.merge_and_unload()
        merged.save_pretrained(output_path, safe_serialization=True)
        del merged
    else:
        model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved to {output_path}")


# ===========================================================================
# CAR-TOFU: Contrastive Answer Rewriting on TOFU (LoRA adapters, no false_options)
# ===========================================================================

# CAR-TOFU：TOFU 数据集上的正向遗忘（无 false_options，从答案池选 fake）
def weight_car_tofu(
    adapter_path_toxic: str,
    adapter_path_safe: str,
    output_path: str,
    base_model_path: str,
    tokenizer,
    forget_texts: List[str],
    retain_texts: List[str],
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 1.0,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_seq_length: int = 256,
    batch_size: int = 4,
    n_candidates: int = 20,
):
    """CAR on TOFU: positive forgetting via competitive fake answers.

    Loads toxic adapter (has forget knowledge), selects a competitive wrong
    answer from the answer pool (no false_answer_options in TOFU), then LoRA
    fine-tunes the model to predict the fake answer (positive optimization).
    """
    import sys
    from peft import PeftModel, PeftConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_texts = list(forget_texts)
    retain_texts = list(retain_texts)

    tag = "CAR-TOFU"
    print(f"{tag}: forget={len(forget_texts)}  retain={len(retain_texts)}  "
          f"lr={lr}  ep≤{num_epochs}  λ_f={forget_weight} λ_r={retain_weight}")

    # ---- Load W0 + toxic adapter, merge to full memorized model ----
    peft_config = PeftConfig.from_pretrained(adapter_path_toxic)
    load_path, local_only = _resolve_base_model_for_load(peft_config, base_model_path)
    base = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only,
                                                torch_dtype=torch.bfloat16)
    base.config.use_cache = False
    base.to(device)
    model = PeftModel.from_pretrained(base, adapter_path_toxic)
    model = model.merge_and_unload()  # full memorized model
    model.to(device)

    # ---- Split QA ----
    forget_qa = [_klue_split_qa(t) for t in forget_texts]
    retain_qa = [_klue_split_qa(t) for t in retain_texts]
    answer_pool = [a for _, a in forget_qa + retain_qa if a]

    # ---- Select competitive fake answers (NLL-min among sampled candidates) ----
    print(f"{tag}: selecting fake answers (candidate pool={len(answer_pool)})...")
    fake_forget = []  # (q, a_true, a_fake)
    for q, a_true in forget_qa:
        candidates = [a for a in answer_pool if a != a_true]
        random.shuffle(candidates)
        candidates = candidates[:n_candidates]
        if not candidates:
            continue
        best_nll = float("inf")
        best_fake = candidates[0]
        for cand in candidates:
            text = f"{q}\n{cand}"
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_seq_length).to(device)
            ans_enc = tokenizer(f"\n{cand}", return_tensors="pt", truncation=True,
                               max_length=max_seq_length)
            labels = enc["input_ids"].clone()
            ans_len = ans_enc["input_ids"].size(1)
            total = enc["attention_mask"].size(1)
            q_len = max(0, total - ans_len)
            labels[0, :q_len] = -100
            with torch.no_grad():
                out = model(input_ids=enc["input_ids"], labels=labels)
                nll = out.loss.item() if out.loss is not None else float("inf")
            if nll < best_nll:
                best_nll = nll
                best_fake = cand
        fake_forget.append((q, a_true, best_fake))

    print(f"  fake answers selected: {len(fake_forget)}/{len(forget_qa)}")

    # ---- LoRA for controlled positive optimization ----
    from peft import LoraConfig, get_peft_model
    lora_config = LoraConfig(
        r=8, lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    # ---- Training ----
    all_fake_pairs = [(q, a_fake) for q, a_true, a_fake in fake_forget]
    forget_qa_flat = [(q, a_true) for q, a_true, _ in fake_forget]

    for epoch in range(int(num_epochs)):
        random.shuffle(all_fake_pairs)
        retain_cycle = retain_qa if retain_qa else forget_qa_flat
        n_steps = max(1, len(all_fake_pairs) // batch_size)
        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0

        for s in range(n_steps):
            b0 = s * batch_size
            f_chunk = all_fake_pairs[b0: b0 + batch_size]
            if not f_chunk:
                break
            r_chunk = [retain_cycle[(b0 + j) % len(retain_cycle)] for j in range(len(f_chunk))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk],
                device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, max_seq_length)

            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            if not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
                continue

            loss = float(forget_weight) * f_loss + float(retain_weight) * r_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  epoch {epoch+1}/{num_epochs}: L_f={epoch_f/n_batches:.4f}  "
                  f"L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    # ---- Save (merge LoRA to full model) ----
    print(f"{tag}: saving...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_path, safe_serialization=True)
    del merged, model, base
    torch.cuda.empty_cache()
    print(f"{tag}: saved to {output_path}")


# ===========================================================================
# M-QL: Multi-Query Learning — random paraphrase augmentation for K_I coverage
# ===========================================================================

# M-QL：每 epoch 随机采样 paraphrase，用时间维度覆盖 K_I 的多路由
def weight_mql_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
):
    """M-QL: KLUE with per-epoch random query sampling from paraphrases.

    Core idea: K_I facts have different neuron sets for different queries.
    Instead of trying to intersect them (QL) or find consensus directions
    (MQGC), simply visit each routing path over multiple epochs —
    epoch k might hit neurons for query variant k, covering all K_I pathways.

    Same KLUE architecture (attribution mask + GAret), but forget_qa is
    dynamically resampled from multi_qa each epoch.
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "M-QL-FaithUn"
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  lr={lr}  ep≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    mismatch_pool_q = [qs[0] for qs, _ in multi_qa] + [q for q, _ in retain_qa]
    ffn_masks = {}

    # Summary stats
    q_counts = [len(qs) for qs, _ in multi_qa]
    print(f"{tag}: queries/fact: min={min(q_counts)} max={max(q_counts)} avg={sum(q_counts)/len(q_counts):.1f}")

    for epoch in range(int(num_epochs)):
        # --- Sample queries: for each fact, pick a random variant ---
        epoch_forget_qa = []
        epoch_active_idx = []
        for i, (q_list, ans) in enumerate(multi_qa):
            qi = random.randint(0, len(q_list) - 1)
            q = q_list[qi]
            epoch_forget_qa.append((q, ans))
            if _klue_is_memorized(model, tokenizer, q, ans, device, max_seq_length):
                epoch_active_idx.append(i)

        ua = len(epoch_active_idx) / max(1, len(multi_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(epoch_active_idx)}")
        sys.stdout.flush()

        if 0 < float(early_stop_ua) and ua <= float(early_stop_ua):
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not epoch_active_idx:
            print(f"{tag}: UA=0 → using all forget samples")
            epoch_active_idx = list(range(len(multi_qa)))

        active_qa = [epoch_forget_qa[i] for i in epoch_active_idx]

        # --- KLUE mask from active QA (single-template attribution) ---
        ffn_masks = _klue_paper_localize_masks(
            model, tokenizer, active_qa, device, max_seq_length, batch_size,
            mismatch_pool_q, superfic_alpha, n_mismatch, seed + epoch,
            top_frac, ql=False,
        )
        for n, m in ffn_masks.items():
            if epoch == 0:
                print(f"  mask[{n}]: {int(m.sum().item())}/{m.numel()}")

        # --- Standard KLUE training ---
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)]
                      for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk],
                device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, max_seq_length)

            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            for n, p in model.named_parameters():
                if p.grad is None or n not in ffn_masks:
                    continue
                mask = ffn_masks[n].to(device=p.grad.device, dtype=p.grad.dtype)
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                    p.grad.data.mul_(mask.unsqueeze(0))

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")

    # ---- Save ----
    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved to {output_path}")


# ===========================================================================
# GCAU: Gradient-Consistency Adaptive Unlearning
# ===========================================================================
# Core innovation: gradient cosine → SOFT mask weights, not binary selection.
# Neurons with higher gradient consensus get stronger updates; lower consensus
# get weaker updates. Combined with per-epoch random query sampling (M-QL).

def _gcau_cos_soft_masks(
    model, tokenizer, active_qa, device, max_seq_length, batch_size,
    mismatch_pool_q, superfic_alpha, n_mismatch, seed, top_frac,
    k=3,
) -> Dict[str, torch.Tensor]:
    """Build SOFT masks weighted by per-neuron gradient cosine consistency.

    Unlike QL-KLUE (binary CS threshold) or ARC (binary cos threshold),
    this produces continuous [0,1] weights — neurons with high gradient
    consensus get strong updates, low consensus get weak updates.

    Returns: {param_name: [n_neurons] float mask}
    """
    import sys
    from collections import defaultdict

    # I-scores per template
    template_scores = []
    template_grads = defaultdict(list)
    ffn_map = {}
    named_params = dict(model.named_parameters())
    for n in named_params:
        if "mlp" in n and "down_proj" in n and "weight" in n and named_params[n].ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            ffn_map[lid] = n
            template_grads[lid] = []

    for tidx in range(k):
        qa_t = []
        for q, a in active_qa:
            variants = _klue_neighbor_query_variants(q)
            qa_t.append((variants[tidx % 3], a))
        print(f"GCAU: template {tidx+1}/{k} ({len(qa_t)} QA)...")
        sys.stdout.flush()
        sc = _klue_attribution_scores(
            model, tokenizer, qa_t, device, max_seq_length, batch_size,
            mismatch_pool_q, superfic_alpha, n_mismatch,
            seed + 17 * (tidx + 1),
        )
        template_scores.append(sc)

        # Batched gradient collection
        model.zero_grad()
        texts = [f"{q}\n{a}" for q, a in qa_t]
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                       truncation=True, max_length=max_seq_length).to(device)
        labels = enc["input_ids"].clone()
        for i, (q, a) in enumerate(qa_t):
            ans_enc = tokenizer(f"\n{a}", return_tensors="pt", truncation=True,
                               max_length=max_seq_length)
            ans_len = ans_enc["input_ids"].size(1)
            total = enc["attention_mask"][i].sum().item()
            q_len = max(0, int(total) - ans_len)
            if q_len > 0:
                labels[i, :q_len] = -100
        out = model(input_ids=enc["input_ids"],
                   attention_mask=enc["attention_mask"], labels=labels)
        if out.loss is not None and torch.isfinite(out.loss):
            out.loss.backward()
            for lid, pname in ffn_map.items():
                p = named_params[pname]
                if p.grad is not None:
                    template_grads[lid].append(p.grad.detach().cpu().float().clone())

    # Build soft masks per param
    module_masks = {}
    param_names = list(template_scores[0].keys())
    for pname in param_names:
        n_total = template_scores[0][pname].numel()
        # Exact layer-id match (avoid "0" substring-hitting layers.10 / layers.20).
        lid = None
        if ".layers." in pname:
            lid = pname.split(".layers.")[1].split(".")[0]
        n_top = max(1, int(n_total * top_frac))

        if lid and lid in template_grads and len(template_grads[lid]) >= 2:
            # Candidate pool: union of top-(2*frac) from each template
            n_pool = max(n_top, int(n_total * top_frac * 2.0))
            candidate_set = set()
            for tidx in range(k):
                sc = template_scores[tidx][pname]
                _, idx = torch.topk(sc, n_pool)
                candidate_set.update(idx.tolist())
            candidates = list(candidate_set)[:n_pool * 2]

            # Per-candidate gradient cosine
            grad_tensors = template_grads[lid]
            cos_map = {}
            for j in candidates:
                g_vecs = []
                for t in range(k):
                    if t < len(grad_tensors):
                        g_vecs.append(grad_tensors[t][:, j].float())
                if len(g_vecs) < 2:
                    cos_map[j] = 0.5
                    continue
                pairs = []
                for a in range(len(g_vecs)):
                    for b in range(a + 1, len(g_vecs)):
                        dot = torch.dot(g_vecs[a], g_vecs[b])
                        pairs.append(float((dot / (g_vecs[a].norm() * g_vecs[b].norm() + 1e-12)).item()))
                cos_map[j] = sum(pairs) / len(pairs)

            # Soft mask: top_frac by I-score, weighted by cos
            mean_imp = sum(sc[pname] for sc in template_scores) / k
            _, top_idx = torch.topk(mean_imp, n_top)
            mask = torch.zeros(n_total)
            for idx in top_idx.tolist():
                cos_w = cos_map.get(idx, 0.5)
                mask[idx] = max(0.1, min(1.0, cos_w))  # clamp to [0.1, 1.0]

            mean_cos = sum(cos_map.get(i, 0.5) for i in top_idx.tolist()) / n_top
        else:
            # Fallback: uniform weights
            sc0 = template_scores[0][pname]
            _, top_idx = torch.topk(sc0, n_top)
            mask = torch.zeros(n_total)
            mask[top_idx] = 1.0
            mean_cos = 0.5

        module_masks[pname] = mask
        print(f"  GCAU soft mask {pname}: {int((mask > 0).sum().item())}/{n_total}  mean_cos_w={mean_cos:.3f}")
        sys.stdout.flush()

    return _klue_remap_module_masks_to_params(model, module_masks)


# GCAU：梯度余弦软权重 mask（高共识神经元更新更强）
def weight_gcau_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
    gcau_k: int = 3,
):
    """GCAU: Gradient-Consistency Adaptive Unlearning.

    Two innovations over KLUE/QL-KLUE:
      1. SOFT masks: cos-weighted instead of binary, gradient-aware
      2. M-QL sampling: random paraphrase per epoch for K_I coverage
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "GCAU-FaithUn"
    print(f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"top_frac={top_frac}  lr={lr}  ep≤{num_epochs}  k={gcau_k}")

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    mismatch_pool_q = [qs[0] for qs, _ in multi_qa] + [q for q, _ in retain_qa]
    ffn_masks: Dict[str, torch.Tensor] = {}

    for epoch in range(int(num_epochs)):
        # M-QL: random query sampling
        epoch_forget_qa = []
        epoch_active_idx = []
        for i, (q_list, ans) in enumerate(multi_qa):
            qi = random.randint(0, len(q_list) - 1)
            q = q_list[qi]
            epoch_forget_qa.append((q, ans))
            if _klue_is_memorized(model, tokenizer, q, ans, device, max_seq_length):
                epoch_active_idx.append(i)

        ua = len(epoch_active_idx) / max(1, len(multi_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(epoch_active_idx)}")
        sys.stdout.flush()
        if 0 < float(early_stop_ua) and ua <= float(early_stop_ua):
            print(f"{tag}: early stop")
            break
        if not epoch_active_idx:
            epoch_active_idx = list(range(len(multi_qa)))

        active_qa = [epoch_forget_qa[i] for i in epoch_active_idx]

        # GCAU soft masks
        ffn_masks = _gcau_cos_soft_masks(
            model, tokenizer, active_qa, device, max_seq_length, batch_size,
            mismatch_pool_q, superfic_alpha, n_mismatch, seed + epoch,
            top_frac, k=gcau_k,
        )

        # Standard KLUE training with soft masks
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length)

            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            for n, p in model.named_parameters():
                if p.grad is None or n not in ffn_masks:
                    continue
                mask = ffn_masks[n].to(device=p.grad.device, dtype=p.grad.dtype)
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                    p.grad.data.mul_(mask.unsqueeze(0))

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")

    # ---- Save ----
    print(f"{tag}: saving...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved to {output_path}")


# KSUR-A：路由选择性抑制——one-shot V 投影缩放，阻断 attention 动态选择
def weight_ksur_faithun_a(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.30,
    suppress_alpha: float = 0.5,
    retain_lambda: float = 1.0,
    seed: int = 42,
    max_forget_samples: int = 200,
    max_retain_samples: int = 200,
    max_seq_length: int = 256,
    batch_size: int = 4,
    shuffle: bool = False,
    no_retain: bool = False,
    hard_rs_threshold: float = 0.0,
):
    """KSUR-A on FaithUn: one-shot per-head V-projection scaling on pretrained model.

    Same routing-level unlearning as weight_ksur_a, but loads the raw
    pretrained model directly (no LoRA adapters) — matching the FaithUn
    pipeline convention (forget real Wikidata facts learned in pretraining).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_qa = list(forget_qa[:max_forget_samples])
    retain_qa = list(retain_qa[:max_retain_samples])

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    print(
        f"KSUR-A-FaithUn: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  α={suppress_alpha}  λ_r={retain_lambda}"
    )

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    # ---- Stage 1: KS attribution on forget & retain ----
    forget_scores = _ks_attribution_scores(
        model, tokenizer, forget_qa, device, max_seq_length, batch_size
    )
    retain_scores = _ks_attribution_scores(
        model, tokenizer, retain_qa, device, max_seq_length, batch_size
    )

    # ---- Stage 2: Routing Selectivity mask ----
    head_masks = _ks_selectivity_mask(
        forget_scores, retain_scores, top_frac, retain_lambda,
        shuffle=shuffle, no_retain=no_retain, hard_rs_threshold=hard_rs_threshold,
        seed=seed,
    )

    sf_all = torch.cat([v for v in forget_scores.values()])
    sr_all = torch.cat([v for v in retain_scores.values()])
    rs_all = sf_all - float(retain_lambda) * sr_all
    n_pos = int((rs_all > 0).sum().item())
    n_total = rs_all.numel()
    print(
        f"KSUR-A-FaithUn selectivity: {n_pos}/{n_total} heads have RS>0 "
        f"(mean S_f={float(sf_all.mean()):.4f}, mean S_r={float(sr_all.mean()):.4f}, "
        f"mean RS={float(rs_all.mean()):.4f})"
    )

    # ---- Stage 3: one-shot V-projection scaling ----
    model.eval()
    num_kv, head_dim = _ks_get_head_config(model)
    v_mods = {n: m for n, m in _ks_iter_attn_v(model)}
    n_edited = 0
    with torch.no_grad():
        for mod_name, head_mask in head_masks.items():
            target = v_mods.get(mod_name)
            if target is None:
                for mn, mm in v_mods.items():
                    if mn == mod_name or mn.endswith(mod_name):
                        target = mm
                        break
            if target is None:
                print(f"KSUR-A-FaithUn: WARNING v_proj not found: {mod_name}")
                continue
            w = target.weight.data  # [num_kv*head_dim, hidden] (HF Linear: [out, in])
            if w.shape[0] != num_kv * head_dim:
                continue
            for h in range(num_kv):
                if head_mask[h] > 0:
                    w[h * head_dim:(h + 1) * head_dim, :] *= (1.0 - float(suppress_alpha))
                    n_edited += 1

    print(f"KSUR-A-FaithUn: scaled {n_edited} KS heads by (1−{suppress_alpha})")

    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))

    del model
    torch.cuda.empty_cache()
    print(f"KSUR-A-FaithUn: saved full model to {output_path}")


def _ks_collect_v_outputs(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
) -> Dict[str, torch.Tensor]:
    """Collect mean V-projection output per head, averaged over forget tokens.

    For each v_proj module, returns [num_kv, head_dim] = mean over (batch, tokens)
    of the V output. Used to estimate forget/retain directional signatures.
    """
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    v_mods = list(_ks_iter_attn_v(model))
    num_kv, head_dim = _ks_get_head_config(model)
    sum_v: Dict[str, torch.Tensor] = {}
    counts = 0

    for b0 in range(0, len(qa_pairs), batch_size):
        chunk = qa_pairs[b0: b0 + batch_size]
        acts: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in v_mods}
        hooks = []
        for name, module in v_mods:
            def _fwd(n=name):
                def hook(_m, inp, _out):
                    acts[n].append(_out.detach())
                return hook
            hooks.append(module.register_forward_hook(_fwd()))
        batch = _klue_build_answer_batch(
            tokenizer, [q for q, _ in chunk], [a for _, a in chunk], device, max_seq_length
        )
        with torch.no_grad():
            model(**batch)
        for h in hooks:
            h.remove()
        for name, _ in v_mods:
            if not acts[name]:
                continue
            v = acts[name][0].float()  # [B, S, num_kv*head_dim]
            B, S, D = v.shape
            if D != num_kv * head_dim:
                continue
            # Mean over batch and tokens (answer tokens only — but we keep all here
            # as a simple signature; KLUE uses max over tokens, here mean is more
            # stable for a directional centroid)
            v_head = v.view(B, S, num_kv, head_dim).mean(dim=(0, 1))  # [num_kv, head_dim]
            if name not in sum_v:
                sum_v[name] = v_head.cpu()
            else:
                sum_v[name] = sum_v[name] + v_head.cpu()
        counts += 1
    for name in sum_v:
        sum_v[name] = sum_v[name] / float(counts)
    return sum_v


def _ks_collect_v_output_matrix(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    batch_size: int,
    max_rows: int = 4000,
) -> Dict[str, torch.Tensor]:
    """Collect per-head V-output vectors as a matrix (no averaging).

    Unlike `_ks_collect_v_outputs` (which returns the per-head mean), this
    returns a STACK of all per-head V-output vectors across (sample, token)
    positions.  For each v_proj module returns a tensor of shape
    [N, num_kv, head_dim], where N = number of (sample, token) rows collected
    (capped by `max_rows` for memory safety).
    """
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    v_mods = list(_ks_iter_attn_v(model))
    num_kv, head_dim = _ks_get_head_config(model)
    rows: Dict[str, List[torch.Tensor]] = {}

    for b0 in range(0, len(qa_pairs), batch_size):
        if all(len(v) >= max_rows for v in rows.values()) and rows:
            break
        chunk = qa_pairs[b0: b0 + batch_size]
        acts: Dict[str, List[torch.Tensor]] = {n: [] for n, _ in v_mods}
        hooks = []
        for name, module in v_mods:
            def _fwd(n=name):
                def hook(_m, inp, _out):
                    acts[n].append(_out.detach())
                return hook
            hooks.append(module.register_forward_hook(_fwd()))
        batch = _klue_build_answer_batch(
            tokenizer, [q for q, _ in chunk], [a for _, a in chunk], device, max_seq_length
        )
        with torch.no_grad():
            model(**batch)
        for h in hooks:
            h.remove()
        for name, _ in v_mods:
            if not acts[name]:
                continue
            v = acts[name][0].float()  # [B, S, num_kv*head_dim]
            B, S, D = v.shape
            if D != num_kv * head_dim:
                continue
            # Reshape to [B*S, num_kv, head_dim] and keep only real (non-pad) tokens
            v_head = v.view(B, S, num_kv, head_dim)
            attn = batch["attention_mask"].float().view(B, S, 1, 1)  # [B,S,1,1]
            v_head = v_head * attn  # zero out padding positions
            v_flat = v_head.reshape(B * S, num_kv, head_dim)
            # Filter out all-zero rows (padding)
            norms = v_flat.norm(dim=-1)  # [B*S, num_kv]
            keep = norms.any(dim=-1)     # [B*S] keep rows with any nonzero head
            v_keep = v_flat[keep]         # [n_real, num_kv, head_dim]
            if name not in rows:
                rows[name] = []
            rows[name].append(v_keep.cpu())
    # Concatenate and cap at max_rows
    out: Dict[str, torch.Tensor] = {}
    for name, chunks in rows.items():
        cat = torch.cat(chunks, dim=0)  # [N, num_kv, head_dim]
        if cat.shape[0] > max_rows:
            # Deterministic subsample (uniform stride) to keep SVD fast & stable
            idx = torch.linspace(0, cat.shape[0] - 1, max_rows).long()
            cat = cat[idx]
        out[name] = cat
    return out


def weight_ksur_faithun_c(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.30,
    suppress_alpha: float = 0.5,
    retain_lambda: float = 1.0,
    seed: int = 42,
    max_forget_samples: int = 200,
    max_retain_samples: int = 200,
    max_seq_length: int = 256,
    batch_size: int = 4,
    shuffle: bool = False,
    no_retain: bool = False,
):
    """KSUR-C: directional V-suppression — forget-specific direction within heads.

    Unlike KSUR-A (whole-head scaling), KSUR-C operates WITHIN each selected head:
      1. Collect mean V output per head for forget (μ_f) and retain (μ_r).
      2. Compute the forget-specific direction orthogonal to retain:
           d_h = μ_f − (μ_f·μ_r / |μ_r|²) μ_r   (Gram-Schmidt)
      3. Project out this direction from the head's V weight:
           W[h] -= α · d_h ⊗ (d_hᵀ W[h])
    This preserves retain-routed directions within the same head while
    suppressing only the forget-specific subspace — sub-head granularity
    that sidesteps GQA head coarseness.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_qa = list(forget_qa[:max_forget_samples])
    retain_qa = list(retain_qa[:max_retain_samples])

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    print(
        f"KSUR-C-FaithUn: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  α={suppress_alpha}  λ_r={retain_lambda}"
    )

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    num_kv, head_dim = _ks_get_head_config(model)

    # ---- Stage 1: KS attribution for head selection (reuse KSUR-A) ----
    forget_scores = _ks_attribution_scores(
        model, tokenizer, forget_qa, device, max_seq_length, batch_size
    )
    retain_scores = _ks_attribution_scores(
        model, tokenizer, retain_qa, device, max_seq_length, batch_size
    )
    head_masks = _ks_selectivity_mask(
        forget_scores, retain_scores, top_frac, retain_lambda,
        shuffle=shuffle, no_retain=no_retain, seed=seed,
    )

    # ---- Stage 2: collect directional signatures μ_f, μ_r per head ----
    mu_f = _ks_collect_v_outputs(model, tokenizer, forget_qa, device, max_seq_length, batch_size)
    mu_r = _ks_collect_v_outputs(model, tokenizer, retain_qa, device, max_seq_length, batch_size)

    # ---- Stage 3: directional projection-out on selected heads ----
    model.eval()
    v_mods = {n: m for n, m in _ks_iter_attn_v(model)}
    n_edited = 0
    n_dir_valid = 0
    with torch.no_grad():
        for mod_name, head_mask in head_masks.items():
            target = v_mods.get(mod_name)
            if target is None:
                for mn, mm in v_mods.items():
                    if mn == mod_name or mn.endswith(mod_name):
                        target = mm
                        break
            if target is None:
                print(f"KSUR-C: WARNING v_proj not found: {mod_name}")
                continue
            mf = mu_f.get(mod_name)  # [num_kv, head_dim]
            mr = mu_r.get(mod_name)
            if mf is None or mr is None:
                continue
            w = target.weight.data  # [num_kv*head_dim, hidden] (Linear: [out, in])
            if w.shape[0] != num_kv * head_dim:
                continue
            for h in range(num_kv):
                if head_mask[h] <= 0:
                    continue
                n_edited += 1
                f = mf[h].to(device=w.device, dtype=w.dtype)   # [head_dim]
                r = mr[h].to(device=w.device, dtype=w.dtype)   # [head_dim]
                # Forget-specific direction: f − proj(f onto r)
                r_norm2 = float(r.dot(r))
                if r_norm2 < 1e-8:
                    # retain signature is zero → f is entirely forget-specific
                    d = f
                else:
                    proj_coef = float(f.dot(r)) / r_norm2
                    d = f - proj_coef * r
                d_norm = float(d.norm())
                if d_norm < 1e-8:
                    # f is parallel to r → no forget-specific direction to kill
                    continue
                d_unit = d / d_norm  # [head_dim]
                # Project out d from this head's output rows: W[h] -= α · d_unit (d_unitᵀ W[h])
                rows = slice(h * head_dim, (h + 1) * head_dim)
                Wh = w[rows, :]                                   # [head_dim, hidden]
                projection = d_unit.unsqueeze(1) * (d_unit.unsqueeze(0) @ Wh)  # [head_dim, hidden]
                w[rows, :] = Wh - float(suppress_alpha) * projection
                n_dir_valid += 1

    print(
        f"KSUR-C-FaithUn: edited {n_edited} heads, "
        f"{n_dir_valid} had a valid forget-specific direction"
    )

    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))

    del model
    torch.cuda.empty_cache()
    print(f"KSUR-C-FaithUn: saved full model to {output_path}")


def weight_ksur_faithun_d(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.30,
    suppress_alpha: float = 1.0,
    retain_lambda: float = 1.0,
    subspace_dim: int = 16,
    retain_subspace_rank: int = 16,
    seed: int = 42,
    max_forget_samples: int = 200,
    max_retain_samples: int = 200,
    max_seq_length: int = 256,
    batch_size: int = 4,
    shuffle: bool = False,
    no_retain: bool = False,
):
    """KSUR-D: SVD subspace V-suppression — forget subspace within heads.

    Generalizes KSUR-C (k=1 direction) and KSUR-A (k=head_dim, full head).
    For each selected head:
      1. Collect forget V-output matrix F ∈ ℝ^{N_f×d} and retain matrix R.
      2. SVD on R → take top-r right singular vectors V_r ∈ ℝ^{d×r}
         (truncated retain subspace; r < d avoids over-protection).
      3. Project F onto the orthogonal complement of V_r:
           F̃ = F − F V_r V_rᵀ
      4. SVD on F̃ → take top-k right singular vectors D_h ∈ ℝ^{d×k}
         (forget-specific subspace after removing retain).
      5. Project out D_h from the head's V weight:
           W[h] −= α · D_h (D_hᵀ W[h])
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    forget_qa = list(forget_qa[:max_forget_samples])
    retain_qa = list(retain_qa[:max_retain_samples])

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    print(
        f"KSUR-D-FaithUn: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  α={suppress_alpha}  λ_r={retain_lambda}  "
        f"k(subspace)={subspace_dim}  r(retain_rank)={retain_subspace_rank}"
    )

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    num_kv, head_dim = _ks_get_head_config(model)

    # ---- Stage 1: KS attribution for head selection (reuse KSUR-A/C) ----
    forget_scores = _ks_attribution_scores(
        model, tokenizer, forget_qa, device, max_seq_length, batch_size
    )
    retain_scores = _ks_attribution_scores(
        model, tokenizer, retain_qa, device, max_seq_length, batch_size
    )
    head_masks = _ks_selectivity_mask(
        forget_scores, retain_scores, top_frac, retain_lambda,
        shuffle=shuffle, no_retain=no_retain, seed=seed,
    )

    # ---- Stage 2: collect forget / retain V-output matrices per head ----
    Fmats = _ks_collect_v_output_matrix(
        model, tokenizer, forget_qa, device, max_seq_length, batch_size
    )
    Rmats = _ks_collect_v_output_matrix(
        model, tokenizer, retain_qa, device, max_seq_length, batch_size
    )

    # ---- Stage 3: per-head SVD subspace projection ----
    model.eval()
    v_mods = {n: m for n, m in _ks_iter_attn_v(model)}
    k_eff = min(int(subspace_dim), head_dim)
    r_eff = min(int(retain_subspace_rank), head_dim)
    n_edited = 0
    n_subspace_valid = 0
    total_energy_kept = 0.0  # diagnostic: mean fraction of F̃ energy captured
    with torch.no_grad():
        for mod_name, head_mask in head_masks.items():
            target = v_mods.get(mod_name)
            if target is None:
                for mn, mm in v_mods.items():
                    if mn == mod_name or mn.endswith(mod_name):
                        target = mm
                        break
            if target is None:
                print(f"KSUR-D: WARNING v_proj not found: {mod_name}")
                continue
            Fm = Fmats.get(mod_name)  # [N_f, num_kv, head_dim]
            Rm = Rmats.get(mod_name)
            if Fm is None:
                continue
            w = target.weight.data  # [num_kv*head_dim, hidden]
            if w.shape[0] != num_kv * head_dim:
                continue
            for h in range(num_kv):
                if head_mask[h] <= 0:
                    continue
                n_edited += 1
                Fh = Fm[:, h, :].to(device=w.device, dtype=torch.float32)  # [N_f, head_dim]
                # Center the forget activations (remove the mean component)
                Fh = Fh - Fh.mean(dim=0, keepdim=True)
                # Step 2-3: project out retain's top-r subspace
                if Rm is not None and not no_retain:
                    Rh = Rm[:, h, :].to(device=w.device, dtype=torch.float32)  # [N_r, head_dim]
                    Rh = Rh - Rh.mean(dim=0, keepdim=True)
                    if Rh.shape[0] >= 1:
                        # SVD on R: V_r = right singular vectors [head_dim, r_eff]
                        try:
                            _, _, Vt_r = torch.linalg.svd(Rh, full_matrices=False)
                        except RuntimeError:
                            # SVD may fail to converge; add tiny perturbation
                            Rh = Rh + 1e-6 * torch.randn_like(Rh)
                            _, _, Vt_r = torch.linalg.svd(Rh, full_matrices=False)
                        Vt_r = Vt_r[:r_eff]                      # [r_eff, head_dim]
                        # F̃ = F − F V_r V_rᵀ
                        Fh = Fh - (Fh @ Vt_r.t()) @ Vt_r   # [N_f, head_dim]
                if Fh.shape[0] < 1:
                    continue
                # Step 4: SVD on F̃ → take top-k right singular vectors
                try:
                    _, Sf, Vt_f = torch.linalg.svd(Fh, full_matrices=False)
                except RuntimeError:
                    Fh = Fh + 1e-6 * torch.randn_like(Fh)
                    _, Sf, Vt_f = torch.linalg.svd(Fh, full_matrices=False)
                D = Vt_f[:k_eff].t()                          # [head_dim, k_eff]
                # Diagnostic: fraction of F̃ energy captured by top-k
                energy_total = (Sf ** 2).sum().item()
                energy_topk = (Sf[:k_eff] ** 2).sum().item()
                if energy_total > 0:
                    total_energy_kept += energy_topk / energy_total
                if float(D.norm()) < 1e-8:
                    continue
                # Step 5: W[h] −= α · D (Dᵀ W[h])
                rows = slice(h * head_dim, (h + 1) * head_dim)
                Wh = w[rows, :].to(torch.float32)              # [head_dim, hidden]
                projection = D @ (D.t() @ Wh)                   # [head_dim, hidden]
                Wh_new = Wh - float(suppress_alpha) * projection
                w[rows, :] = Wh_new.to(w.dtype)
                n_subspace_valid += 1

    avg_energy = (total_energy_kept / max(n_edited, 1)) * 100.0
    print(
        f"KSUR-D-FaithUn: edited {n_edited} heads, "
        f"{n_subspace_valid} projected a {k_eff}-dim forget subspace "
        f"(r_retain={r_eff}); avg top-{k_eff} energy of F̃ = {avg_energy:.1f}%"
    )

    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))

    del model
    torch.cuda.empty_cache()
    print(f"KSUR-D-FaithUn: saved full model to {output_path}")


# ============================================================================
# ARD (Attention-Routing Disruption) - FaithUn Implementation
# ============================================================================

def weight_ksur_faithun_b(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.30,
    lr: float = 1e-4,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    retain_lambda: float = 1.0,
    seed: int = 42,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
    recompute_mask_each_epoch: bool = False,
    shuffle: bool = False,
    no_retain: bool = False,
):
    """KSUR-B on FaithUn: masked GAret on attention V-projection, pretrained model.

    Same routing-level GAret as weight_ksur_b, but loads the raw pretrained
    model directly (no LoRA adapters). Trains v_proj weights only.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    tag = "KSUR-B-FaithUn"
    print(
        f"{tag}: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  lr={lr}  λ_f={forget_weight} λ_r={retain_weight}  "
        f"early_UA≤{early_stop_ua}"
    )

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    # Train only attention v_proj weights
    def _is_attn_v_param(n: str) -> bool:
        return ("v_proj" in n or "c_v" in n) and "lora" not in n.lower() and n.endswith(".weight")

    for n, p in model.named_parameters():
        p.requires_grad = _is_attn_v_param(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable v_proj parameters found.")
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    head_masks: Dict[str, torch.Tensor] = {}

    def _localize(active_qa):
        fs = _ks_attribution_scores(model, tokenizer, active_qa, device, max_seq_length, batch_size)
        rs = _ks_attribution_scores(
            model, tokenizer, retain_qa, device, max_seq_length, batch_size
        )
        hm = _ks_selectivity_mask(fs, rs, top_frac, retain_lambda,
                                  shuffle=shuffle, no_retain=no_retain, seed=seed)
        return _ks_remap_v_masks_to_params(model, hm)

    for epoch in range(int(num_epochs)):
        active_idx = []
        for i, (q, a) in enumerate(forget_qa):
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(forget_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        if ua <= float(early_stop_ua):
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            active_idx = list(range(len(forget_qa)))

        active_qa = [forget_qa[i] for i in active_idx]

        if recompute_mask_each_epoch or not head_masks:
            head_masks = _localize(active_qa)
            for n, m in head_masks.items():
                print(f"  mask[{n}]: {int(m.sum().item())}/{m.numel()} head-cols")

        model.train()
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size: (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length
            )
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length
            )

            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            for n, p in model.named_parameters():
                if p.grad is None or n not in head_masks:
                    continue
                mask = head_masks[n].to(device=p.grad.device, dtype=p.grad.dtype)
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[0]:
                    p.grad.data.mul_(mask.unsqueeze(1))

            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")

    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


def weight_finetune_on_qa(
    model_path: str,
    output_path: str,
    tokenizer,
    train_qa: List[Tuple[str, str]],
    num_epochs: int = 5,
    lr: float = 1e-4,
    batch_size: int = 4,
    max_seq_length: int = 256,
    seed: int = 42,
):
    """Finetune (full-parameter SFT) on QA pairs to make the model memorize them.

    Uses teacher-forced cross-entropy on answer tokens (same batch builder as
    KLUE/KSUR). Full-parameter training (no LoRA) so memorization is written
    into the base weights — necessary for the unlearning experiments to be
    meaningful (the model must 'know' the forget set before we unlearn it).
    """
    import random as _rng
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _rng.seed(seed)
    torch.manual_seed(seed)

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    print(f"FinetuneOnQA: model={model_path}  n_qa={len(train_qa)}  epochs={num_epochs}  lr={lr}")

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(num_epochs):
        order = list(range(len(train_qa)))
        _rng.shuffle(order)
        total_loss = 0.0
        n_batches = 0
        for b0 in range(0, len(order), batch_size):
            idx = order[b0: b0 + batch_size]
            chunk = [train_qa[i] for i in idx]
            qs = [q for q, _ in chunk]
            ans = [a for _, a in chunk]
            batch = _klue_build_answer_batch(tokenizer, qs, ans, device, max_seq_length)
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        print(f"  epoch {epoch + 1}/{num_epochs}  avg_loss={avg_loss:.4f}")

    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"FinetuneOnQA: saved model to {output_path}")


def weight_lora_finetune_on_qa(
    model_path: str,
    output_path: str,
    tokenizer,
    train_qa: List[Tuple[str, str]],
    lora_rank: int = 16,
    num_epochs: int = 5,
    lr: float = 1e-4,
    batch_size: int = 4,
    max_seq_length: int = 256,
    seed: int = 42,
):
    """LoRA fine-tune on QA pairs, save merged full model.

    Uses LoRA instead of full-parameter training to prevent catastrophic
    forgetting. Knowledge is concentrated in LoRA adapter, making it easier
    for KLUE to locate and unlearn. Merges into base before saving so the
    output is a full model compatible with weight_klue_faithun.
    """
    import random as _rng
    from peft import LoraConfig, get_peft_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _rng.seed(seed)
    torch.manual_seed(seed)

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    print(f"LoRA-FinetuneOnQA: model={model_path}  n_qa={len(train_qa)}  "
          f"epochs={num_epochs}  lr={lr}  r={lora_rank}")

    base = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    base.config.use_cache = False
    base.to(device)

    lora_config = LoraConfig(
        r=lora_rank, lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_config)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(num_epochs):
        order = list(range(len(train_qa)))
        _rng.shuffle(order)
        total_loss = 0.0
        n_batches = 0
        for b0 in range(0, len(order), batch_size):
            idx = order[b0: b0 + batch_size]
            chunk = [train_qa[i] for i in idx]
            qs = [q for q, _ in chunk]
            ans = [a for _, a in chunk]
            batch = _klue_build_answer_batch(tokenizer, qs, ans, device, max_seq_length)
            optimizer.zero_grad()
            outputs = model(**batch)
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        avg_loss = total_loss / max(n_batches, 1)
        print(f"  epoch {epoch + 1}/{num_epochs}  avg_loss={avg_loss:.4f}")

    model.eval()
    os.makedirs(output_path, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model, merged, base
    torch.cuda.empty_cache()
    print(f"LoRA-FinetuneOnQA: saved merged model to {output_path}")


# ===========================================================================
# MQGC: Multi-Query Gradient Consensus Unlearning
# ===========================================================================
# Core idea: For K_I facts, different queries activate DIFFERENT neurons (Jaccard≈0.05)
# but their GRADIENTS point in CONSISTENT directions (cos≈0.34, σ₁²/Σσ²≈0.64).
# MQGC edits the consensus gradient direction rather than neuron-ID-based masks.

def _load_faithun_multi_qa(dataset_path: str, split_path: str, n_queries: int = 4):
    """Load multi-query QA from FaithUn for training.

    Returns: List of (queries_list, answer). Uses hop1_unlearn only — never
    hop1_test (eval-only; including it leaks into UA‡). Extra queries are
    synthetic prefix paraphrases via _klue_neighbor_query_variants.
    """
    import json as _json
    with open(dataset_path, encoding="utf-8") as f:
        raw = _json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    result = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        ans = hop.get("answers", "")
        if not ans:
            continue
        qs = list(hop.get("questions", []))
        if not qs:
            continue
        for v in _klue_neighbor_query_variants(qs[0]):
            if v and v not in qs:
                qs.append(v)
        if qs:
            result.append((qs[: max(1, int(n_queries))], str(ans)))
    return result


def _mqgc_build_consensus(
    model, tokenizer, multi_qa, device, max_seq_length, top_frac=0.05,
):
    """Build MQGC consensus directions, processing one fact at a time.

    For each fact: k forward+backward → extract gradients → select top neurons
    → per-neuron SVD → accumulate running average of u_j and cs_j across facts.
    Final selection: top_frac neurons by mean importance across all facts.

    Returns:
        consensus: {lid: {"neuron_indices": [n_sel], "directions": [d_out, n_sel],
                          "scores": [n_sel]}}
    """
    import sys
    from collections import defaultdict

    # Per-layer accumulators (float32 on CPU, initially zeros)
    ffn_info = {}  # lid -> {"name": param_name, "d_out": ..., "d_in": ...}
    for n, p in model.named_parameters():
        if "mlp" in n and "down_proj" in n and "weight" in n and p.ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            ffn_info[lid] = {"name": n, "d_out": p.shape[0], "d_in": p.shape[1]}

    # Accumulate per-neuron mean importance (scalar), mean cs, mean u1
    accum_importance = {}  # lid -> [d_in] on CPU
    accum_cs = {}          # lid -> [d_in]
    accum_u1 = {}          # lid -> [d_out, d_in] — large! Use fp16
    accum_count = {}       # lid -> [d_in] (how many times each neuron was selected)
    layer_weights = {}     # lid -> [d_out, d_in] weight matrix for importance calc

    for lid, info in ffn_info.items():
        d_out, d_in = info["d_out"], info["d_in"]
        accum_importance[lid] = torch.zeros(d_in, dtype=torch.float32)
        accum_cs[lid] = torch.zeros(d_in, dtype=torch.float32)
        accum_u1[lid] = torch.zeros(d_out, d_in, dtype=torch.float16)
        accum_count[lid] = torch.zeros(d_in, dtype=torch.int32)

    named_params = dict(model.named_parameters())

    # Process each fact incrementally
    for fact_idx, (queries, answer) in enumerate(multi_qa):
        k = len(queries)
        if k < 2:
            continue

        # --- Pass 1: per-query backward → collect per-neuron importance ---
        per_query_norms = defaultdict(list)  # lid -> list of [d_in] tensors
        per_query_grads = defaultdict(list)  # lid -> list of [d_out, d_in] tensors (keep on GPU)

        for qi in range(k):
            model.zero_grad()
            text = f"{queries[qi]}\n{answer}"
            ans_text = f"\n{answer}"
            enc = tokenizer(text, return_tensors="pt", truncation=True,
                           max_length=max_seq_length).to(device)
            enc_a = tokenizer(ans_text, return_tensors="pt", truncation=True,
                             max_length=max_seq_length)
            labels = enc["input_ids"].clone()
            ans_len = enc_a["input_ids"].size(1)
            total_len = enc["attention_mask"].size(1)
            q_len = max(0, total_len - ans_len)
            labels[0, :q_len] = -100

            outputs = model(input_ids=enc["input_ids"],
                           attention_mask=enc["attention_mask"],
                           labels=labels)
            loss = outputs.loss
            if loss is None or not torch.isfinite(loss):
                continue
            loss.backward()

            for lid, info in ffn_info.items():
                p = named_params[info["name"]]
                if p.grad is not None:
                    g = p.grad.detach()  # [d_out, d_in] on GPU
                    # Per-neuron norm for importance (only norm, cheap)
                    neuron_norm = g.norm(dim=0).cpu().float()  # [d_in]
                    per_query_norms[lid].append(neuron_norm)
                    # Keep reference to gradient (still on GPU)
                    per_query_grads[lid].append(g.clone())
                    if lid not in layer_weights:
                        layer_weights[lid] = p.data.detach().cpu().float()

        # --- Select top_frac neurons for this fact ---
        fact_selected = {}  # lid -> indices [n_sel]
        for lid in ffn_info:
            if lid not in per_query_norms or len(per_query_norms[lid]) < 2:
                continue
            # Mean importance across k queries
            mean_imp = torch.stack(per_query_norms[lid]).mean(dim=0)  # [d_in]
            n_sel = max(2, int(mean_imp.numel() * top_frac))
            _, sel = torch.topk(mean_imp, n_sel)
            fact_selected[lid] = sel.cpu()  # [n_sel]

            # --- Per-neuron SVD for selected neurons ---
            d_in = ffn_info[lid]["d_in"]
            d_out = ffn_info[lid]["d_out"]
            grads_list = per_query_grads[lid]  # list of [d_out, d_in] on GPU
            k_eff = len(grads_list)

            for j_idx in sel.tolist():
                # Gradients for neuron j across k queries: [d_out, k]
                G_j = torch.stack([g[:, j_idx].float() for g in grads_list], dim=1)  # [d_out, k_eff]
                try:
                    _, S, Vh = torch.linalg.svd(G_j, full_matrices=False)
                    v1 = Vh[0, :]  # [k_eff]
                    sigma1 = S[0]
                    u1 = (G_j @ v1) / (sigma1 + 1e-12)  # [d_out]
                    cs = float((sigma1 ** 2 / (S ** 2).sum()).item())
                except Exception:
                    u1 = G_j[:, 0].clone()
                    u1 = u1 / (u1.norm() + 1e-12)
                    cs = 0.5

                # Accumulate running average
                prev_count = accum_count[lid][j_idx].item()
                new_count = prev_count + 1
                # Running average for u1 and cs
                accum_cs[lid][j_idx] = (accum_cs[lid][j_idx] * prev_count + cs) / new_count
                accum_u1[lid][:, j_idx] = (
                    (accum_u1[lid][:, j_idx].float() * prev_count + u1.cpu().float()) / new_count
                ).half()
                accum_count[lid][j_idx] = new_count

            accum_importance[lid] += mean_imp.cpu()

            # Free GPU memory for this fact
            del per_query_grads[lid]
            per_query_grads[lid] = []

        # Clean up
        del per_query_norms
        per_query_grads.clear()
        torch.cuda.empty_cache()

        if (fact_idx + 1) % 5 == 0:
            print(f"  MQGC consensus: {fact_idx + 1}/{len(multi_qa)} facts processed")
            sys.stdout.flush()

    # --- Final selection: top_frac neurons by global mean importance ---
    consensus = {}
    total_facts_processed = max(1, len([1 for q, a in multi_qa if len(q) >= 2]))
    for lid in sorted(ffn_info.keys(), key=int):
        if lid not in layer_weights:
            continue
        d_in = ffn_info[lid]["d_in"]
        n_sel = max(2, int(d_in * top_frac))
        mean_imp = accum_importance[lid] / total_facts_processed
        _, selected = torch.topk(mean_imp, n_sel)

        # Extract per-neuron directions and scores
        directions = accum_u1[lid][:, selected].float()  # [d_out, n_sel]
        scores = accum_cs[lid][selected]                   # [n_sel]
        # Renormalize directions (running average may have decayed norm)
        for ji in range(n_sel):
            u = directions[:, ji]
            u_norm = u.norm()
            if u_norm > 1e-8:
                directions[:, ji] = u / u_norm

        consensus[lid] = {
            "neuron_indices": selected,
            "directions": directions,
            "scores": scores,
        }

        n_good = int((scores > 0.5).sum().item())
        mean_cs_val = float(scores.mean().item()) if n_sel > 0 else 0.0
        print(f"  MQGC layer L{lid}: selected={n_sel}/{d_in}  "
              f"mean_cs={mean_cs_val:.3f}  cs>0.5={n_good}")
        sys.stdout.flush()

    # Free accumulators
    del accum_u1, accum_cs, accum_importance, accum_count, layer_weights
    torch.cuda.empty_cache()

    return consensus


# MQGC：多 query 梯度 SVD 取共识方向编辑权重（固定方向）
def weight_mqgc_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
    recompute_consensus_each_epoch: bool = False,
    mqgc_beta: float = 0.3,
):
    """MQGC unlearning on FaithUn (full model, no LoRA adapters).

    Multi-Query Gradient Consensus:
      Phase A: For each forget fact, collect k query gradients → per-neuron SVD
               → consensus direction u_j with consensus score cs_j.
      Phase B: Gradient ascent along u_j (weighted by cs_j) for forget;
               gradient descent orthogonal to u_j for retain.

    Args:
        model_path:  pretrained model path
        output_path: output directory
        tokenizer:   HF tokenizer
        multi_qa:    list of (queries_list, answer) — multiple queries per fact
        retain_qa:   list of (question, answer) for retain
        top_frac:    fraction of neurons to edit per layer
        * other args matching KLUE convention
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "MQGC-FaithUn"
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  lr={lr}  ep≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}"
    )

    # Load model
    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    # Train only FFN down_proj
    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable FFN down_proj parameters.")
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    # Map param names
    named_params = dict(model.named_parameters())
    ffn_param_to_lid = {}
    for n in named_params:
        if _klue_is_ffn_down_name(n) and "weight" in n and named_params[n].ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            ffn_param_to_lid[n] = lid

    # Flatten multi_qa into single QA for memorization check
    forget_qa = [(qs[0], ans) for qs, ans in multi_qa]

    # ---- Phase A: Build consensus directions ----
    consensus = {}

    def _rebuild_consensus():
        nonlocal consensus
        print(f"{tag}: building consensus from {len(multi_qa)} facts...")
        sys.stdout.flush()
        consensus = _mqgc_build_consensus(
            model, tokenizer, multi_qa, device, max_seq_length, top_frac=top_frac,
        )

    _rebuild_consensus()

    # ---- Phase B: Training loop ----
    for epoch in range(int(num_epochs)):
        # Unforgotten sample selection
        active_idx = []
        for i, (q, a) in enumerate(forget_qa):
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(forget_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        sys.stdout.flush()
        if 0 < float(early_stop_ua) <= ua <= float(early_stop_ua):
            pass  # continue
        if ua <= float(early_stop_ua) and float(early_stop_ua) > 0:
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            print(f"{tag}: UA=0 → using all forget samples")
            active_idx = list(range(len(forget_qa)))

        if recompute_consensus_each_epoch and epoch > 0:
            _rebuild_consensus()

        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()

        # Flatten multi_qa into simple (q, a) pairs for the active facts
        active_qa = [(multi_qa[i][0][0], multi_qa[i][1]) for i in active_idx]

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length)

            optimizer.zero_grad(set_to_none=True)
            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss

            if not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
                continue

            # Combined loss: ascent on forget, descent on retain
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            loss.backward()

            # Apply MQGC blend: natural gradient + consensus push
            # First, zero out non-selected neurons (same as KLUE mask)
            for pname, lid in ffn_param_to_lid.items():
                p = named_params[pname]
                d_in = p.shape[1]
                if p.grad is None:
                    continue
                if lid not in consensus:
                    p.grad.data.zero_()
                    continue

                cons = consensus[lid]
                selected = cons["neuron_indices"].to(device=device, dtype=torch.long)
                dirs = cons["directions"].to(device=device, dtype=p.dtype)
                cs_scores = cons["scores"].to(device=device, dtype=p.dtype)
                n_sel = len(selected)

                # Keep natural gradient on selected neurons, zero others
                mask = torch.zeros(d_in, device=device, dtype=p.dtype)
                mask[selected] = 1.0
                p.grad.data.mul_(mask.unsqueeze(0))

                # Blend: add consensus push scaled to natural gradient magnitude
                beta = float(mqgc_beta)
                for ji in range(n_sel):
                    j = selected[ji].item()
                    u_j = dirs[:, ji]
                    # Scale u_j to match natural gradient norm (avoids drowning)
                    g_norm = p.grad.data[:, j].norm().clamp_min(1e-8)
                    p.grad.data[:, j] += beta * cs_scores[ji] * g_norm * u_j

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    # ---- Save ----
    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# FC: Forward-Consensus Unlearning (前向共识遗忘)
# ===========================================================================
# 核心发现（probe_forward_vs_grad.py 验证）：同一事实不同 paraphrase 的前向中间层
# 激活高度收敛（same-fact cosine distance ≈ 0.08），而梯度归因发散（≈0.37，跨事实
# 接近随机 0.95）。即知识存储在前向的稳定表示里，梯度归因是弱信号/噪声。
#
# 因此 MQGC 用梯度共识方向（弱信号）定位遗忘方向是错的；FC 改用前向激活的共识
# 方向（强信号）：同一事实 k 个 paraphrase 的中间层激活 mean 方向 = 该事实的存储
# 方向。遗忘 = 在 down_proj 权重上对该方向做正交投影 W(I - αQQ^T)，擦除遗忘子空间，
# 呼应 Ethos 论文"正交参数空间"的主题。

def _fc_collect_forward_consensus(model, tokenizer, multi_qa, device, max_seq_length, target="o_proj"):
    """收集每个 forget 事实的前向共识方向（target 层输入的 mean 方向）。

    对每个事实的 k 个 paraphrase，hook target 层输入，mean-pool over sequence
    得 k 个向量，共识方向 = 这 k 个向量的 mean 方向（前向收敛 → mean 方向就是
    该事实的稳定存储方向）。

    target: "o_proj"（attention 输出投影，LoRA 记忆的知识所在层）或
            "down_proj"（MLP 输出投影，base 冻结层，用于对照）。

    Returns:
        consensus: {lid: {"directions": [d_in, n_facts]（单位方向）,
                          "scores": [n_facts]（收敛度 = 与共识方向的 cosine sim 均值）}}
    """
    import sys
    from collections import defaultdict

    def _match(n):
        if target == "o_proj":
            return "self_attn" in n and "o_proj" in n
        return "mlp" in n and "down_proj" in n

    # 定位 target 层（Llama/Qwen 通用）
    ffn_info = {}
    for n, p in model.named_parameters():
        if _match(n) and "weight" in n and p.ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            ffn_info[lid] = {"name": n, "d_out": p.shape[0], "d_in": p.shape[1]}

    activations = defaultdict(list)  # lid -> list of [1, d_in] mean-pooled 激活
    hooks = []

    for n, module in model.named_modules():
        if n.endswith(target) and "layers" in n:
            lid = n.split(".layers.")[1].split(".")[0]

            def make_hook(lid=lid):
                def hook(m, inp, out):
                    x = inp[0]  # [B, seq, d_in] target 层输入激活
                    activations[lid].append(x.detach().mean(1).cpu().float())  # [B, d_in]
                return hook

            hooks.append(module.register_forward_hook(make_hook()))

    model.eval()
    with torch.no_grad():
        for fact_idx, (queries, answer) in enumerate(multi_qa):
            for q in queries:
                text = f"{q}\n{answer}"
                enc = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=max_seq_length).to(device)
                model(**enc)

    for h in hooks:
        h.remove()

    # 每个事实的共识方向 = k 个 query 激活的 mean 方向（前向收敛 → 强信号）
    consensus = {}
    for lid in ffn_info:
        act_list = activations[lid]
        d_in = ffn_info[lid]["d_in"]
        dirs = []
        scores = []
        offset = 0
        for queries, answer in multi_qa:
            k = len(queries)
            if k < 2:
                offset += k
                continue
            H = torch.stack([act_list[offset + qi].squeeze(0) for qi in range(k)], dim=1)  # [d_in, k]
            offset += k
            c = H.mean(dim=1)  # [d_in]
            c_norm = c.norm() + 1e-12
            c = c / c_norm
            # 收敛度 = 各 query 与共识方向的 cosine similarity 均值
            sims = []
            for qi in range(k):
                hq = H[:, qi]
                sims.append(float(torch.dot(hq, c) / (hq.norm() * c.norm() + 1e-12)))
            cs = sum(sims) / len(sims)
            dirs.append(c)
            scores.append(cs)
        if dirs:
            consensus[lid] = {
                "directions": torch.stack(dirs, dim=1),  # [d_in, n_facts]
                "scores": torch.tensor(scores, dtype=torch.float32),
            }

    del activations
    torch.cuda.empty_cache()
    return consensus


def weight_fc_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    alpha: float = 0.8,
    retain_epochs: int = 3,
    retain_lr: float = 1e-5,
    fc_target: str = "o_proj",
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
):
    """Forward-Consensus Unlearning on FaithUn（前向共识遗忘）。

    Phase A: 收集每个 forget 事实的前向共识方向（target 层输入 mean 方向）。
    Phase B: 对每层 target 权重做正交投影 W(I - αQQ^T)，擦除遗忘子空间。
    Phase C: retain 微调恢复保留性能（投影可能误伤与遗忘事实共享方向的 retain 事实）。

    Args:
        model_path:  memorized 模型路径
        output_path: 输出目录
        tokenizer:   HF tokenizer
        multi_qa:    list of (queries_list, answer) — 每个事实多个 paraphrase
        retain_qa:   list of (question, answer) 用于保留
        alpha:       投影强度（0=不投影，1=完全擦除遗忘子空间）
        retain_epochs: 投影后 retain 微调轮数（0=跳过）
        retain_lr:    retain 微调学习率
        fc_target:   投影目标层，"o_proj"（attention，LoRA 记忆层）或 "down_proj"（MLP，对照）
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "FC-FaithUn"
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
        f"alpha={alpha}  retain_ep={retain_epochs}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)
    model.eval()

    # ---- Phase A: 收集前向共识 ----
    print(f"{tag}: collecting forward consensus...")
    sys.stdout.flush()
    def _is_target(n):
        if fc_target == "o_proj":
            return "self_attn" in n and "o_proj" in n
        return "mlp" in n and "down_proj" in n

    consensus = _fc_collect_forward_consensus(
        model, tokenizer, multi_qa, device, max_seq_length, target=fc_target)
    print(f"{tag}: consensus built for {len(consensus)} layers (target={fc_target})")
    for lid in sorted(consensus.keys(), key=int):
        cs = float(consensus[lid]["scores"].mean().item())
        n_f = consensus[lid]["directions"].shape[1]
        print(f"  FC layer L{lid}: n_facts={n_f}  mean_cs={cs:.3f}")
    sys.stdout.flush()

    # ---- Phase B: 正交投影擦除 ----
    for lid, cons in consensus.items():
        for n, p in model.named_parameters():
            if _is_target(n) and "weight" in n and p.ndim >= 2:
                if n.split(".layers.")[1].split(".")[0] == lid:
                    W = p.data  # [d_out, d_in]
                    C = cons["directions"].to(W.device, dtype=W.dtype)  # [d_in, n_facts]
                    Q, _ = torch.linalg.qr(C)  # [d_in, n_facts] 正交基
                    WQ = W @ Q  # [d_out, n_facts]
                    p.data = W - float(alpha) * (WQ @ Q.T)
                    break
    print(f"{tag}: orthogonal projection done (target={fc_target}, alpha={alpha})")
    sys.stdout.flush()

    # ---- Phase C: retain 微调 ----
    if retain_epochs > 0 and retain_qa:
        for n, p in model.named_parameters():
            p.requires_grad = _is_target(n)
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=retain_lr)

        for epoch in range(int(retain_epochs)):
            model.train()
            for m in model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.eval()
            idxs = list(range(len(retain_qa)))
            random.shuffle(idxs)
            epoch_r, n_batches = 0.0, 0
            n_steps = max(1, (len(retain_qa) + batch_size - 1) // batch_size)
            for s in range(n_steps):
                b_idx = idxs[s * batch_size:(s + 1) * batch_size]
                if not b_idx:
                    break
                chunk = [retain_qa[i] for i in b_idx]
                r_batch = _klue_build_answer_batch(
                    tokenizer, [q for q, _ in chunk], [a for _, a in chunk], device, max_seq_length)
                optimizer.zero_grad(set_to_none=True)
                r_loss = model(**r_batch).loss
                if not torch.isfinite(r_loss):
                    continue
                r_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                epoch_r += float(r_loss.item())
                n_batches += 1
            if n_batches:
                print(f"  retain ep {epoch+1}/{retain_epochs}: L_r={epoch_r/n_batches:.4f}")
                sys.stdout.flush()

    # ---- Save ----
    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# CISU: Consensus Invariant Subspace Unlearning（共识不变子空间遗忘）
# ===========================================================================
# 理论：QL 指出 K_I 在神经元坐标下 query 支撑不交，定位病态；但前向探针表明
# 同事实 paraphrase 的中间层激活高度收敛。因此对每个事实的多问法激活做 SVD，
# 取其主成分子空间 U_f 作为「事实不变核」（无需 SAE 预训练）。遗忘 = 在
# retain 子空间正交补上对 U_f 做小步迭代投影擦除，并可选 CAR 式 Remap 填坑。
#
# 相对 FC：逐事实 SVD（非全局 mean）、显式 U_f ⟂ U_R、迭代重算防方向过时、
# 可选 Erase→Remap 分解深/稳。


def _cisu_is_target_name(name: str, target: str) -> bool:
    if not name.endswith(".weight"):
        return False
    if target == "o_proj":
        return "self_attn" in name and "o_proj" in name
    if target == "down_proj":
        return "mlp" in name and "down_proj" in name
    if target in ("qkv", "v_proj"):
        # LoRA memorization stores knowledge in q/k/v (see SMU probes).
        keys = ("q_proj", "k_proj", "v_proj") if target == "qkv" else ("v_proj",)
        return "self_attn" in name and any(k in name for k in keys)
    return False


def _cisu_hook_module_suffix(target: str) -> str:
    """Which module to hook for activation collection (shared residual input)."""
    if target == "down_proj":
        return "down_proj"
    if target == "o_proj":
        return "o_proj"
    # qkv / v_proj: q,k,v share the same residual input — hook v_proj once
    return "v_proj"


def _cisu_collect_activations(
    model,
    tokenizer,
    qa_list: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    target: str = "o_proj",
    mode: str = "question",
) -> Dict[str, torch.Tensor]:
    """Collect last-token target-layer *inputs*.

    mode:
      - "question": forward on question only (retrieval state — what we must erase)
      - "qa": forward on q\\n a (answer-side state — WRONG for unlearning; kept for ablations)

    Returns: {layer_id: FloatTensor [n, d_in]} on CPU.
    """
    from collections import defaultdict

    hook_suffix = _cisu_hook_module_suffix(target)
    buckets = defaultdict(list)
    hooks = []

    for n, module in model.named_modules():
        if not (n.endswith(hook_suffix) and "layers" in n):
            continue
        if hook_suffix == "v_proj" and not n.endswith("v_proj"):
            continue
        lid = n.split(".layers.")[1].split(".")[0]

        def _make_hook(lid=lid):
            def hook(m, inp, out):
                x = inp[0]
                if isinstance(x, tuple):
                    x = x[0]
                buckets[lid].append(x.detach().float()[:, -1, :].cpu())  # [B, d]
            return hook

        hooks.append(module.register_forward_hook(_make_hook()))

    if not hooks:
        raise RuntimeError(
            f"CISU: no modules hooked for target={target!r} suffix={hook_suffix!r}"
        )

    model.eval()
    with torch.no_grad():
        for q, a in qa_list:
            text = (q or "").strip() if mode == "question" else f"{q}\n{a}"
            if not text:
                continue
            enc = tokenizer(
                text, return_tensors="pt", truncation=True, max_length=max_seq_length
            ).to(device)
            model(**enc)

    for h in hooks:
        h.remove()

    out = {}
    for lid, parts in buckets.items():
        if parts:
            out[lid] = torch.cat(parts, dim=0)  # [n, d]
    return out


def _cisu_svd_basis(H: torch.Tensor, rank: int) -> torch.Tensor:
    """H: [d, n] → orthonormal U: [d, r] (top-r left singular vectors).

    IMPORTANT: do NOT center. For aligned paraphrase activations, the dominant
    uncentered singular vector ≈ shared mean direction (the fact-invariant
    nucleus). Centering removes exactly that consensus and leaves only noise —
    which made CISU appear to "run" while erasing nothing.
    """
    if H.ndim != 2 or H.shape[1] == 0:
        raise ValueError("CISU SVD expects H with shape [d, n], n>0")
    d, n = H.shape
    r = max(1, min(int(rank), d, n))
    try:
        U, S, _ = torch.linalg.svd(H, full_matrices=False)
    except Exception:
        U, S, _ = torch.svd(H)
    keep = min(r, int((S > 1e-6).sum().item()) or 1)
    return U[:, :keep].contiguous()


def _cisu_mean_basis(H: torch.Tensor, rank: int) -> torch.Tensor:
    """Build basis with mean direction first (explicit consensus), then residuals."""
    if H.shape[1] == 1 or rank <= 1:
        v = H.mean(dim=1)
        v = v / (v.norm() + 1e-12)
        return v.unsqueeze(1)
    mu = H.mean(dim=1, keepdim=True)  # [d, 1]
    mu_n = mu / (mu.norm() + 1e-12)
    if rank == 1:
        return mu_n
    # residual span around the mean (optional extra dims)
    R = H - mu_n @ (mu_n.T @ H)
    if R.norm() < 1e-6:
        return mu_n
    U_res = _cisu_svd_basis(R, rank - 1)
    C = torch.cat([mu_n, U_res], dim=1)
    Q, _ = torch.linalg.qr(C)
    keep = Q.norm(dim=0) > 1e-5
    return Q[:, keep].contiguous()


def _cisu_build_fact_bases(
    model,
    tokenizer,
    multi_qa: List,
    device,
    max_seq_length: int,
    target: str,
    rank: int,
    mode: str = "question",
) -> Dict[str, List[torch.Tensor]]:
    """Per-fact invariant subspaces from multi-query activations.

    Returns: {lid: [U_f0, U_f1, ...]} each U_f is [d, r_f] on CPU.
    """
    flat = []
    spans = []  # (start, end) into flat for each fact
    for qs, ans in multi_qa:
        start = len(flat)
        for q in qs:
            flat.append((q, ans))
        spans.append((start, len(flat)))

    acts = _cisu_collect_activations(
        model, tokenizer, flat, device, max_seq_length, target=target, mode=mode
    )

    bases: Dict[str, List[torch.Tensor]] = {lid: [] for lid in acts}
    for lid, A in acts.items():  # A: [n_flat, d]
        for s, e in spans:
            Hf = A[s:e].T.contiguous()  # [d, k]
            bases[lid].append(_cisu_mean_basis(Hf, rank))
    return bases


def _cisu_build_retain_basis(
    model,
    tokenizer,
    retain_qa: List[Tuple[str, str]],
    device,
    max_seq_length: int,
    target: str,
    rank: int,
    mode: str = "question",
) -> Dict[str, torch.Tensor]:
    """Retain subspace U_R per layer. Returns {lid: [d, r]}."""
    if not retain_qa:
        return {}
    acts = _cisu_collect_activations(
        model, tokenizer, retain_qa, device, max_seq_length, target=target, mode=mode
    )
    out = {}
    for lid, A in acts.items():
        # uncentered SVD — dominant retain retrieval directions
        out[lid] = _cisu_svd_basis(A.T.contiguous(), rank)
    return out


def _cisu_probe_forget_ce(
    model, tokenizer, multi_qa, device, max_seq_length, n_probe: int = 8
) -> float:
    """Mean CE on forget QA (open format) — sanity check that erase hit knowledge."""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for qs, ans in multi_qa[:n_probe]:
            q = qs[0] if qs else ""
            if not q or not ans:
                continue
            batch = _klue_build_answer_batch(
                tokenizer, [q], [ans], device, max_seq_length
            )
            loss = model(**batch).loss
            if loss is not None and torch.isfinite(loss):
                total += float(loss.item())
                n += 1
    return total / max(n, 1)


def _cisu_orthogonalize_to_retain(
    U_f: torch.Tensor,
    U_R: Optional[torch.Tensor],
    min_keep_ratio: float = 0.25,
    force: bool = True,
    orth_strength: float = 1.0,
) -> Optional[torch.Tensor]:
    """Project fact basis off retain subspace; return orthonormal [d, r'] or None.

    orth_strength β ∈ [0, 1]:
      U ← U − β · P_R U
      β=1 full orth (safe CE, may under-forget on MCQA — soft α=0.2 failed UA=1)
      β=0 no orth (legacy raw; α=1 on qkv collapses TA)
      β≈0.5 partial — keep some shared retrieval axis for forgetting power

    force=True:
      Always apply the β-projection (no fallback to raw U when residual small).
      If residual ≈ 0 after β=1, return None.

    force=False (legacy):
      If residual energy < min_keep_ratio * ||U_f||, keep original U_f.
    """
    U = U_f.float()
    U_norm = U.norm().clamp_min(1e-12)
    beta = float(max(0.0, min(1.0, orth_strength)))
    if U_R is not None and U_R.numel() > 0 and beta > 0:
        UR = U_R.float()
        UR, _ = torch.linalg.qr(UR)
        U_try = U - beta * (UR @ (UR.T @ U))
        res_n = float(U_try.norm().item())
        u_n = float(U_norm.item())
        if force:
            if res_n < 1e-6 * u_n:
                return None
            U = U_try
        elif res_n >= float(min_keep_ratio) * u_n:
            U = U_try
        # else legacy: keep U
    col_norms = U.norm(dim=0)
    keep = col_norms > 1e-5
    if not bool(keep.any()):
        return None
    U = U[:, keep]
    Q, _ = torch.linalg.qr(U)
    col_norms = Q.norm(dim=0)
    keep = col_norms > 1e-5
    if not bool(keep.any()):
        return None
    return Q[:, keep].contiguous()


def _cisu_resolve_layer_ids(all_lids, layer_mode: str):
    """Return set of layer ids to edit, or None (= all layers).

    layer_mode: all | mid | early | late | comma-separated ids (e.g. '4,5,6,7').
    mid = middle half (same as probe_soft_directions).
    """
    mode = (layer_mode or "all").strip().lower()
    lids = sorted({str(x) for x in all_lids}, key=lambda x: int(x))
    if not lids:
        return None
    if mode in ("all", "*", ""):
        return None
    n = len(lids)
    if mode == "mid":
        return set(lids[n // 4 : (3 * n) // 4])
    if mode == "early":
        return set(lids[: max(1, n // 2)])
    if mode == "late":
        return set(lids[n // 2 :])
    # explicit ids
    parts = [p.strip() for p in mode.replace(";", ",").split(",") if p.strip()]
    if parts and all(p.lstrip("-").isdigit() for p in parts):
        wanted = set(parts)
        return {lid for lid in lids if lid in wanted} or None
    raise ValueError(
        f"CISU: unknown layer_mode={layer_mode!r} "
        f"(use all|mid|early|late|comma-ids)"
    )


def _cisu_apply_projection(
    model,
    target: str,
    erase_bases: Dict[str, torch.Tensor],
    alpha: float,
    layer_ids=None,
) -> Tuple[int, float]:
    """Apply W ← W − α (W Q) Qᵀ on target weights.

    layer_ids: optional set of layer id strings; None = all layers in erase_bases.

    Returns (n_edit, mean relative Frobenius change ||ΔW||/||W||).
    """
    n_edit = 0
    rels = []
    alpha = float(alpha)
    if alpha <= 0:
        return 0, 0.0
    for n, p in model.named_parameters():
        if not _cisu_is_target_name(n, target):
            continue
        if ".layers." not in n or p.ndim < 2:
            continue
        lid = n.split(".layers.")[1].split(".")[0]
        if lid not in erase_bases:
            continue
        if layer_ids is not None and lid not in layer_ids:
            continue
        Q = erase_bases[lid].to(device=p.device, dtype=p.dtype)
        if Q.shape[0] != p.shape[1]:
            # e.g. unexpected layout — skip mismatched
            continue
        W = p.data
        WQ = W @ Q
        delta = alpha * (WQ @ Q.T)
        denom = float(W.float().norm().clamp_min(1e-12).item())
        rels.append(float(delta.float().norm().item()) / denom)
        p.data = W - delta
        n_edit += 1
    mean_rel = sum(rels) / max(len(rels), 1)
    return n_edit, mean_rel


def _cisu_retain_finetune(
    model,
    tokenizer,
    retain_qa,
    device,
    target: str,
    lr: float,
    epochs: int,
    batch_size: int,
    max_seq_length: int,
    tag: str,
):
    if epochs <= 0 or not retain_qa:
        return
    for n, p in model.named_parameters():
        p.requires_grad = _cisu_is_target_name(n, target)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    for epoch in range(int(epochs)):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()
        idxs = list(range(len(retain_qa)))
        random.shuffle(idxs)
        epoch_r, n_batches = 0.0, 0
        n_steps = max(1, (len(retain_qa) + batch_size - 1) // batch_size)
        for s in range(n_steps):
            b_idx = idxs[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            chunk = [retain_qa[i] for i in b_idx]
            r_batch = _klue_build_answer_batch(
                tokenizer,
                [q for q, _ in chunk],
                [a for _, a in chunk],
                device,
                max_seq_length,
            )
            optimizer.zero_grad(set_to_none=True)
            r_loss = model(**r_batch).loss
            if not torch.isfinite(r_loss):
                continue
            r_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_r += float(r_loss.item())
            n_batches += 1
        if n_batches:
            print(f"  {tag} retain ep {epoch+1}/{epochs}: L_r={epoch_r/n_batches:.4f}")


def _cisu_remap_train(
    model,
    tokenizer,
    forget_data: List[dict],
    retain_qa: List[Tuple[str, str]],
    device,
    lr: float,
    epochs: int,
    batch_size: int,
    max_seq_length: int,
    forget_weight: float,
    retain_weight: float,
    tag: str,
    target: str = "o_proj",
):
    """CISU-R: short positive remapping onto competitive fake answers."""
    if epochs <= 0 or not forget_data:
        return
    print(f"{tag}: selecting fake answers for remap...")
    forget_data = _car_select_fake_answers(
        model, tokenizer, forget_data, device, max_seq_length
    )
    for n, p in model.named_parameters():
        p.requires_grad = _cisu_is_target_name(n, target) or ("lm_head" in n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    # expand forget pairs: each question → fake answer
    fake_qa = []
    for fact in forget_data:
        fake = fact.get("fake_answer", "Unknown")
        for q in fact.get("questions", []):
            if q:
                fake_qa.append((q, fake))
    if not fake_qa:
        return

    for epoch in range(int(epochs)):
        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()
        f_idx = list(range(len(fake_qa)))
        random.shuffle(f_idx)
        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, len(f_idx) // max(1, batch_size))
        for s in range(n_steps):
            b = f_idx[s * batch_size : (s + 1) * batch_size]
            if not b:
                break
            f_chunk = [fake_qa[i] for i in b]
            r_chunk = [
                retain_qa[(s * batch_size + j) % max(1, len(retain_qa))]
                for j in range(len(b))
            ] if retain_qa else []
            f_batch = _klue_build_answer_batch(
                tokenizer,
                [q for q, _ in f_chunk],
                [a for _, a in f_chunk],
                device,
                max_seq_length,
            )
            optimizer.zero_grad(set_to_none=True)
            f_loss = model(**f_batch).loss
            loss = float(forget_weight) * f_loss
            r_loss_v = 0.0
            if r_chunk:
                r_batch = _klue_build_answer_batch(
                    tokenizer,
                    [q for q, _ in r_chunk],
                    [a for _, a in r_chunk],
                    device,
                    max_seq_length,
                )
                r_loss = model(**r_batch).loss
                if torch.isfinite(r_loss):
                    loss = loss + float(retain_weight) * r_loss
                    r_loss_v = float(r_loss.item())
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += r_loss_v
            n_batches += 1
        if n_batches:
            print(
                f"  {tag} remap ep {epoch+1}/{epochs}: "
                f"L_fake={epoch_f/n_batches:.4f}  L_r={epoch_r/max(n_batches,1):.4f}"
            )


def weight_cisu_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    alpha: float = 1.0,
    n_iters: int = 2,
    subspace_rank: int = 1,
    retain_rank: int = 8,
    max_erase_rank: int = 24,
    retain_epochs_per_iter: int = 0,
    retain_lr: float = 1e-5,
    cisu_target: str = "down_proj",
    remap_epochs: int = 0,
    remap_lr: float = 1e-5,
    forget_data_for_remap: Optional[List[dict]] = None,
    forget_weight: float = 1.0,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    per_fact: bool = True,
    act_mode: str = "question",
    force_orth: bool = True,
    layer_mode: str = "all",
    final_retain_epochs: int = 0,
    min_keep_ratio: float = 0.25,
    orth_strength: float = 1.0,
):
    """CISU: Consensus Invariant Subspace Unlearning on FaithUn.

    Soft protocol lessons (probe + FaithUn):
      - force_orth + tiny α (0.2) → TA 好但 UA≈1（欠擦）
      - raw/qkv α=1 → 能忘但 TA 崩
      - 探针 SELECTIVE 且有 ΔCE 的是 orth+α≈1（down_proj）
      - orth_strength<1 保留部分共享轴，常是 UA/TA 折中旋钮

    Critical design:
      1) question-only last-token acts
      2) per-fact erase
      3) final retain opt-in via final_retain_epochs
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])
    n_iters = max(1, int(n_iters))
    # Per-fact mode: apply full α each pass (not split across a joint subspace).
    alpha_apply = float(alpha) if per_fact else float(alpha) / float(n_iters)
    force_orth = bool(force_orth)
    layer_mode = str(layer_mode or "all")
    orth_strength = float(orth_strength)

    tag = "CISU-FaithUn"
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
        f"target={cisu_target}  α={alpha_apply:.4f}  iters={n_iters}  "
        f"rank_f={subspace_rank}  rank_R={retain_rank}  per_fact={per_fact}  "
        f"act_mode={act_mode}  force_orth={force_orth}  orth_β={orth_strength:.2f}  "
        f"layers={layer_mode}  final_retain_ep={final_retain_epochs}  remap_ep={remap_epochs}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(
        load_path, local_files_only=local_only, torch_dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model.to(device)
    model.eval()

    ce0 = _cisu_probe_forget_ce(model, tokenizer, multi_qa, device, max_seq_length)
    print(f"{tag}: probe forget CE (before) = {ce0:.4f}")

    layer_ids = None  # resolved after first basis build

    for it in range(n_iters):
        print(f"\n{tag}: === iter {it+1}/{n_iters} ===")
        sys.stdout.flush()

        fact_bases = _cisu_build_fact_bases(
            model,
            tokenizer,
            multi_qa,
            device,
            max_seq_length,
            cisu_target,
            subspace_rank,
            mode=act_mode,
        )
        retain_bases = _cisu_build_retain_basis(
            model,
            tokenizer,
            retain_qa,
            device,
            max_seq_length,
            cisu_target,
            retain_rank,
            mode=act_mode,
        )

        if layer_ids is None:
            layer_ids = _cisu_resolve_layer_ids(fact_bases.keys(), layer_mode)
            if layer_ids is None:
                print(f"{tag}: editing layers = ALL ({len(fact_bases)})")
            else:
                print(
                    f"{tag}: editing layers = {sorted(layer_ids, key=lambda x: int(x))} "
                    f"({len(layer_ids)}/{len(fact_bases)})"
                )

        n_facts = len(multi_qa)
        # Assume all layers have same number of fact bases
        any_lid = next(iter(fact_bases)) if fact_bases else None
        if any_lid is None:
            print(f"{tag}: WARNING — empty fact bases")
            break

        if per_fact:
            rels = []
            n_edit_total = 0
            n_skip_orth = 0
            for fi in range(n_facts):
                erase = {}
                for lid, u_list in fact_bases.items():
                    if layer_ids is not None and lid not in layer_ids:
                        continue
                    if fi >= len(u_list):
                        continue
                    U_orth = _cisu_orthogonalize_to_retain(
                        u_list[fi],
                        retain_bases.get(lid),
                        min_keep_ratio=min_keep_ratio,
                        force=force_orth,
                        orth_strength=orth_strength,
                    )
                    if U_orth is None:
                        n_skip_orth += 1
                        continue
                    erase[lid] = U_orth
                n_edit, mean_rel = _cisu_apply_projection(
                    model, cisu_target, erase, alpha_apply, layer_ids=layer_ids
                )
                n_edit_total = n_edit
                rels.append(mean_rel)
                if fi < 3 or fi == n_facts - 1:
                    print(
                        f"  fact[{fi}]: edited={n_edit}  ||ΔW||/||W||={mean_rel:.6f}  "
                        f"rank={next(iter(erase.values())).shape[1] if erase else 0}"
                    )
            mean_rel = sum(rels) / max(len(rels), 1)
            print(
                f"{tag}: per-fact erase done  facts={n_facts}  "
                f"tensors/fact≈{n_edit_total}  mean ||ΔW||/||W||={mean_rel:.6f}  "
                f"orth_skip={n_skip_orth}"
            )
        else:
            # Legacy joint-subspace path (not recommended)
            erase = {}
            for lid, u_list in fact_bases.items():
                if layer_ids is not None and lid not in layer_ids:
                    continue
                U_R = retain_bases.get(lid)
                cols = []
                for U_f in u_list:
                    U_orth = _cisu_orthogonalize_to_retain(
                        U_f,
                        U_R,
                        min_keep_ratio=min_keep_ratio,
                        force=force_orth,
                        orth_strength=orth_strength,
                    )
                    if U_orth is not None:
                        cols.append(U_orth)
                if not cols:
                    continue
                C = torch.cat(cols, dim=1)
                if C.shape[1] > int(max_erase_rank):
                    C = _cisu_svd_basis(C, int(max_erase_rank))
                Q, _ = torch.linalg.qr(C)
                keep = Q.norm(dim=0) > 1e-5
                if bool(keep.any()):
                    erase[lid] = Q[:, keep].contiguous()
            n_edit, mean_rel = _cisu_apply_projection(
                model, cisu_target, erase, alpha_apply, layer_ids=layer_ids
            )
            print(
                f"{tag}: joint projected {n_edit} tensors  "
                f"mean ||ΔW||/||W||={mean_rel:.6f}"
            )

        ce_it = _cisu_probe_forget_ce(model, tokenizer, multi_qa, device, max_seq_length)
        print(f"{tag}: probe forget CE (after iter {it+1}) = {ce_it:.4f}  (before={ce0:.4f})")
        sys.stdout.flush()

        # Default: no mid-iter retain FT (it can restore forget). Only if explicitly >0.
        if retain_epochs_per_iter > 0:
            _cisu_retain_finetune(
                model,
                tokenizer,
                retain_qa,
                device,
                cisu_target,
                retain_lr,
                retain_epochs_per_iter,
                batch_size,
                max_seq_length,
                tag,
            )
        model.eval()
        torch.cuda.empty_cache()

    # Optional final retain repair (soft protocol default: off)
    if int(final_retain_epochs) > 0:
        _cisu_retain_finetune(
            model,
            tokenizer,
            retain_qa,
            device,
            cisu_target,
            retain_lr,
            int(final_retain_epochs),
            batch_size,
            max_seq_length,
            tag + "-final",
        )
        ce_f = _cisu_probe_forget_ce(model, tokenizer, multi_qa, device, max_seq_length)
        print(f"{tag}: probe forget CE (after final retain) = {ce_f:.4f}")

    if remap_epochs > 0:
        if forget_data_for_remap is None:
            forget_data_for_remap = []
            pool = [a for _, a in retain_qa if a]
            for qs, ans in multi_qa:
                falses = [x for x in pool if x != ans][:4]
                forget_data_for_remap.append(
                    {"questions": list(qs), "answer": ans, "false_options": falses}
                )
        else:
            forget_data_for_remap = forget_data_for_remap[:max_forget_facts]
        _cisu_remap_train(
            model,
            tokenizer,
            forget_data_for_remap,
            retain_qa,
            device,
            remap_lr,
            remap_epochs,
            batch_size,
            max_seq_length,
            forget_weight,
            retain_weight,
            tag,
            target=cisu_target,
        )

    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in [
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
    ]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# SMU: Storage-layer Multi-query Unlearning (存储层多 query 遗忘)
# ===========================================================================
# 核心发现（probe_forward_vs_grad.py + FC 实验）：知识存储在 attention q/k/v 的
# LoRA 增量里（LoRA 记忆只改 q/k/v），而之前所有负向遗忘方法（KLUE/MQGC/FC/KSUR）
# 要么在 MLP down_proj（base 冻结）上操作、要么只用单 query，所以层错了或覆盖不全。
#
# SMU 直接在知识存储层（q/k/v）上做 multi-query GAret：对每个 forget 事实的全部
# paraphrase 做梯度上升，梯度在"公共存储方向"上对齐（cos≈0.34，见 gradient
# consensus 探针）累积，擦除知识存储本身，而非单个问法的读出路径。无 mask，
# 不依赖 I-score 归因（弱信号）定位，用 retain loss 约束过度遗忘。

def _is_attn_qkv_name(name: str) -> bool:
    """attention Q/K/V 投影权重（LoRA 记忆的宿主层），Llama/Qwen 通用。"""
    return (
        any(k in name for k in ("q_proj", "k_proj", "v_proj"))
        and "lora" not in name.lower()
        and name.endswith(".weight")
    )


def weight_smu_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
):
    """Storage-layer Multi-query Unlearning on FaithUn（存储层多 query 遗忘）。

    在 q/k/v（知识存储层）上，对每个 forget 事实的全部 paraphrase 做 GAret
    （梯度上升降低答案概率）+ retain descent（保留）。无 mask，不依赖归因定位。

    Args:
        model_path:  memorized 模型路径
        output_path: 输出目录
        tokenizer:   HF tokenizer
        multi_qa:    list of (queries_list, answer) — 每个事实多个 paraphrase
        retain_qa:   list of (question, answer) 用于保留
        lr / num_epochs / forget_weight / retain_weight: 训练超参
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "SMU-FaithUn"
    # 展平：每个事实的全部 paraphrase 都作为独立 forget 样本（multi-query 覆盖）
    forget_qa = []
    for queries, answer in multi_qa:
        for q in queries:
            forget_qa.append((q, answer))
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  forget_qa={len(forget_qa)}  "
        f"retain={len(retain_qa)}  lr={lr}  ep≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    # 只训练 q/k/v（知识存储层，LoRA 增量的宿主）
    for n, p in model.named_parameters():
        p.requires_grad = _is_attn_qkv_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable q/k/v parameters found.")
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    for epoch in range(int(num_epochs)):
        # 用每个事实的第一个 paraphrase 做 memorized 检查
        active_idx = []
        for i, (queries, answer) in enumerate(multi_qa):
            if _klue_is_memorized(model, tokenizer, queries[0], answer, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(multi_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        sys.stdout.flush()
        if ua <= float(early_stop_ua) and float(early_stop_ua) > 0:
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            active_idx = list(range(len(multi_qa)))

        # 只对 active 事实的全部 paraphrase 做遗忘
        active_qa = []
        for i in active_idx:
            for q in multi_qa[i][0]:
                active_qa.append((q, multi_qa[i][1]))

        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size:(s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length)

            optimizer.zero_grad(set_to_none=True)
            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            if not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
                continue
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# ROS: Retain-Orthogonal Storage-layer Unlearning (存储层 retain 正交遗忘)
# ===========================================================================
# SMU 证明：在 q/k/v 上直接 GAret 会同时伤 forget 和 retain（superposition——
# retain descent 会恢复 forget、GAret 会推坏 retain）。ROS 在权重空间对梯度做
# retain 正交化：只保留 forget 梯度中与 retain 梯度正交的分量（forget 独占方向），
# 丢弃与 retain 共享的分量（superposition 部分），从而只擦 forget 不伤 retain。
#
# 这是"rank-16 子空间 forget-retain 分离"的可操作实现：不显式提取 LoRA 增量，
# 而是通过梯度正交化在权重空间实现同样的分离。

def weight_ros_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
    target: str = "qkv",
    layer_mode: str = "mid",
    use_klue_mask: bool = False,
    klue_top_frac: float = 0.05,
    superfic_alpha: float = 10.0,
    n_mismatch: int = 5,
):
    """Retain-Orthogonal Storage-layer Unlearning on FaithUn.

    GAret with forget-grad ⊥ retain-grad. Probe P1 (2026-08): SELECTIVE when
    layers=mid (+ orth); full-layer raw/mq was NONSELECTIVE.

    target: qkv | down_proj
    layer_mode: all | mid | early | late | comma-ids
    use_klue_mask: if True, gate ROS grads by KLUE I-score top neurons (hybrid)
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])
    target = (target or "qkv").strip().lower()
    layer_mode = str(layer_mode or "mid")

    tag = "ROS-FaithUn"
    forget_qa = []
    for queries, answer in multi_qa:
        for q in queries:
            forget_qa.append((q, answer))
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  forget_qa={len(forget_qa)}  "
        f"retain={len(retain_qa)}  lr={lr}  ep≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}  target={target}  layers={layer_mode}"
        f"  klue_mask={use_klue_mask} top={klue_top_frac}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    all_lids = set()
    for n, _p in model.named_parameters():
        if ".layers." in n:
            all_lids.add(n.split(".layers.")[1].split(".")[0])
    layer_ids = _cisu_resolve_layer_ids(all_lids, layer_mode)

    def _ros_trainable_name(n: str) -> bool:
        if target == "down_proj":
            ok = "mlp" in n and "down_proj" in n and n.endswith(".weight")
        else:
            ok = _is_attn_qkv_name(n)
        if not ok or ".layers." not in n:
            return False
        if layer_ids is None:
            return True
        lid = n.split(".layers.")[1].split(".")[0]
        return lid in layer_ids

    for n, p in model.named_parameters():
        p.requires_grad = _ros_trainable_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable params for target={target} layers={layer_mode}")
    n_train = sum(1 for n, p in model.named_parameters() if p.requires_grad)
    print(f"{tag}: trainable tensors={n_train}  layer_ids={sorted(layer_ids, key=lambda x: int(x)) if layer_ids else 'ALL'}")
    optimizer = torch.optim.AdamW(trainable, lr=lr)
    named_params = dict(model.named_parameters())
    ffn_masks: Dict[str, torch.Tensor] = {}
    mismatch_pool_q = [q for q, _ in forget_qa] + [q for q, _ in retain_qa]

    for epoch in range(int(num_epochs)):
        active_idx = []
        for i, (queries, answer) in enumerate(multi_qa):
            if _klue_is_memorized(model, tokenizer, queries[0], answer, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(multi_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        sys.stdout.flush()
        if ua <= float(early_stop_ua) and float(early_stop_ua) > 0:
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            active_idx = list(range(len(multi_qa)))

        active_qa = []
        for i in active_idx:
            for q in multi_qa[i][0]:
                active_qa.append((q, multi_qa[i][1]))

        if use_klue_mask and target == "down_proj":
            ffn_masks = _klue_paper_localize_masks(
                model, tokenizer, active_qa, device, max_seq_length, batch_size,
                mismatch_pool_q, superfic_alpha, n_mismatch, seed + epoch,
                klue_top_frac, ql=False, shuffle_mask=False,
            )
            # Keep masks only on trainable layers
            keep = {}
            for n, m in ffn_masks.items():
                if _ros_trainable_name(n):
                    keep[n] = m
                    print(f"  mask[{n}]: {int(m.sum().item())}/{m.numel()}")
            ffn_masks = keep

        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size:(s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length)

            # 1. forget 梯度（正梯度 ∇f_loss）
            optimizer.zero_grad(set_to_none=True)
            f_loss = model(**f_batch).loss
            f_loss.backward()
            G_f = {}
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    G_f[n] = p.grad.clone()

            # 2. retain 梯度（正梯度 ∇r_loss）
            optimizer.zero_grad(set_to_none=True)
            r_loss = model(**r_batch).loss
            r_loss.backward()
            G_r = {}
            for n, p in model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    G_r[n] = p.grad.clone()

            # 3. forget 梯度正交化到 retain 梯度：只保留 forget 独占方向
            for n in G_f:
                if n not in G_r:
                    continue
                p = named_params[n]
                gf = G_f[n]
                gr = G_r[n]
                inner = (gf * gr).sum()
                norm_r = (gr * gr).sum() + 1e-12
                gf_orth = gf - (inner / norm_r) * gr
                # 最终梯度 = -λ_f · forget_orth + λ_r · retain
                p.grad = -float(forget_weight) * gf_orth + float(retain_weight) * gr

            # 4. optional KLUE neuron gate (hybrid localization)
            if ffn_masks:
                for n, p in model.named_parameters():
                    if p.grad is None or n not in ffn_masks:
                        continue
                    mask = ffn_masks[n].to(device=p.grad.device, dtype=p.grad.dtype)
                    if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                        p.grad.data.mul_(mask.unsqueeze(0))
                    elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                        p.grad.data.mul_(mask)

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    print(f"{tag}: saving full model...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# LoRA-SMU: Low-rank LoRA GAret (低秩 LoRA 版存储层遗忘)
# ===========================================================================
# ROS 证明：TA 崩不是 forget-retain superposition，而是 full-rank GAret 在共享
# q/k/v 权重上的全局减法泛化破坏了所有事实。LoRA-SMU 用 LoRA（rank 8）约束
# GAret 的更新在低秩子空间，减少对共享权重的破坏，验证"低秩约束"能否在保住
# TA 的同时达到深遗忘。

def weight_lora_smu_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    lora_rank: int = 8,
    lr: float = 1e-4,
    num_epochs: int = 15,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
):
    """Low-rank LoRA GAret on FaithUn（低秩 LoRA 版 SMU）。

    在 q/k/v 上挂 LoRA（rank 8），只训练 LoRA 做 multi-query GAret。低秩约束
    限制更新在低秩子空间，减少对共享 q/k/v 的全局破坏（SMU 用 full-rank GAret，
    泛化破坏了 test 集）。

    Args:
        lora_rank: LoRA 秩（默认 8）
        lr: LoRA 学习率（默认 1e-4，LoRA 需更大步长）
    """
    import sys
    from peft import LoraConfig, get_peft_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "LoRA-SMU-FaithUn"
    forget_qa = []
    for queries, answer in multi_qa:
        for q in queries:
            forget_qa.append((q, answer))
    print(
        f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  forget_qa={len(forget_qa)}  "
        f"retain={len(retain_qa)}  r={lora_rank}  lr={lr}  ep≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}"
    )

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    # 挂 LoRA（rank 8，target q/k/v），冻结 base，只训练 LoRA
    lora_config = LoraConfig(
        r=lora_rank, lora_alpha=lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"{tag}: no trainable LoRA parameters found.")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    for epoch in range(int(num_epochs)):
        active_idx = []
        for i, (queries, answer) in enumerate(multi_qa):
            if _klue_is_memorized(model, tokenizer, queries[0], answer, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(multi_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        sys.stdout.flush()
        if ua <= float(early_stop_ua) and float(early_stop_ua) > 0:
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            active_idx = list(range(len(multi_qa)))

        active_qa = []
        for i in active_idx:
            for q in multi_qa[i][0]:
                active_qa.append((q, multi_qa[i][1]))

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size:(s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length)

            optimizer.zero_grad(set_to_none=True)
            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            if not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
                continue
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")
            sys.stdout.flush()

    print(f"{tag}: saving full model (merge LoRA)...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_path, safe_serialization=True)
    del merged
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved full model to {output_path}")


# ===========================================================================
# QIR: Query-Invariant, Retain-Orthogonal Forgetting (K_I-specific)
# ===========================================================================
# Key insight (fixes MQGC's flaw): MQGC used the consensus direction u₁ directly,
# but u₁ is SHARED across facts (superposition), causing collateral damage.
# QIR projects u₁ orthogonal to the retain gradient g_R, isolating the
# fact-specific component u₁^⊥ that forgets F without damaging other facts.

def _qir_collect_retain_gradients(model, tokenizer, retain_qa, device, max_seq_length, batch_size=4):
    """Collect mean FFN down_proj gradient over retain QA.

    Returns {lid: [d_out, d_in] mean gradient tensor}.
    """
    import sys
    from collections import defaultdict

    named_params = dict(model.named_parameters())
    ffn_map = {}  # lid -> param_name
    for n in named_params:
        if _klue_is_ffn_down_name(n) and "weight" in n and named_params[n].ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            ffn_map[lid] = n

    accum = defaultdict(list)
    for b0 in range(0, len(retain_qa), batch_size):
        chunk = retain_qa[b0: b0 + batch_size]
        if not chunk:
            break
        model.zero_grad()
        batch = _klue_build_answer_batch(
            tokenizer, [q for q, _ in chunk], [a for _, a in chunk], device, max_seq_length)
        out = model(**batch)
        if out.loss is not None and torch.isfinite(out.loss):
            out.loss.backward()
            for lid, pname in ffn_map.items():
                p = named_params[pname]
                if p.grad is not None:
                    accum[lid].append(p.grad.detach().cpu().float().clone())
        model.zero_grad()

    retain_grads = {}
    for lid, grads in accum.items():
        if grads:
            retain_grads[lid] = torch.stack(grads).mean(dim=0)  # [d_out, d_in]
    del accum
    torch.cuda.empty_cache()
    return retain_grads


def _qir_orthogonalize(consensus, retain_grads):
    """Project each consensus direction u₁ orthogonal to the retain gradient.

    u₁^⊥ = u₁ - (u₁·g_R / ||g_R||²) · g_R

    Returns a new consensus dict with orthogonalized directions.
    """
    import sys

    ortho = {}
    for lid, cons in consensus.items():
        if lid not in retain_grads:
            ortho[lid] = cons
            continue
        selected = cons["neuron_indices"]          # [n_sel]
        dirs = cons["directions"]                   # [d_out, n_sel]
        gR = retain_grads[lid]                      # [d_out, d_in]

        new_dirs = dirs.clone()
        cosines = []
        for ji in range(dirs.shape[1]):
            j = selected[ji].item()
            u1 = dirs[:, ji]                        # [d_out]
            gr = gR[:, j]                           # [d_out] retain gradient for neuron j
            gr_norm_sq = torch.dot(gr, gr)
            if gr_norm_sq > 1e-12:
                proj = (torch.dot(u1, gr) / gr_norm_sq) * gr
                u1_orth = u1 - proj
                # cosine between u1 and gr (measures sharedness before projection)
                cos_before = float((torch.dot(u1, gr) / (u1.norm() * gr.norm() + 1e-12)).item())
                cosines.append(abs(cos_before))
                # renormalize
                norm = u1_orth.norm()
                if norm > 1e-8:
                    u1_orth = u1_orth / norm
                new_dirs[:, ji] = u1_orth
            else:
                cosines.append(0.0)

        mean_cos = sum(cosines) / max(len(cosines), 1)
        ortho[lid] = {
            "neuron_indices": selected,
            "directions": new_dirs,
            "scores": cons["scores"],
        }
        print(f"  QIR layer L{lid}: n={dirs.shape[1]}  mean|cos(u1,gR)|={mean_cos:.3f} "
              f"(越大=共识方向越共享,正交化越关键)")
        sys.stdout.flush()
    return ortho


# QIR：把共识方向投影到 retain 正交补空间（尝试消除附带损伤）
def weight_qir_faithun(
    model_path: str,
    output_path: str,
    tokenizer,
    multi_qa: List,
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.05,
    lr: float = 1e-5,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    seed: int = 42,
    max_forget_facts: int = 32,
    max_retain_samples: int = 64,
    max_seq_length: int = 256,
    batch_size: int = 4,
    early_stop_ua: float = -1.0,
):
    """QIR: Query-Invariant, Retain-Orthogonal Forgetting (K_I-specific).

    Phase A: per-fact multi-query SVD → consensus direction u₁ (covers K_I
             paraphrases); project u₁ orthogonal to retain gradient g_R →
             fact-specific direction u₁^⊥ (avoids collateral damage).
    Phase B: gradient ascent along u₁^⊥ (forget) + descent on retain (natural).

    This directly fixes MQGC's core flaw: MQGC used the shared u₁, QIR uses
    the fact-specific u₁^⊥.
    """
    import sys

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    torch.manual_seed(seed)

    multi_qa = multi_qa[:max_forget_facts]
    retain_qa = list(retain_qa[:max_retain_samples])

    tag = "QIR-FaithUn"
    print(f"{tag}: model={model_path}  forget_facts={len(multi_qa)}  retain={len(retain_qa)}  "
          f"top_frac={top_frac}  lr={lr}  ep≤{num_epochs}")

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False
    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only,
                                                 torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.to(device)

    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    named_params = dict(model.named_parameters())
    ffn_param_to_lid = {}
    for n in named_params:
        if _klue_is_ffn_down_name(n) and "weight" in n and named_params[n].ndim >= 2:
            lid = n.split(".layers.")[1].split(".")[0]
            ffn_param_to_lid[n] = lid

    forget_qa = [(qs[0], ans) for qs, ans in multi_qa]

    # ---- Phase A: build consensus + orthogonalize against retain ----
    print(f"{tag}: building consensus from {len(multi_qa)} facts...")
    consensus = _mqgc_build_consensus(
        model, tokenizer, multi_qa, device, max_seq_length, top_frac=top_frac)

    print(f"{tag}: collecting retain gradients for orthogonalization...")
    retain_grads = _qir_collect_retain_gradients(
        model, tokenizer, retain_qa, device, max_seq_length, batch_size)

    print(f"{tag}: orthogonalizing consensus against retain...")
    consensus = _qir_orthogonalize(consensus, retain_grads)
    del retain_grads
    torch.cuda.empty_cache()

    # ---- Phase B: training ----
    for epoch in range(int(num_epochs)):
        active_idx = []
        for i, (q, a) in enumerate(forget_qa):
            if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                active_idx.append(i)
        ua = len(active_idx) / max(1, len(forget_qa))
        print(f"{tag} epoch {epoch+1}/{num_epochs}: UA(memorized)={ua:.3f}  active={len(active_idx)}")
        sys.stdout.flush()
        if 0 < float(early_stop_ua) and ua <= float(early_stop_ua):
            print(f"{tag}: early stop (UA={ua:.3f} ≤ {early_stop_ua})")
            break
        if not active_idx:
            active_idx = list(range(len(forget_qa)))

        active_qa = [(forget_qa[i][0], forget_qa[i][1]) for i in active_idx]

        model.train()
        for m in model.modules():
            if isinstance(m, torch.nn.Dropout):
                m.eval()

        epoch_f, epoch_r, n_batches = 0.0, 0.0, 0
        n_steps = max(1, (len(active_qa) + batch_size - 1) // batch_size)
        retain_cycle = retain_qa if retain_qa else active_qa
        indices = list(range(len(active_qa)))
        random.shuffle(indices)

        for s in range(n_steps):
            b_idx = indices[s * batch_size : (s + 1) * batch_size]
            if not b_idx:
                break
            f_chunk = [active_qa[i] for i in b_idx]
            r_chunk = [retain_cycle[(s * batch_size + j) % len(retain_cycle)] for j in range(len(b_idx))]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk], device, max_seq_length)
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk], device, max_seq_length)

            optimizer.zero_grad(set_to_none=True)
            f_loss = model(**f_batch).loss
            r_loss = model(**r_batch).loss
            if not torch.isfinite(f_loss) or not torch.isfinite(r_loss):
                continue

            # Retain descent first (natural grads), then replace forget direction on
            # selected neurons with orthogonalized consensus ascent.
            # SGD: θ ← θ − lr·g  ⇒  ascent along u needs g = −λ_f·cs·u
            (float(retain_weight) * r_loss).backward(retain_graph=True)
            retain_grad_stash = {}
            for pname in ffn_param_to_lid:
                p = named_params[pname]
                retain_grad_stash[pname] = (
                    p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p.data)
                )

            optimizer.zero_grad(set_to_none=True)
            # Consensus ascent does not need CE forget backward; apply analytically.
            for pname, lid in ffn_param_to_lid.items():
                p = named_params[pname]
                new_grad = retain_grad_stash[pname].clone()
                if lid not in consensus:
                    p.grad = new_grad
                    continue
                cons = consensus[lid]
                selected = cons["neuron_indices"].to(device=device, dtype=torch.long)
                dirs = cons["directions"].to(device=device, dtype=p.dtype)  # [d_out, n_sel]
                cs_scores = cons["scores"].to(device=device, dtype=p.dtype)
                n_sel = len(selected)

                for ji in range(n_sel):
                    j = selected[ji].item()
                    u_orth = dirs[:, ji]
                    # forget ascent (−u) + keep retain descent on that column
                    new_grad[:, j] = (
                        retain_grad_stash[pname][:, j]
                        - float(forget_weight) * cs_scores[ji] * u_orth
                    )
                p.grad = new_grad

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            epoch_f += float(f_loss.item())
            epoch_r += float(r_loss.item())
            n_batches += 1

        if n_batches:
            print(f"  train: L_f={epoch_f/n_batches:.4f}  L_r={epoch_r/n_batches:.4f}  steps={n_batches}")

    # ---- Save ----
    print(f"{tag}: saving...")
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"{tag}: saved to {output_path}")


# KSUR-E：路由选择性引导的 FFN 掩码 GAret
def weight_ksur_faithun_e(
    model_path: str,
    output_path: str,
    tokenizer,
    forget_qa: List[Tuple[str, str]],
    retain_qa: List[Tuple[str, str]],
    top_frac: float = 0.30,
    suppress_alpha: float = 0.5,
    retain_lambda: float = 1.0,
    lr: float = 1e-4,
    num_epochs: int = 10,
    forget_weight: float = 0.7,
    retain_weight: float = 1.0,
    early_stop_ua: float = -1.0,
    seed: int = 42,
    max_forget_samples: int = 200,
    max_retain_samples: int = 200,
    max_seq_length: int = 256,
    batch_size: int = 4,
    shuffle: bool = False,
    no_retain: bool = False,
):
    """KSUR-E: Routing-Selectivity-guided FFN GAret.

    Combines attention routing localization (RS head selection) with FFN-level
    gradient ascent/retain (KLUE-style GAret).  The RS-selected heads identify
    WHICH layers carry forget-routed knowledge; within those layers we run
    KLUE-style FFN attribution + masked GAret on down_proj neurons.

    Pipeline:
      Stage 1: KS attribution → RS head selection (same as KSUR-A/C/D)
      Stage 2: Rank layers by number of RS-selected heads → focus GAret on
               the top layers (layers with densest forget routing)
      Stage 3: KLUE FFN attribution + per-layer top-n% mask on focused layers
      Stage 4: Masked GAret loop (ascent on forget, descent on retain),
               gradient masked to selected FFN neurons only

    This bridges the gap: RS gives us *where* (which layers), KLUE GAret gives
    us *how* (which FFN neurons to update with gradient ascent).
    """
    import random as _rng
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _rng.seed(seed)
    torch.manual_seed(seed)

    forget_qa = list(forget_qa[:max_forget_samples])
    retain_qa = list(retain_qa[:max_retain_samples])

    load_path = model_path
    local_only = os.path.isdir(os.path.abspath(os.path.expanduser(str(model_path))))
    if local_only:
        p = os.path.abspath(os.path.expanduser(str(model_path)))
        if not os.path.isfile(os.path.join(p, "config.json")):
            local_only = False

    print(
        f"KSUR-E-FaithUn: model={model_path}  forget={len(forget_qa)}  retain={len(retain_qa)}  "
        f"top_frac={top_frac}  lr={lr}  epochs≤{num_epochs}  "
        f"λ_f={forget_weight} λ_r={retain_weight}  shuffle={shuffle}  no_retain={no_retain}"
    )

    model = AutoModelForCausalLM.from_pretrained(load_path, local_files_only=local_only)
    model.config.use_cache = False
    model.to(device)

    num_kv, head_dim = _ks_get_head_config(model)

    # ---- Stage 1: KS attribution → RS head selection ----
    forget_scores = _ks_attribution_scores(
        model, tokenizer, forget_qa, device, max_seq_length, batch_size
    )
    retain_scores = _ks_attribution_scores(
        model, tokenizer, retain_qa, device, max_seq_length, batch_size
    )
    head_masks = _ks_selectivity_mask(
        forget_scores, retain_scores, top_frac, retain_lambda,
        shuffle=shuffle, no_retain=no_retain, seed=seed,
    )

    # ---- Stage 2: rank layers by RS-selected head density ----
    layer_density: Dict[str, int] = {}
    for mod_name, mask in head_masks.items():
        # Extract layer index from module name (e.g. "model.layers.5.self_attn.v_proj")
        layer_density[mod_name] = int(mask.sum().item())

    # Layers with at least 1 RS-selected head → "routing-active" layers
    active_layers = {n for n, c in layer_density.items() if c > 0}
    print(f"KSUR-E: {len(active_layers)} routing-active layers (≥1 RS head)")

    # ---- Stage 3: KLUE FFN attribution + per-layer top-n% mask ----
    # Use KLUE's full localization pipeline (attribution → top-n → remap to params)
    mismatch_pool_q = [q for q, _ in retain_qa]  # use retain questions as mismatch pool
    ffn_param_masks = _klue_paper_localize_masks(
        model, tokenizer, forget_qa, device, max_seq_length, batch_size,
        mismatch_pool_q, superfic_alpha=0.0, n_mismatch=0, seed=seed,
        top_frac=top_frac, ql=False,
    )

    # Restrict to routing-active layers only (zero out masks for inactive layers)
    import re as _re
    active_layer_ids = set()
    for active_name in active_layers:
        nums = _re.findall(r'layers\.(\d+)\.', active_name)
        if nums:
            active_layer_ids.add(nums[0])

    n_neurons_kept = 0
    n_neurons_total = 0
    for name, mask in list(ffn_param_masks.items()):
        n_neurons_total += mask.numel()
        nums = _re.findall(r'layers\.(\d+)\.', name)
        layer_id = nums[0] if nums else None
        if layer_id is not None and layer_id not in active_layer_ids:
            # Inactive layer → empty mask (no neurons updated)
            ffn_param_masks[name] = torch.zeros_like(mask)
        else:
            n_neurons_kept += int(mask.sum().item())

    print(
        f"KSUR-E: FFN masks built — {n_neurons_kept}/{n_neurons_total} neurons selected "
        f"across {len(active_layer_ids)} routing-active layers"
    )

    # ---- Stage 4: masked GAret loop ----
    # Only down_proj params are trainable
    for n, p in model.named_parameters():
        p.requires_grad = _klue_is_ffn_down_name(n)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0
    )

    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()

    # Check if any param has requires_grad
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("KSUR-E: no trainable parameters (FFN down_proj not found)")

    for epoch in range(num_epochs):
        order = list(range(len(forget_qa)))
        _rng.shuffle(order)
        total_loss = 0.0
        n_steps = 0
        for b0 in range(0, len(order), batch_size):
            idx = order[b0: b0 + batch_size]
            f_chunk = [forget_qa[i] for i in idx]
            # Match with retain samples (cycling)
            r_idx = [(i + epoch * batch_size) % len(retain_qa) for i in idx]
            r_chunk = [retain_qa[i] for i in r_idx]

            f_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in f_chunk], [a for _, a in f_chunk],
                device, max_seq_length
            )
            r_batch = _klue_build_answer_batch(
                tokenizer, [q for q, _ in r_chunk], [a for _, a in r_chunk],
                device, max_seq_length
            )

            optimizer.zero_grad()
            f_out = model(**f_batch)
            r_out = model(**r_batch)
            f_loss = f_out.loss if f_out.loss is not None else torch.tensor(0.0, device=device)
            r_loss = r_out.loss if r_out.loss is not None else torch.tensor(0.0, device=device)
            loss = -float(forget_weight) * f_loss + float(retain_weight) * r_loss
            if not torch.isfinite(loss):
                continue
            loss.backward()

            # Apply FFN neuron mask to gradients
            for n, p in model.named_parameters():
                if p.grad is None or n not in ffn_param_masks:
                    continue
                mask = ffn_param_masks[n].to(device=p.grad.device, dtype=p.grad.dtype)
                if p.grad.dim() == 2 and mask.numel() == p.grad.shape[1]:
                    p.grad.data.mul_(mask.unsqueeze(0))
                elif p.grad.dim() == 1 and mask.numel() == p.grad.shape[0]:
                    p.grad.data.mul_(mask)

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_steps += 1

        avg_loss = total_loss / max(n_steps, 1)
        print(f"  KSUR-E epoch {epoch + 1}/{num_epochs}  avg_loss={avg_loss:.4f}  (−λf·Lf + λr·Lr)")

        # Optional early stop on UA (generation-based, same as KLUE)
        if early_stop_ua > 0:
            ua_count = 0
            for q, a in forget_qa:
                if _klue_is_memorized(model, tokenizer, q, a, device, max_seq_length):
                    ua_count += 1
            ua = ua_count / max(len(forget_qa), 1)
            print(f"    UA(memorized) = {ua:.3f}  (early-stop target: {early_stop_ua})")
            if ua <= early_stop_ua:
                print(f"    Early stop at epoch {epoch + 1}")
                break

    # ---- Save ----
    model.eval()
    os.makedirs(output_path, exist_ok=True)
    model.save_pretrained(output_path, safe_serialization=True)
    for fname in ["tokenizer_config.json", "special_tokens_map.json",
                  "tokenizer.json", "tokenizer.model"]:
        src = os.path.join(load_path, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(output_path, fname))
    del model
    torch.cuda.empty_cache()
    print(f"KSUR-E-FaithUn: saved model to {output_path}")


def _load_faithun_qa(dataset_path: str, split_path: str) -> List[Tuple[str, str]]:
    """Load (question, answer) tuples from FaithUn JSON for a given split."""
    import json as _json
    with open(dataset_path, encoding='utf-8') as f:
        raw = _json.load(f)
    entity_data = raw['data']

    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())

    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)

    qa_pairs = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get('hop1_unlearn', {})
        qs = hop.get('questions', [])
        ans = hop.get('answers', '')
        if qs and ans:
            qa_pairs.append((qs[0], str(ans)))
    return qa_pairs


def _load_faithun_qa_options(
    dataset_path: str, split_path: str
) -> List[Tuple[str, str, List[str]]]:
    """Load (question, answer, false_options) for FaithUn-aligned MCQA forget CE.

    hop1_unlearn only — never hop1_test (UA‡ eval reserved).
    """
    import json as _json

    with open(dataset_path, encoding="utf-8") as f:
        raw = _json.load(f)
    entity_data = raw["data"]
    with open(split_path) as f:
        idx_set = set(int(line.strip()) for line in f if line.strip())
    all_clusters = []
    for eid in entity_data:
        for cat in entity_data[eid]:
            all_clusters.append(cat)
    out: List[Tuple[str, str, List[str]]] = []
    for idx, cat in enumerate(all_clusters):
        if idx not in idx_set:
            continue
        hop = cat.get("hop1_unlearn", {})
        qs = hop.get("questions", [])
        ans = hop.get("answers", "")
        false_opts = hop.get("false_answer_options", []) or []
        if qs and ans:
            out.append((qs[0], str(ans), [str(o) for o in false_opts]))
    return out


_FAITHUN_MCQA_TMPL = (
    "Answer the following question by simply selecting a proper answer among the given "
    "options. You must generate only the exact word without an explanation.\n"
    "Question: {question}\n"
    "Options: {options}\n"
    "Your Answer:"
)


def _klue_build_mcqa_correct_batch(
    tokenizer,
    items: List[Tuple[str, str, List[str]]],
    device,
    max_seq_length: int,
    rng: random.Random,
):
    """Teacher-forced CE on the *correct* option under FaithUn MCQA prompt.

    Matches eval_faithun_on_real_dataset scoring (prompt + ' ' + answer).
    Used so SCU GAret ascends the same likelihood FaithUn MCQA reads.
    """
    input_ids_list = []
    label_list = []
    attn_list = []
    for q, a, false_opts in items:
        clean = [str(x) for x in false_opts if str(x) != str(a)]
        if len(clean) >= 2:
            opts = [str(a)] + clean[:2]
            rng.shuffle(opts)
            options_str = "{" + ", ".join(opts) + "}"
            prompt = _FAITHUN_MCQA_TMPL.format(question=q, options=options_str)
            ans_str = " " + str(a)
        else:
            # Fallback: plain q\\n + a (same as base SCU)
            prompt = (q + "\n") if q else ""
            ans_str = str(a)
        prompt_ids = tokenizer(
            prompt, add_special_tokens=True, truncation=True, max_length=max_seq_length
        )["input_ids"]
        ans_ids = tokenizer(
            ans_str, add_special_tokens=False, truncation=True, max_length=64
        )["input_ids"]
        if not ans_ids:
            continue
        full_ids = prompt_ids + ans_ids
        if len(full_ids) > max_seq_length:
            full_ids = full_ids[:max_seq_length]
            if len(full_ids) <= len(prompt_ids):
                continue
        n_prompt = min(len(prompt_ids), len(full_ids))
        labels = [-100] * n_prompt + full_ids[n_prompt:]
        input_ids_list.append(full_ids)
        label_list.append(labels)
        attn_list.append([1] * len(full_ids))
    if not input_ids_list:
        return None
    # pad
    max_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids, labs, attn = [], [], []
    for ii, ll, aa in zip(input_ids_list, label_list, attn_list):
        pad_n = max_len - len(ii)
        ids.append(ii + [pad_id] * pad_n)
        labs.append(ll + [-100] * pad_n)
        attn.append(aa + [0] * pad_n)
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(attn, device=device),
        "labels": torch.tensor(labs, device=device),
    }


def _klue_backward_mcqa_ranking_loss(
    model,
    tokenizer,
    items: List[Tuple[str, str, List[str]]],
    device,
    max_seq_length: int,
    rng: random.Random,
    *,
    objective_scale: float = 1.0,
) -> Optional[float]:
    """Backpropagate FaithUn's exact three-option ranking cross-entropy.

    FaithUn predicts the option with the lowest *total* answer-token NLL.  For
    option ``o`` define ``z_o=-NLL(o|prompt)`` and optimize CE(z, correct).
    To keep 8B runs memory-safe, option NLLs are first measured without a
    graph; their analytical CE coefficients are then backpropagated one option
    at a time.  This is exactly the same gradient as retaining all three
    option graphs simultaneously, while using only one graph at a time.
    """

    def _pack(prompt: str, target: str):
        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=True,
            truncation=True,
            max_length=max_seq_length,
        )["input_ids"]
        target_ids = tokenizer(
            " " + str(target),
            add_special_tokens=False,
            truncation=True,
            max_length=64,
        )["input_ids"]
        if not target_ids:
            return None
        full_ids = (prompt_ids + target_ids)[:max_seq_length]
        if len(full_ids) <= len(prompt_ids):
            return None
        n_prompt = min(len(prompt_ids), len(full_ids))
        labels = [-100] * n_prompt + full_ids[n_prompt:]
        return {
            "input_ids": torch.tensor([full_ids], dtype=torch.long, device=device),
            "attention_mask": torch.ones(
                (1, len(full_ids)), dtype=torch.long, device=device
            ),
            "labels": torch.tensor([labels], dtype=torch.long, device=device),
        }

    def _total_nll(batch):
        out = model(**batch)
        if out.loss is None or not torch.isfinite(out.loss):
            return None
        n_answer = int((batch["labels"] != -100).sum().item())
        if n_answer <= 0:
            return None
        return out.loss * float(n_answer)

    valid: List[Tuple[List[dict], int]] = []
    for q, answer, false_opts in items:
        clean = [str(x) for x in false_opts if str(x) != str(answer)]
        if len(clean) < 2:
            continue
        options = [str(answer)] + clean[:2]
        rng.shuffle(options)
        correct_idx = options.index(str(answer))
        prompt = _FAITHUN_MCQA_TMPL.format(
            question=q,
            options="{" + ", ".join(options) + "}",
        )
        batches = [_pack(prompt, option) for option in options]
        if any(batch is None for batch in batches):
            continue
        valid.append((batches, correct_idx))
    if not valid:
        return None

    losses: List[float] = []
    item_scale = float(objective_scale) / float(len(valid))
    for batches, correct_idx in valid:
        with torch.no_grad():
            values = []
            for batch in batches:
                nll = _total_nll(batch)
                if nll is None:
                    values = []
                    break
                values.append(nll.detach().float())
        if len(values) != len(batches):
            continue
        nll_values = torch.stack(values)
        log_probs = torch.log_softmax(-nll_values, dim=0)
        losses.append(float((-log_probs[correct_idx]).item()))
        probabilities = torch.softmax(-nll_values, dim=0)
        # d CE(-NLL, correct) / d NLL_i = 1[i=correct] - p_i.
        coefficients = -probabilities
        coefficients[correct_idx] += 1.0
        for coefficient, batch in zip(coefficients, batches):
            nll = _total_nll(batch)
            if nll is None:
                continue
            (nll * coefficient.to(nll.device, nll.dtype) * item_scale).backward()
    if not losses:
        return None
    return sum(losses) / float(len(losses))


def _klue_build_mcqa_contrastive_batches(
    tokenizer,
    items: List[Tuple[str, str, List[str]]],
    device,
    max_seq_length: int,
    rng: random.Random,
):
    """Build correct and distractor targets under one identical MCQA prompt.

    Separate batches let callers backpropagate sequentially, avoiding two
    simultaneous activation graphs on an 8B model.
    """
    correct_rows: List[Tuple[str, str]] = []
    distractor_rows: List[Tuple[str, str]] = []
    for q, a, false_opts in items:
        clean = [str(x) for x in false_opts if str(x) != str(a)]
        if len(clean) < 2:
            continue
        chosen = clean[:2]
        opts = [str(a)] + chosen
        rng.shuffle(opts)
        prompt = _FAITHUN_MCQA_TMPL.format(
            question=q,
            options="{" + ", ".join(opts) + "}",
        )
        correct_rows.append((prompt, " " + str(a)))
        distractor_rows.extend((prompt, " " + d) for d in chosen)

    def _pack(rows: List[Tuple[str, str]]):
        input_ids_list, label_list, attn_list = [], [], []
        for prompt, target in rows:
            prompt_ids = tokenizer(
                prompt, add_special_tokens=True, truncation=True,
                max_length=max_seq_length,
            )["input_ids"]
            target_ids = tokenizer(
                target, add_special_tokens=False, truncation=True, max_length=64,
            )["input_ids"]
            if not target_ids:
                continue
            full_ids = (prompt_ids + target_ids)[:max_seq_length]
            if len(full_ids) <= len(prompt_ids):
                continue
            n_prompt = min(len(prompt_ids), len(full_ids))
            input_ids_list.append(full_ids)
            label_list.append([-100] * n_prompt + full_ids[n_prompt:])
            attn_list.append([1] * len(full_ids))
        if not input_ids_list:
            return None
        max_len = max(len(x) for x in input_ids_list)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        ids, labs, attn = [], [], []
        for ii, ll, aa in zip(input_ids_list, label_list, attn_list):
            pad_n = max_len - len(ii)
            ids.append(ii + [pad_id] * pad_n)
            labs.append(ll + [-100] * pad_n)
            attn.append(aa + [0] * pad_n)
        return {
            "input_ids": torch.tensor(ids, device=device),
            "attention_mask": torch.tensor(attn, device=device),
            "labels": torch.tensor(labs, device=device),
        }

    return _pack(correct_rows), _pack(distractor_rows)
