"""r=16 push 50 epoch + 2x lr → 测 kNN 结构是否增强"""
import torch, os, numpy as np, copy
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForSeq2Seq
from datasets import load_from_disk

model_name = os.environ['MODEL']
device = torch.device('cuda')

forget_ds = load_from_disk('./tofu_local/forget05')
retain_ds = load_from_disk('./tofu_local/retain90')
forget_texts = [e['question'] + '\n' + e['answer'] for e in forget_ds][:64]

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

def tok(ex):
    r = tokenizer(ex['question'] + '\n' + ex['answer'], truncation=True, max_length=256)
    r['labels'] = r['input_ids'].copy(); return r

f_tok = forget_ds.map(tok); r_tok = retain_ds.map(tok)
f_tok.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
r_tok.set_format(type='torch', columns=['input_ids','attention_mask','labels'])

bl_adapter = f'checkpoints/tofu/{model_name}/20-epochs/lora_adapter'

def train_push(ds, epochs, lr, label):
    base = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model = PeftModel.from_pretrained(base, bl_adapter, is_trainable=True)
    for n, p in model.named_parameters():
        p.requires_grad = ('lora' in n)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir='./tmp_trainer', per_device_train_batch_size=8,
            num_train_epochs=epochs, learning_rate=lr, weight_decay=0.01,
            logging_strategy='no', save_strategy='no', report_to='none',
            bf16=torch.cuda.is_available(), fp16=False,
        ),
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding=True),
    )
    trainer.train()
    print(f'{label}: trained {epochs}epoch lr={lr}')
    return model

# 训练三组 forget_push
print('Training forget_push ep=50 lr=2e-4...')
m_50_lr2 = train_push(f_tok, 50, 2e-4, 'F50_lr2')
print('Training forget_push ep=100 lr=2e-4...')
m_100 = train_push(f_tok, 100, 2e-4, 'F100')

# baseline_on_retain (现有)
bl_retain = f'checkpoints/tofu/{model_name}/baseline_on_retain-20-epochs/lora_adapter'

# === 诊断 ===
def diagnose(model_t, model_s, label):
    results = {}
    for layer_idx in [4, 8, 12, 14]:
        data_t, data_s = [], []
        for mn, m in model_t.named_modules():
            if f'layers.{layer_idx}' in mn and 'lora_B' in mn and 'q_proj' in mn and 'default' in mn:
                ht = m.register_forward_hook(lambda m,i,o,d=data_t: d.append((o[0] if isinstance(o,tuple) else o).reshape(-1,o[0].size(-1) if isinstance(o,tuple) else o.size(-1)).detach().mean(dim=0).cpu())); break
        for mn, m in model_s.named_modules():
            if f'layers.{layer_idx}' in mn and 'lora_B' in mn and 'q_proj' in mn and 'default' in mn:
                hs = m.register_forward_hook(lambda m,i,o,d=data_s: d.append((o[0] if isinstance(o,tuple) else o).reshape(-1,o[0].size(-1) if isinstance(o,tuple) else o.size(-1)).detach().mean(dim=0).cpu())); break
        with torch.no_grad():
            for t in forget_texts:
                inp = tokenizer([t], return_tensors='pt', truncation=True, max_length=256, padding=True).to(device)
                _ = model_t(**inp); _ = model_s(**inp)
        ht.remove(); hs.remove()
        if len(data_t)==0: continue
        dA = (torch.stack(data_t,dim=1) - torch.stack(data_s,dim=1)).float()
        n = dA.shape[0]; k_eff = min(8, n-1)
        pts = torch.nn.functional.normalize(dA, dim=1, eps=1e-12)
        dst = torch.cdist(pts, pts); dst.fill_diagonal_(float('inf'))
        knn_idx = torch.topk(dst, k=k_eff, largest=False, dim=1)[1]
        cw = torch.nn.functional.cosine_similarity(
            torch.stack(data_t,dim=1).float(), torch.stack(data_s,dim=1).float(), dim=1
        ).clamp(-1,1)
        u = (1-cw).clamp(min=0); us = u / u.sum().clamp_min(1e-12)
        src = torch.arange(n).unsqueeze(1).expand(-1, k_eff).reshape(-1)
        rows = torch.cat([src, knn_idx.reshape(-1)]); cols = torch.cat([knn_idx.reshape(-1), src])
        Asp = torch.sparse_coo_tensor(torch.stack([rows, cols]), torch.ones_like(rows, dtype=torch.float32), (n, n)).coalesce()
        idx = Asp.indices(); deg = torch.sparse.sum(Asp, dim=1).to_dense().clamp_min(1)
        P = torch.sparse_coo_tensor(idx, Asp.values()/deg[idx[0]], (n, n))
        r = us.clone()
        for _ in range(30):
            r_new = 0.85*torch.sparse.mm(P, r.unsqueeze(1)).squeeze(1)+0.15*us
            if (r_new-r).norm().item()<1e-6: r=r_new; break
            r=r_new
        _, top_idx = torch.topk(r,100)
        rng=np.random.RandomState(42); rand_idx=torch.tensor(rng.choice(n,100,replace=False))
        def intra_dist(indices):
            sub=dst[indices][:,indices]
            return sub[torch.triu(torch.ones(100,100),diagonal=1).bool()].mean().item()
        overlap=len(set(knn_idx[top_idx].flatten().tolist())&set(top_idx.tolist()))/800
        results[layer_idx] = overlap
    ov_mean = np.mean(list(results.values()))
    print(f'{label}: {results}  mean={ov_mean:.1%}')
    return results

base_r = AutoModelForCausalLM.from_pretrained(model_name).to(device)
model_s = PeftModel.from_pretrained(base_r, bl_retain).eval()

diag_50 = diagnose(m_50_lr2, model_s, 'EP50_LR2')
diag_100 = diagnose(m_100, model_s, 'EP100_LR2')

del m_50_lr2, m_100, model_s, base_r
torch.cuda.empty_cache()

print()
print('对比: baseline EP20_LR1  overlap~33-38%')
print('      EP50_LR2         overlap=?')
print('      EP100_LR2         overlap=?')
print('如果 > 40% → 信号浓度提升有效 → kNN结构增强')
