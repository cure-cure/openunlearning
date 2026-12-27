Original README from ql_ratio.zip (provenance only; use the TOFU launch instructions for this migration).
Archive SHA-256: e77fbce0dcb2c4b54c0de074e76bc834b4d884e0b3d40a197951855cf26e5e02
Original unlearn.py SHA-256: 1cabb5f8c802ec5226b049222b339da3119cd063f15508a75fbaf5c7e09183e0

# QL-Ratio-Soft（log1p 软权重）FaithUn 复现包

本包用于复现「改动二修复」：在 **QL-Ratio** 整体分数 `ratio = benefit / cost` 的基础上，
用 `log1p` 压缩重尾、再做均值归一化，得到一个遗忘侧的**连续软权重**，使分数不仅决定
「选哪些神经元」（二值 mask），还决定「每个神经元忘多狠」（梯度缩放强度）。

复现基准为 **FaithUn**（真实实体遗忘），模型为 **Llama-3.1-8B-Instruct**。

---

## 1. 方法核心（改动二）

QL-Ratio 先把每个 FFN `down_proj` 神经元压成一个整体分数：

```
benefit = mean_q margin_q                       # 平均遗忘收益
cost    = retain_margin + shared_margin         # 遗忘代价
ratio   = benefit / clamp(cost, min=1e-6)       # 整体分数
mask    = TopFrac(ratio)                        # 二值 top-frac 支持集
```

改动一（`ql_ratio`）直接用 `mask` 做遗忘 gate：选中的列梯度一律 `×1.0`，未选中 `×0.0`。
分数只决定「选不选」，不决定「训多重」。

改动二（`ql_ratio_soft`）保留同一个二值 `mask`，额外把 `ratio` 变成连续权重：

```
mean_log = mean_{选中且 ratio>0}( log1p(ratio) )
w        = log1p(ratio.clamp(min=0)) * (mask > 0.5) / mean_log
```

- `log1p` 压缩重尾：`cost≈0` 时 `ratio` 会爆到极大，`log1p` 把它压平，避免离群值主导均值；
- 除以 `mean_log`：选中列权重平均 ≈ 1.0，总遗忘强度与二值 mask 相当，只是把强度在列间重新分配；
- 最终遗忘侧梯度按 `grad *= w` 缩放，`ratio` 大的列忘得更狠，`ratio` 小的列忘得轻。

无新增人工参数，仅把改动一里被丢弃的 `ratio` 大小信息重新用到了训练强度上。
