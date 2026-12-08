# OSCL 复刻 (CWRU), v5-check

## v5-check: 严格版 (论文式 9) 的实现敏感性检查
目的: 确认论文版开集 FPR≈100% 是式 9 本身的问题, 还是我自定的实现细节造成的。
`py -3.11 run_check.py` 复用 runs_paper 的 BYOL 权重, 只跑开集 L=10 seed 0, 共 5 组:
A 论文原样 (τq=0.5) / B τq=0.3 / C τq=0.7 / D Lop 不回传到投影头 g (`--detach_g_op`) / E 加 OVA 熵最小化 (`--ova_ent 1`)。
新增诊断 (都用真实标签计算, 只打印, 不参与训练):
- 训练日志: 每 16 epoch 打印 "未知伪标签" 在真未知/已知样本中的比例, 以及真未知样本的 q_unk 均值。
- 测试指标: q_fpr / q_known_rejected / q_auroc = 不用开集分类器 O, 直接用式 9 的 q_unk>0.5 判未知的结果和 AUROC。
结果汇总在 `runs_check\summary_check.txt`。其余行为与 v4-paper 相同。

# 以下为 v4-paper 说明

## v4-paper: 尽量严格按论文 (相对 v3 的改动)

按论文表 I 重做数据, 开集严格用论文式 9 (不加标签传播):
- 分段步长 32: 每条信号前 80% 训练 / 后 20% 测试, 再切 1024 点片段。正常类用全长信号 (不截断)。
  得到已知 10 类 训练 33232 / 测试 8072, 论文表 I 为 33229 / 8072 (仅差 3 个)。
- 未知类 MFPT 外圈: 训练 2258 / 测试 2258, 与表 I 一致 (从 80%/20% 两段中各随机取, 互不重叠)。
- 数据文件 `cwru_oscl_paper_v1.npz` (45820 张图), 在分支 `oscl-data-paper-v1`。
- 开集: `--open_fix none` (论文式 9 + 双重过滤, 与 v1 相同)。
- 预训练断点: 每 5 epoch 存一次, 中断后同一命令重跑会自动续训。
- summary.txt 附论文表 II / 表 III 中对应标签数的完整数字。
- 仍是自定的部分: ResNet50 用 ImageNet 初始化, τq=0.5, τp=0.95, μ=7, 图像统一缩放到 64x64, FPR = 未知被判为已知的比例。

# 以下为 v3 说明

## v3 改动 (相对 v2)

v2 在论文协议 (10 类 CWRU 已知 + MFPT 外圈作未知) 下全部约 99.8%, FPR 0, 没有提升空间。
v3 新增 `--protocol cwru021` (不是论文协议, 是更难的自定协议):
- 已知 7 类: N, B007, B014, IR007, IR014, OR007, OR014 (新标签 0..6)
- 未知: B021, IR021, OR021 (同一台设备上的新故障, 标签 7), 不用 MFPT
- 训练集无标签: 已知约 2642 + 未知约 1135; 测试集: 已知 644 + 未知 276
- 标签数用 7 / 70 / 2000 (每类 1 / 10 / 约 285 个)
- 直接复用 v1 的 BYOL 权重 (预训练时已见过全部 CWRU 无标签图, 不含标签)
- `--protocol paper` (默认) 与 v2 完全相同

运行:
```
py -3.11 oscl.py finetune --protocol cwru021 --device cuda --backbone runs_v1\byol_backbone_seed0.pt --labeled 7,70,2000 --seeds 0,1,2,3,4 --out runs_v3
```

# 以下为 v2 说明

## v2 改动 (相对 v1)

v1 本地结果: 开集 L=10/2000 的 open_fpr=100 (开集分类器从不输出"未知"), L=100 为 63%。
原因: 多二分类器 M 只用已知类标签样本训练, 对未知样本也给出约 0.6 的 "属于某类" 概率, 论文式 9 算出的未知概率很少超过 0.5, 开集分类器 O 拿不到 "未知" 训练目标。

v2 (`--open_fix lp`, 默认, 只在开集设定生效; 闭集设定代码与 v1 完全相同):
1. 微调开始前做一次 11 类标签传播 (冻结特征的 kNN 图, k=10)。已知类种子 = 有标签样本, 未知类种子 = 与所有有标签样本最不相似的 2% 无标签样本。得到每个无标签样本 "未知/已知" 的判定。不使用无标签样本的真实标签。
2. 判为未知的样本: O 的伪标签 = 未知类 (one-hot), 同时作为 M 所有二分类器的负样本; 并从 Lui 中排除。
3. 判为已知的样本: O 的伪标签仍用论文的 p*o (去掉未知那一维后归一化), 阈值 τq 不变。
日志里 `LP 未知判定` 一行会打印诊断 (用真实标签算, 只打印不参与训练): 真未知召回率、已知被误判率。
`--open_fix none` 恢复 v1/论文原式。

沙箱验证 (ImageNet 特征 + 特征级模拟, 不是你的 BYOL 特征, 只作方向参考): LP 召回约 97%, 已知误判约 0.2~0.3%; 开集 FPR 从 v1 的 54~76% 降到 1~2%, 已知样本几乎不被拒识。

## v1 说明 (以下内容仍适用)


复刻论文: Cheng et al., *An Open-Set Semi-Supervised Contrastive Learning for Bearing Fault Diagnosis*, IEEE TIM 74 (2025) 2537010。
作者未公开代码, 本实现按论文文字重写, 论文没写的设定见文末"自定设定"。

## 文件

| 文件 | 说明 |
|---|---|
| `oscl.py` | 主程序: BYOL 预训练 + 三分类器联合微调 + 评估 + 汇总 (本地只跑这个) |
| `prepare_cwru_oscl.py` | 数据准备脚本 (已在沙箱跑完, 仅供查阅/以后修改) |

数据在另一个分支 `oscl-data-v1`:
`cwru_oscl_v1.npz` (5166 张 3x64x64 uint8 图, 含原始 1024 点片段), `cwru_oscl_v1.json` (划分与样本数),
`resnet50-0676ba61.pth.part00~02` + `merge_parts.py` (torchvision 官方 ImageNet ResNet50 权重, 分卷)。

## 运行步骤 (PowerShell)

1. 两个分支都 Download ZIP 并解压, 把数据分支里的所有文件复制到代码文件夹 (与 `oscl.py` 同级)。
2. 合并权重 (几秒):
   ```
   python merge_parts.py
   ```
   看到 `sha256 校验通过` 即可。
3. v2 不需要重新预训练, 直接用 v1 生成的 `runs_v1\byol_backbone_seed0.pt`:
   ```
   py -3.11 oscl.py finetune --device cuda --backbone runs_v1\byol_backbone_seed0.pt --seeds 0,1,2,3,4 --out runs_v2
   ```

依赖: numpy + PyTorch(CUDA)。不需要 torchvision / sklearn。CPU 线程固定为 4, 数据和增强全在 GPU 上, 不开 DataLoader 子进程。

## 预计耗时 (RTX 2060)

| 步骤 | 每次 | 次数 | 小计 |
|---|---|---|---|
| BYOL 预训练 150 epoch | 约 15~30 min (约 6~12 s/epoch) | 1 | 15~30 min |
| 微调一次 (C 预训练 200 epoch + 联合 128 epoch) | 约 3~5 min | 每个 seed 6 次 | 每个 seed 20~30 min |
| 步骤 3 (seed 0) | | | 约 40~60 min |
| 步骤 4 (seed 1~4) | | | 约 1.5~2 h |

估算方法: 你还没跑过这个网络, 没有实测日志。我是按 ResNet50 在 64x64 输入下的计算量 (约为 224x224 的 1/12), 加上 RTX 2060 混合精度的常见吞吐估的, 误差可能有 2~3 倍。
沙箱 CPU (4 线程) 实测: 预训练 133 s/epoch, 联合微调 30 s/epoch, GPU 一般快 15~40 倍。
**怎么核对**: 日志里每个预训练 epoch 会打印 `xx s/epoch 剩余约 xx min`; 微调日志每 16 epoch 打印一次 `xx s/epoch`, 结束时打印 `finetune_sec`。用这些数乘以次数就是准确总时间。

## 输出 (`runs_v1/`)

- `pretrain_seed0.log`, `byol_backbone_seed0.pt`
- `finetune_<setting>_L<标签数>_seed<k>.log`: 每 16 epoch 的损失与测试指标
- `results.csv`: 每次运行一行
- `summary.txt`: 按 (setting, 标签数) 汇总 mean±std, 并附论文正文里能读到的 CWRU 数字

指标:
- closed 设定: `closed_acc / closed_f1` (闭集分类器 C, 测试集只有 10 个已知类)
- open 设定: `open_acc / open_f1` (开集分类器 O, 11 类: 10 已知 + 未知), `open_fpr` = 未知样本被判成已知类的比例 (越低越好), `open_known_rejected` = 已知样本被拒成未知的比例
- 结果一律取最后一个 epoch, 不在测试集上挑最优 epoch

论文对照 (CWRU, 正文数字): 闭集 L=10 Acc 97.26, L=100 约 97.5; 开集 L=10 Acc 93.0 / FPR 2.9, L=100 Acc 93.53。

## 自定设定 (论文没写清的地方)

数据:
- CWRU 12k 驱动端 0 HP, 10 类: N, B007/014/021, IR007/014/021, OR007/014/021 (@6 点钟)。文件 97,118,185,222,105,169,209,130,197,234。
- 每条信号前 80% 做训练、后 20% 做测试, 再分段 (长度 1024, **步长 256**), 训练/测试段不重叠。正常类截断到 122000 点, 与故障文件等长。每类约 375 训练 / 92 测试。
- 未知类: MFPT OuterRaceFault_1~3 (论文做法), 原采样率不重采样, 随机取 378 训练 / 92 测试 (与一个已知类数量相当)。
- 三通道: STFT (hann, 64, overlap 32, 取幅值), CWT (Morlet, 尺度 1..1024, FFT 实现, 取幅值), TDC (1024 -> 32x32); 每通道 min-max 归一化后统一缩放到 **64x64**。

模型与训练:
- ResNet50 用 **ImageNet 初始化** (论文没说; lr 3e-5 很小, 更像在预训练权重上继续训)。`--init random` 可改为随机初始化。
- BYOL: projector/predictor 为 2048-4096-256 / 256-4096-256 (BN+ReLU), EMA τ=0.99, Adam lr 3e-5, batch 64, 150 epoch, 混合精度。
- **预训练数据 = 训练 + 测试的全部无标签图 (含未知类)**, 与论文一致。`--pretrain_data train` 只用训练集, 更严格。
- 默认只预训练一次 (seed 0), 5 个 seed 共用; `--pretrain_per_seed` 改为每个 seed 各训一次 (时间 x5)。
- 微调时 ResNet50 冻结; 训练 C (2048-256-10), 投影头 g (2048-1024-128), 多二分类器 M (128 -> 2x10), 开集分类器 O (128-128-11)。
- 阈值 τq=0.5, τp=0.95, μ=7 (IOMatch 默认值); 优化器 Adam lr 1e-3; λmb=λop=λui=1。
- 微调 1 个 epoch = 遍历一遍无标签数据 (约 9~10 step), 128 epoch 约 1200 step。`--steps_per_epoch` 可改。
- 增强 (GPU 实现): 弱 = 水平翻转 (p=0.5) + 高斯模糊 3x3, σ∈[1,2] (p=0.5); 强 = 翻转 + RandomCrop(64, pad 8) + ColorJitter(0.8,0.8,0.8,0.2, p=0.8) + 随机灰度 (p=0.5); BYOL 两个视图 = 强增强 + 模糊。
- 标签样本按类均衡抽取 (L=10 即每类 1 个), 由 seed 决定。

## 沙箱 CPU 冒烟测试 (只验证流程能跑通, 数字不可与论文比)

BYOL 只训 1 epoch + open 设定 L=100 微调 24 epoch: open_acc 78.2, open_fpr 12.0, 闭集 acc 82.2, 开集指标随 epoch 稳定上升。正式结果以你本地完整运行为准。
