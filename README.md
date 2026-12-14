# 矿盾声鉴（KDSJ）· 设备异常声音监测

**English summary.** KDSJ is a Python toolkit and desktop app for detecting abnormal sounds of industrial machines (fans, pumps, slide rails, valves, mining equipment). A new machine can be modelled from a few recordings of normal operation, with no fault samples. Long recordings are then scanned with a sliding window, and the tool reports alarm events and a CSV report. It also includes supervised fault classification (CNN / ResNet + BKA-optimised LS-SVM), variational mode decomposition (VMD), the synchroextracting transform, and reproducible experiments on the public [MIMII dataset](https://zenodo.org/records/3384388). Interface and docs are in Chinese. License: MIT.

---

设备声音和振动信号的分解、时频分析、异常检测与故障识别软件，带命令行和图形界面。

- **只用正常录音建模**：新设备不需要故障样本，几秒完成建模，CPU 即可运行
- **整段音频滑窗告警**：输出告警时段、异常指数和 CSV 报告
- **有故障样本时做多类识别**：CNN / ResNet / ECA-ResNet 提取特征，再用黑翅鸢优化（BKA）调参的 LS-SVM 分类
- **信号处理**：变分模态分解（VMD）及降噪、同步提取变换时频图、对数梅尔谱
- **优化算法**：三角拓扑聚合优化（TTAO）、黑翅鸢优化（BKA）
- 所有算法都按论文用 Python 自行实现，依赖只有 NumPy、PyTorch，图形界面另需 PySide6

![监测主页](docs/gui_main.png)

## 安装

需要 Python 3.10 或更新版本。

```bash
git clone https://github.com/1562706041ly-cpu/kdsj-machine-sound-monitor.git
cd kdsj-machine-sound-monitor
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install numpy torch               # 有 NVIDIA 显卡时按 https://pytorch.org/get-started/locally/ 安装 CUDA 版
pip install PySide6                   # 只用命令行可以不装
python -m kdsj selftest               # 应显示"0 项失败"
```

## 快速上手（命令行）

```bash
# 1. 用一台设备的正常录音（文件夹里至少 2 个 wav）训练异常检测模型
python -m kdsj train-anomaly 正常录音文件夹 --out 设备1.pt

# 2. 分析一段录音，输出告警事件和报告
python -m kdsj analyze 设备1.pt 录音.wav --report 报告.csv

# VMD 参数寻优与分解
python -m kdsj vmd 信号.wav --optimizer ttao
```

`analyze` 自动识别模型类型。异常检测模型输出“异常指数”（分数 / 阈值），大于 1 就告警。阈值默认取正常样本的 95% 分位数，对应目标误报率约 5%，可以用 `--q` 调整。各命令的完整参数用 `python -m kdsj <命令> --help` 查看。

## 图形界面

```bash
python -m kdsj gui          # Windows 上也可以双击“启动矿盾声鉴.bat”（需要 .venv 环境）
```

1. 登录：演示用的登录页，账号任意，默认密码 `123456`。修改方法见 `kdsj/gui/auth.py` 开头的说明。
2. 左侧“新建设备”：填写设备名称，选择这台设备正常运行时的录音文件夹，几秒完成建模。
3. 选中设备，点“分析录音”，选一个 wav 文件。
4. 波形图上红色为告警时段。点击波形或异常指数曲线上的圆点，可以查看该窗口的时频图。下方是告警记录。
5. “导出报告”保存 CSV。

设备模型和报告保存在 `用户目录/kdsj_data/`。界面背景图可以自己放到 `kdsj/assets/background.jpg`，没有时使用程序生成的背景。

## 目录

```
kdsj/                 软件本体
  audio.py            wav 读写（支持多声道 EXTENSIBLE 格式）、分帧
  tfr.py              同步提取变换时频图（精确版 + 长音频快速版）、对数梅尔谱
  vmd.py              变分模态分解、包络熵/排列熵/峭度、VMD 降噪
  optim.py            TTAO、BKA、随机搜索，带评估缓存和预算
  nets.py             CNN、ResNet、ECA-ResNet
  lssvm.py            LS-SVM 一对一多分类 + BKA 超参数寻优
  anomaly.py          只用正常声音训练的异常检测（马氏距离、自编码器、设备编号分类）
  recognizer.py       多类识别器：训练、保存、加载、预测
  monitor.py          整段音频滑窗识别、告警事件、CSV 报告
  cli.py              命令行入口
  gui/                图形界面（PySide6）
  selftest.py         15 项自检
experiments/          MIMII 数据集实验脚本
results/              实验结果和结论
docs/                 界面截图
tools/gui_preview.py  无窗口渲染界面截图
```

## MIMII 实验

数据：[MIMII](https://zenodo.org/records/3384388) 0 dB 子集（混有真实工厂背景噪声），风机、水泵、滑轨、阀门各 4 台，共 18019 段 10 s 录音，取第 1 通道。

主要结论（详细表格、配对检验和局限性见 [`results/README.md`](results/README.md)）：

| 任务 | 最好的方案 | 结果 |
| --- | --- | --- |
| 只用正常声音训练的异常检测（16 台设备） | 梅尔谱频带统计 + 马氏距离 | AUC 88.3%，检出率 64.3%，误报率 6.9% |
| 8 类监督识别（同一台设备） | 梅尔谱 + ResNet + BKA-LSSVM | 准确率 89.8%，平衡准确率 83.1% |

- 最简单的马氏距离比自编码器高 8.6 个百分点（16 台里赢 14 台，p = 0.0002）。
- 监督模型换到没见过的设备上误报率达到 46–57%，所以新设备应使用只录正常声音的异常检测。

复现步骤：

```bash
# 从 Zenodo 下载 MIMII 的 0_dB_*.zip 放到 mimii/ 文件夹
cd experiments
python mimii_extract.py --zip_dir ../mimii --out ../mimii_ch1 --snr 0_dB     # 只取第 1 通道
python mimii_banks.py --ch1_dir ../mimii_ch1 --out ../mimii_banks --workers 4  # 生成时频图库（CPU 密集，可中断续跑）
python mimii_anomaly.py --banks ../mimii_banks --device cuda --seeds 1-5       # 异常检测
python mimii_bench.py --banks ../mimii_banks --device cuda                     # 8 类识别
python mimii_summary.py results/mimii_bench.csv --out results/mimii_summary.md
python mimii_anomaly_summary.py results/mimii_anomaly.csv --out results/mimii_anomaly_summary.md
```

实验脚本中断后再运行同一条命令，会跳过已完成的组。

## 依赖、算法来源与数据集许可

见 [`THIRD_PARTY.md`](THIRD_PARTY.md)。使用 MIMII 数据时请注明来源。由 MIMII 生成的数据再公开时，须同样采用 CC BY-SA 4.0。

## 更新记录

见 [`CHANGELOG.md`](CHANGELOG.md)。

## 参与贡献

欢迎提交 Issue 和 Pull Request。提交代码前请先运行 `python -m kdsj selftest`，确认 0 项失败。

## 许可证

[MIT](LICENSE)
