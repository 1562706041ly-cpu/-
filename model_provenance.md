# 模型与表示的来源

## 1. N7-CAL2 D10 与 N8 各阶段
用户在本地对三个目录运行 Get-FileHash（12 行），以下为用户回报的前 12 位（完整值未提供）：

| 设备（单元） | SHA256 前 12 位 | 文件大小（字节） |
|---|---|---|
| 离心泵 100to50_C2_folda | 00A31E566171 | 86513 |
| 电机 2000to3000_R5 | 9046E37B0600 | 72370 |
| 齿轮箱 M g3000to1000_G5 | 96D300CE7ECE | 91335 |
| HUST h40to70_T5 | 61FE12D2B2B3 | 77683 |

| 目录 | 是否哈希 | 结论 |
|---|---|---|
| n7cal2_results_fix2 | 是 | 原始 D10 |
| n8c1b/20261230_003159/models | 是 | 与 N7 D10 一致 |
| n8c1c2_fix4/models | 是 | 与 N7 D10 一致 |
| n8c1c0、n8c1c0_fix1、n8c1c1、n8c1c2～fix3 的 models | **否** | 只知道文件大小相同，不能断言一致 |

补查命令（整行复制）：

    Get-ChildItem "D:/ab/n8c1c0/models/*.pt","D:/ab/n8c1c0_fix1/models/*.pt","D:/ab/n8c1c1/models/*.pt" | Get-FileHash -Algorithm SHA256 | Format-List Hash,Path

## 2. X+U（D0R 使用的表示）
- 来源：r2u 实验（登记 register-r2u-freeze，d7d0ce9），臂 XU，λ = 30，每轮 1000 步，在用户 RTX 2060 上训练；144 个结果 json 的 lam / steps / arm 一致。
- 训练用到目标适配域的无标签窗口和 v2 伪标签，不用目标真实标签。
- 每份含 Zs（有源域全部窗口）、Za（T_adapt）、Ze（T_eval），64 维。
- 144 份的完整 SHA256：manifest_d0_cnn.json（运行 D0R 前冻结，原提交 b201753）。
- 用户本地：D:\ab\r2u\results\*_XU.npz，清单 144 个。抽查 12 个文件大小与 D0R 所用副本一致；本地文件的 SHA256 尚未与清单逐个比对。
- 行顺序核对（D0R 运行后补做）：144 份的源域 / T_adapt / T_eval 行数与 N1 一致；文件内的 ye 与 N1 的 T_eval 标签序列逐位一致；Ua 与数据包中 v2 拒识窗口序号一致。数据包 sha256 与 r2u 冻结记录的 data_sha256_r1.json 一致。Zs、Za 的顺序由两边代码使用同一数据包索引保证，文件本身没有可直接比对的键。
- X+U 是已有的深度相关表示，不是 N8 编码器。r2u 当时发现 U 约束削弱了 X 的表示。
