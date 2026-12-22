# 登记 hustb：HUST 轴承数据封存（CNN 优化方向的下一次确认数据）

写定：2026-12-22，用户同意"现在就封存 HUST 轴承"之后。写定时只读过官方说明文档和文件清单；27 个文件已下载并计算 sha256（`raw_manifest.json`），**振动数值未解析**。

- 来源：[HUSTbearing](https://github.com/CHAOZHAO-1/HUSTbearing-dataset)（Zhao 等，RESS 2024），Google Drive `1UMOvyfstYJRyR0rPw0OfH-tIjJg2_0aN`；25.6 kHz，三轴振动 X / Y / Z，每文件 1 次采集约 10.2 s；第 2 列（转速）按官方说明忽略。
- 类别 9：H 正常；I / O / B / C（严重：内圈、外圈、滚动体、内外圈复合）；0.5X_I / O / B / C（中度）。
- 域：**源域 40 Hz；目标 20 Hz、70 Hz**（只下载这 3 个转速）。
- 划分 6 个（已知 = 正常 + 第 i 个故障，未知 3 个，`default_rng([20261224, i])`），见 `splits_hustb.json`。
- 窗口、记录、特征、确认方法与判定：在 CNN 方向的方法冻结后另立登记（窗口 / 特征规则预计沿用 hust-v1，3 通道）。在那之前不解析任何振动数据。
