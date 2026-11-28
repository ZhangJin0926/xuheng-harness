# 续衡引擎 enterprise-abc-paired-fused-recorded-atomic

本队的私有源码快照对应源包 项目源码_A配对B有界C融合_记录加固.zip，SHA-256 为 `41c8dd5008f61093d953c639cc4e56cc09e73adcbb2e39cecc46c0356ef4ec70`。对应镜像 Harness_A配对B有界C融合_记录加固_linux-amd64.tar，SHA-256 为 `a71539d8c4e7815db1c3c899b9bfb7e5bb8cffcc8b9cab25e906ba11d1cc9c2c`。

从赛事平台取得有权使用的 A、B、C 基线和 SDK 1.0.4 原始包，放入 downloads 目录。运行以下命令，重建脚本会逐文件验证输入和结果。

    python tools/rebuild_from_official.py --downloads downloads --output ../rebuilt

构建与运行说明见 CONTEST_README.md。实验表现及版本状态以赛事工作台的对应运行报告为准。
