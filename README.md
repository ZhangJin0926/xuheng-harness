# 续衡引擎 B-bounded-trial

本队的私有源码快照对应源包 项目源码_B证据型建议研究对照.zip，SHA-256 为 `1de84ed549501d95635ef62b73ddcfc85efc7b94e68787e7028e4408ca6409e5`。对应镜像 Harness_B证据型建议研究对照_linux-amd64.tar，SHA-256 为 `7adb41de9a1dc533e67e282a7dde8941013e5ae9096065eb4bc5c16d5812e49d`。

从赛事平台取得有权使用的 A、B、C 基线和 SDK 1.0.4 原始包，放入 downloads 目录。运行以下命令，重建脚本会逐文件验证输入和结果。

    python tools/rebuild_from_official.py --downloads downloads --output ../rebuilt

构建与运行说明见 CONTEST_README.md。实验表现及版本状态以赛事工作台的对应运行报告为准。
