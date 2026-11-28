# 续衡引擎 trial-ab-c-kernel

本队的私有源码快照对应源包 项目源码_AB复用_C树推理.zip，SHA-256 为 `e64c0143fd0772690b235bd66f62700d8f695ebe10c6a4bf8e1212951d6105fd`。对应镜像 Harness_AB复用_C树推理_linux-amd64.tar，SHA-256 为 `d2055f66374f9e136b57a02530cc0f53deca2e018867a271c7b0ff9d35fb6bb7`。

从赛事平台取得有权使用的 A、B、C 基线和 SDK 1.0.4 原始包，放入 downloads 目录。运行以下命令，重建脚本会逐文件验证输入和结果。

    python tools/rebuild_from_official.py --downloads downloads --output ../rebuilt

构建与运行说明见 CONTEST_README.md。实验表现及版本状态以赛事工作台的对应运行报告为准。
