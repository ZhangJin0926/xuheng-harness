# 续衡引擎 enterprise-b-c-fused-recorded-atomic

本队的私有源码快照对应源包 项目源码_无A记录原子写入小修_发布用.zip，SHA-256 为 `ec551f34282b07be39165e7bdf7f06a8b14247ac06b068183bb27938e4316a3f`。对应镜像 Harness_无A记录原子写入小修_linux-amd64.tar，SHA-256 为 `a036991da0b58d0691a289551e1ea44d96cc95043e332f1976304cf3ec68d7d9`。

从赛事平台取得有权使用的 A、B、C 基线和 SDK 1.0.4 原始包，放入 downloads 目录。运行以下命令，重建脚本会逐文件验证输入和结果。

    python tools/rebuild_from_official.py --downloads downloads --output ../rebuilt

构建与运行说明见 CONTEST_README.md。实验表现及版本状态以赛事工作台的对应运行报告为准。
