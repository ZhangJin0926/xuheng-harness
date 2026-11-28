# 续衡引擎 enterprise-b-native-single

本队的私有源码快照对应源包 source.zip，SHA-256 为 `8e1b84f93a5ac579d93e8f20b30b2359eb4d47f2cf3cb76407dc624739a981a9`。对应镜像 b-single-tree-native-linux-amd64.tar，SHA-256 为 `7cf9dc37397f012aa93c673be8c0a5b017e855e2213ab2e6c576a7675d7988c6`。

从赛事平台取得有权使用的 A、B、C 基线和 SDK 1.0.4 原始包，放入 downloads 目录。运行以下命令，重建脚本会逐文件验证输入和结果。

    python tools/rebuild_from_official.py --downloads downloads --output ../rebuilt

构建与运行说明见 CONTEST_README.md。实验表现及版本状态以赛事工作台的对应运行报告为准。
