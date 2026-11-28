# 续衡引擎 enterprise-c-half-center-protected

本队的私有源码快照对应源包 项目源码_C工况参考与近端保护.zip，SHA-256 为 `61aa30261077332fa2dc7bb2007c1449fa76004952027aaf2093217325a56efe`。对应镜像 Harness_C工况参考与近端保护_linux-amd64.tar，SHA-256 为 `ec7f7e50d1f2706b8d0a9985972b7cf336679554b45df8146101c2c37e775cf1`。

从赛事平台取得有权使用的 A、B、C 基线和 SDK 1.0.4 原始包，放入 downloads 目录。运行以下命令，重建脚本会逐文件验证输入和结果。

    python tools/rebuild_from_official.py --downloads downloads --output ../rebuilt

构建与运行说明见 CONTEST_README.md。实验表现及版本状态以赛事工作台的对应运行报告为准。
