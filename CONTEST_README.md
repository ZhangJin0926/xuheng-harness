# 续衡引擎企业赛运行源码

入口为 SDK 1.0.4 的 `/app/harness.py`。它按 A、B、C 三题使用平台指定的父检查点，由 `contest_submission.py` 组织续训、对照、选版和记录。部署依赖为 Linux/amd64、Python 3.12 和 NumPy 1.26.4。

## 用本地公开包复验

在源码根目录用 Python 3.12 创建独立环境并安装锁定依赖。公开包需解压到 `engine/data` 所用的目录结构，即三个 `contest_a`、`contest_b`、`contest_c` 子目录。源码 ZIP 可独立解压，并通过参数使用已保存的公开包。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-contest.txt
.\.venv\Scripts\python.exe -B -X utf8 tools/verify_contest_sdk.py --data-root 'C:\项目目录\engine\data' --rounds 10 --output '本地SDK复验'
```

本地脚本用替身宿主验新候选上传、续训链、选版和预测。正式平台模型调用、云端记录和隐藏测试使用竞赛入口。

需要检查公开训练与验证投影的特征分布变化时，可运行独立诊断工具。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 tools/analyze_contest_drift.py --data-root 'C:\项目目录\engine\data' --output '公开特征漂移诊断.json'
```

## 生成和复验容器

在项目根目录用 PowerShell 7.3 或更新版本运行下方脚本。脚本需要可用的 Docker Linux 引擎，构建时获取 Python 基础镜像和依赖，运行时按 2 CPU、4 GiB、只读根文件系统和无网络条件复验三题独立预测。通过后以 `docker save` 导出单个 Linux/amd64 未压缩镜像，重新加载并核对镜像 ID 和 SHA-256 文件摘要。

```powershell
.\engine\tools\check_contest_container.ps1 -Archive '.\下一阶段提交\02_企业赛交付版\02_Harness_linux-amd64.tar'
```

从源码 ZIP 解压运行时，脚本为 `tools/check_contest_container.ps1`，用 `-DataRoot` 指定三份公开包所在的 `engine/data` 目录，用 `-Archive` 选择新的 TAR 文件路径。

生成镜像后，从项目根目录在同一资源限制下复验容器训练。替身宿主从源码包启动，挂入三题公开数据和输出目录。

```powershell
.\engine\tools\check_contest_training_in_container.ps1 -Output '.\下一阶段提交\核验记录\容器SDK复验'
```

从源码 ZIP 解压运行时，给 `tools/check_contest_training_in_container.ps1` 提供原 ZIP 的 `-Archive`、公开包的 `-DataRoot` 和新的 `-Output`，默认每题 2 轮。

## 依赖来源

- [三题官方基线源码和哈希](contest_baselines/README.md)。正式运行的公开投影和父检查点由平台提供。
- [Harness SDK 1.0.4](vendor/contest-harness-sdk-1.0.4/HARNESS_SDK.md)，原始压缩包的 SHA-256 为 `7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af`。
- [Python 镜像](https://hub.docker.com/_/python) · [NumPy 1.26.4](https://pypi.org/project/numpy/1.26.4/)
