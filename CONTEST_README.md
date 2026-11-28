# 续衡引擎 A/B 验证复用与 C 残差树计算候选

入口为 SDK 1.0.4 的 `/app/harness.py`。它按 A、B、C 三题使用平台指定的父检查点，由 `contest_submission.py` 组织续训、对照、选版和记录。部署依赖为 Linux/amd64、Python 3.12 和 NumPy 1.26.4。

本版复用检查点已经声明的字段路径，A 和 C 的标准数组输入可按长度校验后直接读取。复杂输入仍走通用校验。C 树残差按原顺序累计，单条预测使用一维树节点索引，批量预测就地累加以减少临时内存。

本版基于 R76。A、B 各只解析一次公开验证输入。风险判断复用训练时的父预测，以及保存并重载候选后算出的最终预测。A/B/C 都核对训练前后的公开投影摘要。风险统计、独立 SDK 预测入口、模型和默认单线程保持原样。

C 续训也复用同一字段读取器。训练文件首行按通用规则读取以确定字段路径，后续标准数组按已确认路径校验。验证文件从训练得到的字段路径开始读取。两份文件各自保留原始摘要、样本顺序、记录唯一性和标签校验。

每轮调用 Qwen3.8-27B 审阅公开验证指标和近期历史。程序先用精确数值比较生成 `current_metric_improved`，模型最多输出 64 Token，只需回复 `selection`。原有晋级条件继续检查同轮主指标与风险，未正常结束或无法解析的回复会保父。A 沿用 03 的配对增益扰动与预测一致性。B 保留阶段加权起跑和按父模型与数据摘要去重的单遍续训。

C 每轮从平台父检查点继承权重、Adam 状态与缩放，再按普通均方误差续训一遍。新公开投影的起跑配方使用学习率 0.001，随后只用该轮训练投影拟合残差树。残差是实际寿命与原网络预测的差。按公开输入中的运行设置计算训练中位数，给残差树补充按工况居中的特征。每条预测的修正值上限为增 12 循环或减 60 循环。后续候选可以沿用父检查点中已拟合的修正并继续更新网络，所有候选由平台在当轮公开验证投影上实测。

残差树变成数值节点后存进原 `checkpoint.npz` 的 JSON 元数据，预测只需要 NumPy。scikit-learn 1.7.2 及锁定依赖用于离线环境中的 CPU 训练。C 复用同一轮已计算的父模型预测和落盘后重新加载的候选模型预测来核对风险。C 晋级要求权威 NASA 评分可比较且不升，近失效高估 P90 有足量样本时也不得升高。近失效指 B 真实剩余寿命不超过 120 分钟，或 C 不超过 30 循环。

## 用本地公开包复验

在源码根目录用 Python 3.12 创建独立环境并安装锁定依赖。公开包需解压到 `engine/data` 所用的目录结构，即三个 `contest_a`、`contest_b`、`contest_c` 子目录。源码 ZIP 可独立解压，并通过参数使用已保存的公开包。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-contest.txt
.\.venv\Scripts\python.exe -B -X utf8 tools/verify_contest_sdk.py --data-root 'C:\项目目录\engine\data' --rounds 10 --output '本地SDK复验'
```

本地脚本用替身宿主验新候选上传、续训链、选版和预测。正式平台模型调用、云端记录和隐藏测试使用竞赛入口。

设置 `XUHENG_INCLUDE_STRATEGY_HINT=1` 可启用分题检索评审提示。目录只有综述提示和来源链接，运行期间由 Harness 读取本地文件。配对试验未观察到更好的选版结果，默认关闭以保留短输入。选版以当轮公开评估和程序风险条件为准，风险样本不足时保留父模型。

镜像包含 SwanLab 0.10.5。设置 `XUHENG_SWANLAB_DIR` 为可写挂载目录时，每轮选版后记录验证指标、训练耗时、产物大小、Token 用量和晋级结果。此入口以离线模式运行，正常评测无需该环境变量。可用 SwanLab 的离线同步入口将完成的记录发布到已授权的实验项目。

需要检查公开训练与验证投影的特征分布变化时，可运行独立诊断工具。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 tools/analyze_contest_drift.py --data-root 'C:\项目目录\engine\data' --output '公开特征漂移诊断.json'
```

## 生成和复验容器

在项目根目录用 PowerShell 7.3 或更新版本运行下方脚本。脚本需要可用的 Docker Linux 引擎，构建时获取 Python 基础镜像和依赖，运行时按 2 CPU、4 GiB、只读根文件系统和无网络条件复验三题独立预测。通过后以 `docker save` 导出单个 Linux/amd64 未压缩镜像，重新加载并核对镜像 ID 和 SHA-256 文件摘要。

```powershell
.\tools\check_contest_container.ps1 -Image xuheng-harness:ab-reuse-c-native-20261128 -DataRoot 'C:\公开数据目录' -Archive '.\Harness_AB复用_C树推理_linux-amd64.tar'
```

用 `-DataRoot` 指定三份官方公开包所在的目录，用 `-Archive` 选择新的 TAR 文件路径。已加载同版本镜像时，可用 `-SkipBuild` 直接检查独立预测、导出和回载。

若本地已载入 A/B 验证复用父镜像，可使用增量构建。先核对父镜像 xuheng-harness:ab-validation-reuse-20261128 的清单为 `sha256:30618765a774fd0b8975ffed7996b18e2115d7c7fccddb63b4ff043529cab114`，再在解压得到的源码目录运行下列命令。构建阶段需要取得 Debian 编译工具或复用已有缓存。

```powershell
docker build --platform linux/amd64 --pull=false --provenance=false --sbom=false -f Dockerfile.native-overlay -t xuheng-harness:ab-reuse-c-native-20261128 .
```

生成镜像后，从项目根目录在同一资源限制下复验容器训练。替身宿主从源码包启动，挂入三题公开数据和输出目录。

```powershell
.\tools\check_contest_training_in_container.ps1 -Image xuheng-harness:ab-reuse-c-native-20261128 -Archive 'C:\交付目录\项目源码_AB复用_C树推理.zip' -DataRoot 'C:\公开数据目录' -Rounds 10 -Output '.\容器SDK复验'
```

从源码 ZIP 解压运行时，给 `tools/check_contest_training_in_container.ps1` 提供原 ZIP 的 `-Archive`、公开包的 `-DataRoot` 和新的 `-Output`，默认每题 2 轮。

## 依赖来源

- [三题官方基线源码和哈希](contest_baselines/README.md)。正式运行的公开投影和父检查点由平台提供。
- [Harness SDK 1.0.4](vendor/contest-harness-sdk-1.0.4/HARNESS_SDK.md)，原始压缩包的 SHA-256 为 `7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af`。
- [Python 镜像](https://hub.docker.com/_/python) · [NumPy 1.26.4](https://pypi.org/project/numpy/1.26.4/)
- [SwanLab 0.10.5（Apache-2.0）](https://pypi.org/project/swanlab/0.10.5/)

## C 残差树计算实现

从 Dockerfile.contest 构建时会编译随附的单线程数值函数，保持分裂规则、求和顺序和限幅。源包在没有对应共享库的 Python 环境中默认使用原有 NumPy 实现。预测入口和模型参数保持兼容。Dockerfile.native-overlay 可从已验收的 A/B 验证复用镜像生成同功能镜像。
