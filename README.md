# 续衡引擎：C有界残差增强源码

本快照精确对应已冻结的07增强镜像输入。配套源码归档为 `项目源码_C增强.zip`（85,064字节，SHA-256 `001b0e008c4f37a8de81be988c3c66d9ae7e224f439a9107e6ea44abe52ccecf`）；镜像TAR为212,998,144字节，SHA-256 `27e1ebe3c946383264d6dd7d3b7fa952b9af89759d6e27a86ae869028b56b6fe`。

A保留03配对增益与0.3 Jensen–Shannon一致性训练；B保留阶段加权起跑与去重单遍续训；C继承平台父MLP、Adam及归一化，先普通MSE续训，再仅用本轮训练投影拟合220棵残差树，修正范围为减60至加12循环。残差数值存入原checkpoint.npz，预测只用NumPy。同轮RMSE、NASA及有足量样本的近失效高估P90共同决定C晋级。平台基座配置为官方基础模型Qwen/Qwen3.8-27B，通过宿主网关调用，未微调基座。

本仓库保持私有，只发布自主编排、适配、核验和C残差实现，以及针对授权官方基线的最小差异补丁。未发布官方SDK/基线原件、官方原模板、数据、权重、训练日志、真实网关回执或密钥。补丁不是第三方源码的开源授权。官方依赖须由有权参赛者从评测台下载区另行获取；完整比赛源码ZIP保存在授权赛事交付材料中。

## 精确重建

把四个官方原始归档置于 `downloads/`：

- cpu-a-guide-20261110-v1.zip
- cpu-b-rul-20261110-v1.zip
- cpu-c-guide-20261110-v1.zip
- contest-harness-sdk-1.0.4.tar.gz（SHA-256为7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af）

其余归档摘要、补丁前后摘要和45个冻结ZIP文件摘要在SOURCE_PROVENANCE.json。使用Python3.12：

```powershell
python -B tools/rebuild_from_official.py --downloads downloads --output ../trial3-c-rebuilt
```

输出目录须不存在。脚本读取经摘要验证的ZIP及SDK tar.gz，复制自主文件、应用精确补丁，逐字节摘要核对所有构建输入。仅在本地需要官方公开数据时加 `--with-public-data`；这些数据及父权重不会进入本仓库。

## 构建与本地验证

在重建目录运行：

```powershell
python -m pip install -r requirements-contest.txt
python -B -X utf8 tools/verify_contest_sdk.py --data-root data --rounds 2 --output artifacts/sdk-2-rounds
docker build --platform linux/amd64 -f Dockerfile.contest -t xuheng-harness:bounded-residual-c .
```

公开数据目录必须按contest_a/contest_b/contest_c及原包名组装；前述`--with-public-data`会完成该目录布局。本地网关替身不能提供官方分数。已冻结镜像在离线、2核、4GiB、只读根目录条件下完成三题各10轮及27个父链接核对，真实模型调用为0。C同一完整公开投影RMSE为47.536921，公开保留43台组RMSE为41.455748；公开数据已用于开发，不代表隐藏集泛化。

正式平台试跑状态以平台记录为准，本次源码准备没有发起试跑或模型调用。基础镜像标签可能随时间更新，源码重建一致不等于重新构建TAR永远逐字节相同。原ZIP中的contest_baselines/README.md保留了早期来源说明，当前实际修改以最小补丁、本文和SOURCE_PROVENANCE.json为准。
