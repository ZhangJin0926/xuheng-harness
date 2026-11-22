# 续衡引擎：第二次试跑03组合源码

本分支固定对应2026-11-22第二次平台试跑准备版本。A首选为 `common_gain_js030`（内部recipe13），B为寿命阶段均衡两epoch，C为近失效加权一epoch；之后在相同公开投影上按已保存策略续训。A保留原始128维预测输入；训练为共同增益两视图交叉熵加0.3 Jensen–Shannon一致性项。基座通过官方宿主网关调用，工业模型从各自父检查点继续Adam训练。

仓库仍为私有。这里只发布自主编排、适配与核验工具，以及六个针对官方基线的最小差异补丁。官方SDK/基线全量、数据、权重、训练日志、真实模型回执和密钥均未提交；补丁不代表对第三方源码作出开源授权。官方依赖须从赛题评测台下载区或队伍已获授权的材料另行取得，使用范围以正式材料为准。

## 精确重建

将四个原始归档放在本地 `downloads/`：`cpu-a-guide-20261110-v1.zip`、`cpu-b-rul-20261110-v1.zip`、`cpu-c-guide-20261110-v1.zip`、`contest-harness-sdk-1.0.4.tar.gz`。归档SHA-256、补丁前后SHA-256及每个构建输入的SHA-256均在 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)。

```powershell
python -B tools/rebuild_from_official.py --downloads downloads --output ../trial2-rebuilt --with-public-data
```

输出目录必须不存在。脚本先核对全部官方归档及仓库发布文件，再读取官方归档中的指定文件、应用精确补丁，并逐文件核对当前试跑源代码。`--with-public-data`仅在本地复制获准公开训练、验证与父检查点以便验证；不加入仓库。省略该选项仍可完整重建容器源码。

## 本地复验和构建

在重建目录使用Python3.12及NumPy1.26.4。以下本地验证使用模型建议替身，平台和付费模型调用均为0，不能当作正式成绩。

```powershell
python -m pip install -r requirements-contest.txt
python -B -X utf8 tools/verify_contest_sdk.py --data-root data --rounds 2 --output artifacts/sdk-2-rounds
docker build --platform linux/amd64 -f Dockerfile.contest -t xuheng-harness:trial2-03 .
```

实际镜像验收应设置 `VERIFY_INSTALLED_HARNESS=1`，把本文件树的 `tools/verify_contest_sdk.py` 只读挂到 `/audit`、三份授权公开包只读挂到 `/public-data`，并以 `python3 -B -X utf8 /audit/verify_contest_sdk.py --data-root /public-data --rounds 2 --output /result` 启动；建议断网、2CPU、4GiB、只读根目录及可写 `/tmp`。此模式运行镜像内 `/app/harness.py`，检查实际训练、候选上传、本地模型回执、state、晋级/保父及父链。

构建使用 `python:3.12-slim-bookworm` 标签和锁定NumPy；基础镜像标签可能更新，所以源码逐字节可核验不意味着容器镜像字节永远相同。正式交付镜像另以不可变镜像ID/归档摘要记录。

## 证据界限

A03公开验证Macro-F1为0.7279380753，乙醛仍为0/109；B公开验证RMSE为654.795980，近失效高估P90为524.852843。公开验证已被反复用于探索，这些数字不证明隐藏集泛化或真实平台调用成功。源码发布不包含任何平台运行日志；第二次平台试跑状态以平台记录为准。
