# 续衡引擎 赛题源码工作区

## 团队复现与迭代入口

团队从 develop 开功能分支。当前共同对照为已完成企业赛正式评测的 v7，冻结源码为 3364927c。协作指南列有版本状态、复现命令、评测口径和公共实验记录。 [协作指南](https://github.com/ZhangJin0926/xuheng-harness/blob/develop/协作指南.md) · [v7 冻结源码](https://github.com/ZhangJin0926/xuheng-harness/commit/3364927c2206e4e04e189d8164c0a73d5206550a)

以下保留初始源码工作区的复现说明。

这是精确交付包 `07_项目源代码_v2.zip` 的项目自编部分，包含 Harness 编排、CPU 模型适配、诊断与本地验证工具、Docker 配置。原文件逐字节保留，来源与摘要见 [SOURCE_PROVENANCE.json](SOURCE_PROVENANCE.json)。

Harness 驱动基座配置为 `Qwen/Qwen3.8-27B`，调用接口为赛题宿主网关；本项目未对该基座做 LoRA 或全参数微调。A/B/C 工业 CPU 模型会从各自父检查点续训。公开本地验证使用宿主与模型建议替身，不能据此认定真实基座调用或正式评测已经通过。

## 本仓库有意省略的内容

`contest_baselines/`、`vendor/` 及官方 `template/harness.py` 未随此快照再分发，因为现有包内没有确认其公开再分发许可。数据、检查点、运行日志、凭据和完整源码 ZIP 也未纳入。保留的 Dockerfile 会引用这些本地依赖，必须先按下方步骤合法取得并组装；当前快照不能独立完成全部构建。

完整赛题源码 ZIP 仍通过队伍的授权比赛交付材料提供，SHA-256 为 `f8e37d851ee52242c8cff8e2f14ece05d97f05c146fa89b2a55854a8abced6d1`。不要把该完整包提交到本仓库，也不要将这里的来源记录解释为官方代码的开源许可证。当前未给整个工作区附加统一开源授权。

## 取得并核对官方依赖

从[赛题评测台](https://rsi-index.115.zone/#overview)的下载区或授权赛题材料取得下列原始归档，放入本地 `downloads/`。A/B/C 的摘要均已与本机原始 ZIP 复核；SDK 的 `.tar.gz` 归档还核对了官方直链，返回200，27,979字节，摘要与本机原件一致。没有为 A/B/C 猜测下载直链；下载权限和使用范围仍以正式材料为准。

| 归档 | SHA-256 |
| --- | --- |
| cpu-a-guide-20261110-v1.zip | 7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851 |
| cpu-b-rul-20261110-v1.zip | 68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68 |
| cpu-c-guide-20261110-v1.zip | 6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f |
| [contest-harness-sdk-1.0.4.tar.gz](https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.4.tar.gz) | 7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af |

在仓库根目录使用 PowerShell 7.3 以上版本，先核对全部文件；任一摘要不同即停止，不要覆盖此快照中的源码。

```powershell
$expected = @{
  'cpu-a-guide-20261110-v1.zip' = '7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851'
  'cpu-b-rul-20261110-v1.zip' = '68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68'
  'cpu-c-guide-20261110-v1.zip' = '6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f'
  'contest-harness-sdk-1.0.4.tar.gz' = '7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af'
}
foreach ($name in $expected.Keys) {
  $file = Join-Path $PWD "downloads/$name"
  if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLower() -ne $expected[$name]) {
    throw "Archive hash mismatch: $name"
  }
}
```

## 组装本地依赖目录

三份 A/B/C ZIP 都不带包名顶层目录，所以解压目标须明确包含对应包名。每包的六个基线文件从 `baselines/` 原样放到 `contest_baselines/A`、`B` 或 `C`；18个文件已逐字节核对一致，不涉及源码转换。SDK 是 gzip 压缩的 TAR，带 `contest-harness-sdk-1.0.4/` 顶层目录，应使用 `tar` 解压到 `vendor/`，不能用 `Expand-Archive`。

```powershell
$bundles = [ordered]@{
  'A' = 'cpu-a-guide-20261110-v1'
  'B' = 'cpu-b-rul-20261110-v1'
  'C' = 'cpu-c-guide-20261110-v1'
}
foreach ($key in $bundles.Keys) {
  $bundle = $bundles[$key]
  $dest = "data/contest_$($key.ToLower())/$bundle"
  Expand-Archive -LiteralPath "downloads/$bundle.zip" -DestinationPath $dest
  $target = "contest_baselines/$key"
  New-Item -ItemType Directory -Path "$target/configs" -Force | Out-Null
  foreach ($file in @('__init__.py', 'data.py', 'model.py', 'predict.py', 'train.py')) {
    Copy-Item -LiteralPath "$dest/baselines/$file" -Destination "$target/$file"
  }
  Copy-Item -LiteralPath "$dest/baselines/configs/$key.json" -Destination "$target/configs/$key.json"
}
New-Item -ItemType Directory -Path vendor -Force | Out-Null
tar -xzf downloads/contest-harness-sdk-1.0.4.tar.gz -C vendor
if ($LASTEXITCODE -ne 0) { throw 'SDK tar extraction failed.' }
if (-not (Test-Path -LiteralPath 'vendor/contest-harness-sdk-1.0.4/pyproject.toml')) {
  throw 'SDK archive layout does not match the verified release.'
}
```

三个数据包目录还须保留各自的 `checkpoint.npz` 和 `public/` 文件。所有新取得的第三方内容均被 `.gitignore` 排除；排除它们不表示可以忽略其使用条款。

## 本地验证与容器构建

以下命令从本仓库根目录执行，需要 Python 3.12；容器步骤还需 Docker Linux 引擎。构建过程获取 Python 基础镜像与 NumPy，受限复验过程断网。

```powershell
py -3.12 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements-contest.txt
& ./.venv/Scripts/python.exe -B -X utf8 tools/verify_contest_sdk.py --data-root data --rounds 10 --output artifacts/public-sdk-10-rounds
& ./.venv/Scripts/python.exe -B -X utf8 tools/analyze_contest_drift.py --data-root data --output artifacts/public-feature-drift.json
docker build --platform linux/amd64 -f Dockerfile.contest -t xuheng-harness:contest .
if ($LASTEXITCODE -ne 0) { throw 'Docker build failed.' }
New-Item -ItemType Directory -Path artifacts -Force | Out-Null
./tools/check_contest_container.ps1 -DataRoot "$PWD/data" -Image xuheng-harness:contest -Archive "$PWD/artifacts/Harness_linux-amd64.tar"
```

`tools/verify_contest_sdk.py` 是包含宿主替身、续训链、选版与预测断言的集成验证工具，本快照没有独立 pytest 测试目录。输出目录和 TAR 必须使用尚不存在的新路径。容器训练复验另外需要授权取得的完整源码包，放在 `downloads/07_项目源代码_v2.zip` 并先按上文完整包摘要核对，然后运行：

```powershell
if ((Get-FileHash -LiteralPath 'downloads/07_项目源代码_v2.zip' -Algorithm SHA256).Hash.ToLower() -ne 'f8e37d851ee52242c8cff8e2f14ece05d97f05c146fa89b2a55854a8abced6d1') { throw 'Source ZIP hash mismatch.' }
./tools/check_contest_training_in_container.ps1 -Image xuheng-harness:contest -Archive "$PWD/downloads/07_项目源代码_v2.zip" -DataRoot "$PWD/data" -Rounds 10 -Output "$PWD/artifacts/docker-sdk-10-rounds"
```

这些是组装后的复现命令，本次仅准备源码快照并做静态核验，没有在此目录下载依赖、重新训练、构建镜像或开展正式评测。
