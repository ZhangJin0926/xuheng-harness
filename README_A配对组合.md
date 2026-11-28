# A 当轮配对复核、B 有界森林与 C 数值核

本源码包以第 3 场冻结源码 `7e45992c8fd38823afc025e6c47699c919990cf2` 为基座。只覆盖 A 复核器、A 训练及推理入口和必要的 Harness 接线。B、C、官方 SDK 及参考运行源码沿用基座。A 在当轮训练数据上拟合复核器，并在同轮合法验证中比较同一分类主干的原始与复核输出。实际选版以对应评测回执为准。

## 相同父镜像上的构建

先通过队伍授权渠道载入第 3 场 Linux/amd64 父镜像。父镜像 TAR 的 SHA-256 为 `acdb6c629830608e1354b750243697fe3cb43d9acf28f91faf1ef4b5b0bc811d`。在源码 ZIP 解压根目录运行以下 PowerShell 命令。

```powershell
$parent = 'xuheng-harness:b-bounded-c-native-research-20261128'
$expected = 'sha256:c73cdabc1641793a49a84b090466137132c00cfcbe51073405676f05a561f5c5'
$identity = docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' $parent
if ($LASTEXITCODE -ne 0 -or $identity -ne "$expected linux/amd64") {
    throw 'The frozen Linux/amd64 parent image is missing or has a different ID.'
}
docker build --platform linux/amd64 --network none --pull=false --provenance=false --sbom=false -f Dockerfile.a-paired-combined -t xuheng-harness:a-paired-b-bounded-c-native-research-20261128 .
```

父镜像的独立构建输入仍在本包。详见 [组合基座构建和对照说明](README_组合研究对照.md)，包括 C 的 `contest_baselines/C/tree_predict.c` 源码、`Dockerfile.kernel-builder` 和原组合配方。准备原文指定的授权父层和编译工具链后，可以从解压目录重建数值核。比赛对照使用上方已核验的父镜像身份。

## 源码范围与核验

`SOURCE_MANIFEST.json` 登记源码基座、叠层成员和逐文件 SHA-256。包内仅包含源码、Docker 构建配方、说明和原组合基座的复验程序。训练、验证数据和起点检查点从赛事授权渠道另行取得。A 复核器的数值权重在运行时用当前轮训练投影生成。C 共享库由 Docker 构建从 C 源文件编译。
