# 续衡引擎完整纯源码

本包从 B 单条树遍历源码快照与九个冻结变更文件合成。A 使用当轮训练的四档 RBF 复核，B 增加当轮几何一致混合，C 沿用 v7。授权赛事 SDK 1.0.4 的源码和原始声明均保留。

固定交付镜像为 linux/amd64，Docker 镜像 ID `sha256:0a2d4be89e399c81b82382a6db7f1a14ba288da9c45cf956ad2f037be7467e34`。对应 TAR 的 SHA-256 为 `8c064811ece439295e849887f438ee075a7a39b88f5cbb8d87c42416fa130068`。要使用已完成验收的精确镜像，核对 TAR 摘要后运行 `docker load -i harness-abc-a-rbf-b-geometric-c-v7-linux-amd64.tar`。

## 使用已冻结底座重建

从授权交付材料取得 B 单条树遍历底座 TAR `b-single-tree-native-linux-amd64.tar`，校验 SHA-256 `7cf9dc37397f012aa93c673be8c0a5b017e855e2213ab2e6c576a7675d7988c6`，加载后确认标签 `xuheng-harness:b-single-tree-native-transport-20261128` 指向 `sha256:13a0135ae9951b701e589658046486f0e554d56b6eee4549ad47ee821447c659`。在解压的源码根目录运行：

```powershell
docker image inspect xuheng-harness:b-single-tree-native-transport-20261128 --format '{{.Id}}'
docker buildx build --platform linux/amd64 --network none --pull=false --load -f Dockerfile.final-overlay -t xuheng-harness:abc-final-rebuilt .
docker run --rm --network none --read-only xuheng-harness:abc-final-rebuilt describe
```

## 从完整源码重建

`Dockerfile.final-full` 编译 C 通用数值核、安装打包内的 SDK，并从此包的完整 A/B/C 源码组装正常入口。需要 Linux/amd64 构建器、Python 基础镜像和 Python 依赖下载或缓存。准备 GCC 的工具链镜像可复用本队已固定的缓存，也可用包内 `Dockerfile.kernel-builder` 构建。

```powershell
docker buildx build --platform linux/amd64 --load -f Dockerfile.kernel-builder -t xuheng-harness:c-kernel-builder-local-20261128 .
docker buildx build --platform linux/amd64 --load -f Dockerfile.final-full -t xuheng-harness:abc-final-from-source .
docker run --rm --network none --read-only xuheng-harness:abc-final-from-source describe
```

源码重建后应使用新镜像运行正式 SDK 入口并复验 A/B/C 各十轮。重建器、构建元数据和依赖解析条件会影响镜像摘要。需要精确冻结镜像时使用经摘要核验的 TAR。冻结源文件与镜像内运行文件的摘要见 `SOURCE_MANIFEST.json`。数据、权重和运行预测保留在授权渠道。
