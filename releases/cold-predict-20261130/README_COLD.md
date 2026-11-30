# B/C 标准库预测加速完整源码

本快照对应新试运行候选镜像 `sha256:501e867120cbfdd44f9d008b7d4da2014105e4652278c82f56b2be8f63cb89f5`，平台为 Linux/amd64。

源码基底是提交 `55e1b0eee88ad9276880c5eaeb289135b6420657` 的完整纯源码包，SHA-256 为 `6cc3fbc0824cfa312556f0cb9ed5eeae95f9bb20adf99a0c4dc6a881df19f51f`。该包全部 158 个文件按原字节保留，另加八个运行文件及本候选的重建文件和清单。原 `SOURCE_MANIFEST.json`、`README_FINAL.md` 和原构建文件记录父版本。本候选使用 `SOURCE_COLD_MANIFEST.json` 和本页。

官方 Harness 通过 `CONTEST_SUBMISSION=cold_submission` 加载薄入口。训练与 A 预测委托父版本原实现。B/C 支持的检查点通过标准库读取并预测，已知额外模型扩展回到原实现。C 继续使用原通用 `forest.so` 数值核。检查点、数据和密钥由赛事宿主提供。

## 使用父镜像构建

先加载 55e1b 对应的父 TAR，核对父标签指向 `sha256:0a2d4be89e399c81b82382a6db7f1a14ba288da9c45cf956ad2f037be7467e34`，再运行构建命令。

```powershell
docker image inspect xuheng-harness:abc-a-rbf-b-geometric-c-v7-20261130 --format '{{.Id}}'
docker buildx build --platform linux/amd64 --network none --pull=false --load -f Dockerfile.cold-overlay -t xuheng-harness:cold-predict-rebuilt .
docker run --rm --network none --read-only xuheng-harness:cold-predict-rebuilt describe
```

## 从完整源码构建

`Dockerfile.cold-full` 包含原依赖、官方 SDK 和 C 内核编译步骤。构建器需要 GCC 工具链和依赖下载或缓存。工具链可通过原包的 `Dockerfile.kernel-builder` 准备，也可显式指定 `KERNEL_BUILDER` 参数。

```powershell
docker buildx build --platform linux/amd64 --load -f Dockerfile.kernel-builder -t xuheng-harness:c-kernel-builder-local-20261128 .
docker buildx build --platform linux/amd64 --load -f Dockerfile.cold-full -t xuheng-harness:cold-predict-from-source .
docker run --rm --network none --read-only xuheng-harness:cold-predict-from-source describe
```

最终运行态覆盖清单记录源码与已冻结镜像的逐文件对应。源码重建应重新核验正常 SDK 入口和预测。交付 TAR 提供固定镜像字节，TAR SHA-256 为 `36e4ff30e7732c6cbbd2d56e123fb8c16e2a42a0115ee962918a8851c8298338`。正常 SDK 三题十轮的结果由独立完成回执关联。资源分依赖整场实际成本和同批排名，原条件总估分区间为 21.771–24.300。
