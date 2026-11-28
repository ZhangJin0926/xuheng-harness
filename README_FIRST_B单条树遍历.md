# B单条树遍历工程对照：先读本文件

本目录沿用已发布v7的完整源码布局和原授权SDK，新增B的单条树遍历实现。
生产运行代码只变动两文件：B/bounded_forest.py附加兼容包/独立脚本模式的包装入口；
B/native_single.py为新包装器。A、C、训练配方、检查点格式、特征、限幅、模型建议、
风险门、记录/SDK与路径验证不变。所有新增构建/清单/说明均不参与推理。

这不是新模型：B适配后的31维单行输入，复用父镜像已经存在的C通用树遍历库。
六组森林数组每次验证形状、dtype、连续性、对齐和长度，数值核仍检查节点/特征/深度。
批输入、不支持布局、缺库或数值核返回错误时继续原NumPy路径，原来会报错的输入仍保留
NumPy错误语义。树顺序和逐树求和次序不变。无新增依赖、so、数据或权重。

来源：父私库commit 3364927c2206e4e04e189d8164c0a73d5206550a；
父完整源码ZIP SHA256 abbcdbc67b7a339c245d39d0d17da83f2b82c37378563be43d127a7ec8dedbf6。
V7_ORIGINAL_SOURCE_MANIFEST.json仅为历史输入快照；当前全文件验证以SOURCE_MANIFEST.json为准。
ORIGIN_B_SINGLE.json给出输入/输出和两文件差分。此研究尚无新Git commit。

## 使用已验运输件

加载随交付的linux-amd64.tar后，镜像ID应为：
sha256:13a0135ae9951b701e589658046486f0e554d56b6eee4549ad47ee821447c659。
镜像默认harness.py describe；其他入口继续原SDK要求。本包不会自动提交或调用模型。

## 从完整源码重建

实际已安装验收的overlay构建入口是Dockerfile.b-single-native。
要求先具备父v7镜像及其固定tag，必须先核对父ID：

    docker image inspect xuheng-harness:a-paired-b-bounded-c-native-research-20261128 --format "{{.Id}}"

应为sha256:23bf6446348c19d9f387a89604dee2791f2c463ee3b6a07f06e9b1592ceb7db2。之后：

    docker build --network none --pull=false --platform linux/amd64 -f Dockerfile.b-single-native -t xuheng-harness:b-single-tree-native-transport-20261128 .

该构建只COPY两份B源码，专用dockerignore禁止把数据/日志等带入上下文。
镜像加载可还原相同ID；重新构建的层元数据可能因构建器版本而改变，须重核运行文件及预测。

没有v7父镜像时，本包也提供完整代码/授权SDK与Dockerfile.b-single-native-full，
可由原Python基础镜像和原工具链编译C/tree_predict.c后建立完整运行时，无需任何权重或数据：

    docker build --platform linux/amd64 -f Dockerfile.b-single-native-full -t xuheng-harness:b-single-tree-native-rebuilt .

该完整构建要求已有原GCC工具链镜像，或先按Dockerfile.kernel-builder准备它；还要求具备
requirements-contest.txt及原swanlab==0.10.5依赖缓存/授权安装来源。源码不携带这些二进制。
这条完整重建配方本次未新执行；本次只实际执行并验收了固定v7父的两文件overlay。
不同基础镜像/编译器/依赖元数据可能改变镜像或C库字节，不能仅凭源码声称相同ID或速度。

## 证据范围

最终镜像真实安装态B各10轮，在同一证据建议替身下，与v7已存B10的30组父/候选/选中
完整预测逐字节相同，检查点SHA、训练步数、风险、选模、状态及响应相同；第2轮建森林、
3–10轮继承且保父。本次没有重跑A/C，也没有新的完整ABC30或真实Qwen/平台调用。
继承的README与research_tests包含原版本历史30轮记录，不能当作本工程版本新跑30轮。

同检查点1679条公开输入，最终源码在真实完整SDK预测入口无profiler六对AB/BA，墙钟与CPU
均6/6提速，配对中位约17.41%，响应逐字节相同。另一次早期同数值函数测量约14.52%，
两次原记录独立留存。安全、无树、切模型、批量与缺库回退检查通过。
它只作工程资源对照，正式资源收益未知，不声称提高预测质量、最差阶段或正式评分。
本包不含上述公开数据、检查点、预测数组、日志、凭据、主机绝对路径或编译so。
