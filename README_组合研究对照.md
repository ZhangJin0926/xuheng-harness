# B有界研究候选与C等价数值核组合（备选）

本包继承实际B研究候选，仅将C树残差求值切换为已验证的单线程C核。
不是新增C模型或训练配方，不改生产门、SDK、模型请求或B森林策略。
是否用于第3场，须等第2场真实B回执有效后由主任务决定；本包不自动
访问平台、调用模型或发布远程仓库。

B的35Hz退步和额外CPU代价仍保留，旧R39全面上线门0/12及原固定替身
0采用结论不变。功能替身不是实际Qwen；正式资源得分未知。

当前同一C权重23049行的NumPy/编译/编译/NumPy交叉测试逐条/批量输出
分别全量字节相同。组合安装镜像A/B/C各10轮与实际B镜像的父/候选/选中
完整预测、检查点SHA、风险、步数及选版相同；B第2轮采用森林，3–10轮
保留该真实父且不叠加。详细时间与制品摘要另附核验记录。

本包不含官方数据、初始/研究权重、预测数组、凭据或实验输出。TAR中的
forest.so是由tree_predict.c编译的计算代码，不是模型权重。原始C源SHA为
fe69d33e94356378a8289ca38ba8f0572abf3864ffe90d7a5648b90c7c08bc17，
本地GCC12.2.0-14+deb12u1重建二进制SHA为
8b927b767bc3cab5e5a8bd7947577c404d36b68bb9df508ce17e7397f2a2ba30，
与原验证C版本相同。

构建：先加载已获授权的B研究父镜像；准备已有本地GCC构建工具链镜像
xuheng-harness:c-kernel-builder-local-20261128，当前核验身份
sha256:f25f839e50ef814d479cf922e278a05330a62910cd74e61ef13ed88e22c9a496。
Dockerfile.kernel-builder提供工具链来源配方；无缓存的机器需要事先具备
受信任编译依赖，不承诺凭空离线安装。用下列命令构建运行镜像：

    docker build --network none --pull=false --provenance=false --sbom=false -f Dockerfile.combined-research -t xuheng-harness:b-bounded-c-native-research-20261128 .

运行层只带C计算库，不带GCC。源代码在没有共享库的平台会保留原NumPy
回退，不能据此声称已加速。使用TAR或成功构建的Linux/amd64镜像验证
native_prediction实际加载。历史B构建说明留作来源，组合入口以上述
Dockerfile.combined-research为准。

复跑：另外合法提供官方公开包目录（含contest_a/b/c及各公开包的训练、
验证文件和原始检查点）。解压后的包可用独立路径运行，无需原工作区：

    ./research_tests/run_container.ps1 -DataRoot C:/authorized/engine/data -Output C:/new/combined -Stub evidence -Datasets ABC -Installed
    ./research_tests/run_container.ps1 -DataRoot C:/authorized/engine/data -Output C:/new/reference_evidence -Image xuheng-harness:b-bounded-research-20261128 -Reference -Stub evidence -Datasets ABC -Installed
    ./research_tests/run_container.ps1 -DataRoot C:/authorized/engine/data -Output C:/new/reference_fixed -Image xuheng-harness:b-bounded-research-20261128 -Reference -Stub fixed -Datasets ABC -Installed
    python research_tests/verify_combo_against_B.py --combined C:/new/combined --reference C:/new/reference_evidence --fixed C:/new/reference_fixed --output C:/new/comparison.json

上述脚本需PowerShell7.3和Docker；输出目录必须新建。测试宿主在挂载包中
运行，模型入口仍为安装镜像/app/harness.py。local_selected_models下保留
的C检查点仅供本地同权重配对，不要打包或上传。

pair_c_prediction.py在同一组合容器内以/local/checkpoint.npz、
/public/validation.jsonl和/result目录为入口；将源文件复制到容器本地
临时卷后执行，避免Windows共享文件stat开销。程序明确选择原NumPy
reference函数与compiled函数，不能把已编译的默认指针当成reference。
它只证明对应预测入口的速度和字节等价，不代表整轮或正式资源同比变化。
