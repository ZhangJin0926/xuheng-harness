# 可选择的 B 研究对照制品

该包保留已有 B 有界森林的全部运行时代码，仅新增测试侧证据建议对照。
旧固定替身 0 采用、旧源内全面上线门 0/12 仍有效；新的本地功能实验
不代表真实 Qwen，不是原试验补分，不构成正式放行或平台成绩。
是否参加企业赛试跑，须等第1场真实回执后由主任务决定。

新功能对照使用同一个按实际主指标及原风险建议的替身，两臂各10轮。
森林在第2轮被选中，3–10轮从带森林父接续且不叠加。最终 RMSE
639.898963、近端高估P90 481.867163；无森林组分别为654.795980和
524.852843。35Hz RMSE 280.543034，比B03的277.541959更差，必须
保留这项权衡。原固定建议模式仍会拒绝第2轮，不能混合两份记录。

构建使用 Dockerfile.bounded-research，需要另外已获授权并加载的
xuheng-harness:ab-validation-reuse-20261128 底座。镜像只覆盖五个运行时
文件。不要使用历史 Dockerfile.r76-overlay 构建本研究层。

本包不含官方数据、初始/训练权重、预测数组、凭据或实验输出。运行时
候选数值检查点由用户自己的授权训练投影产生。完整制品摘要和两套
安装镜像三题30轮记录另附。source内的旧CONTEST_README保留底座历史，
本研究范围以本文件及RESEARCH_README.md为准。

可移植的本地源码功能复跑（先具备 requirements-contest.txt 的依赖）：

    python research_tests/run_functional.py --source research_tests/native_runtime --data-root C:/authorized/engine/data --output C:/new/native --stub evidence --datasets B
    python research_tests/run_functional.py --source . --data-root C:/authorized/engine/data --output C:/new/research --stub evidence --datasets B
    python research_tests/compare_functional.py --native C:/new/native --research C:/new/research --output C:/new/independent.json

data-root要求现有官方公开包的contest_a/contest_b/contest_c目录布局，
数据与初始权重由用户另行合法提供。本包不自动下载任何材料。
输出路径必须未存在。Windows可测墙钟，子进程CPU只在支持resource的
Linux中报告；UTF8字节不是Token，样本遍历不是平台监督扣账。

安装镜像验收在装有Docker和已加载TAR的机器上，以随包本地验证程序
运行两次。先创建新的输出父目录，并把本包、授权公开数据及输出父目录
分别挂入容器，source指向本包，设置VERIFY_INSTALLED_HARNESS=1；调用
research_tests/run_functional.py，--datasets ABC，--stub分别为fixed和
evidence。容器参数沿用断网、2核、4GiB、只读根目录、非root用户和/tmp
临时卷。测试宿主位于容器外部挂载包中，不替换镜像中的runtime。
原工作区的run_local_container.ps1未打包，因为它依赖原本地目录布局。

无训练负例核验：python research_tests/testing/verify_evidence_host.py。
它在testing下写一个新的host_synthetic_verification.json，已有文件时拒绝
覆盖。固定与证据替身只改变建议生成及测试预期，未修改模型调用。
