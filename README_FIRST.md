# 请先读：A配对+B有界+C融合+记录加固

这是独立的本地研究待选制品，当前完整文件清单为SOURCE_MANIFEST.json，当前构建入口为Dockerfile.recording-tempfix。README_临时文件加固.md说明最后一项修复；其他README/Dockerfile保留为来源历史。

## 包含什么

- A：当轮训练侧拟合复核头，冻结后用公开校验选择同一MLP的原生/复核输出，仍受真实父主指标与风险门约束。
- B：已冻结的有界森林继承方案。
- C：已经核验同输出的单条数值融合。
- 记录：保存可追溯的小型state与显式SwanLab offline日志；临时文件清理只针对本次成功创建的文件。原有模型决策、错误建议保父、状态预算门不变。

## 从哪里开始

先合法加载或准备冻结95fc父镜像，核实实际ID，然后从解压后的源码目录执行：

```powershell
$actualParent = docker image inspect xuheng-harness:b-bounded-c-fused-recorded-20261128 --format '{{.Id}}'
if ($LASTEXITCODE -ne 0 -or $actualParent.Trim() -ne 'sha256:95fc67002f0736e7c6e611aba1dfac6a65c5343a1bf8c56e4a5429201e7a6640') { throw 'Frozen parent mismatch' }
docker build --network none --pull=false --platform linux/amd64 -f Dockerfile.recording-tempfix -t xuheng-harness:a-paired-b-bounded-c-fused-recorded-tempfix-20261128 .
docker run --pull never --rm --network none xuheng-harness:a-paired-b-bounded-c-fused-recorded-tempfix-20261128 describe
```

构建依赖冻结父镜像及其合法依赖链。源码包含Python/C源码、配置和构建说明，so、数据、预训练权重、预测、运行日志和凭据在包外。构建时间等元数据可能改变重建镜像ID，应再核运行源码摘要和正常SDK输出。

## 如何理解证据

两份输入源码提交见GIT_PROVENANCE.json；它们各自标识来源，新组合尚未获得独立Git提交。发布源码清单绑定所有A依赖及记录模块，日志中的入口短SHA只标识对应入口文件。

本地采用明确标注的证据建议替身完成真实安装SDK验证，真实Qwen、平台和云调用均为0。offline日志保存在本地，是否能从正式平台取回state/日志需另行确认。实际回执之后再决定是否试跑。

公开A收益只来自重复使用的公开批次；Toluene仅5条、高偏移组未改善、旧源内OOF诊断未过等限制继续保留。没有隐藏集收益、正式资源节省或赛事名次保证。
