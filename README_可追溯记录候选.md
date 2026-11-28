# B有界+C融合：可追溯离线记录候选

在已经冻结的B有界+C单条融合镜像`sha256:302ed4c2f5f366abb03d02b197cfe4c2675d9e313c3744a3a81000881c706560`上，仅替换`contest_submission.py`的记录/状态保存钩子及`src/evo_engine/swan_records.py`。模型、训练、选模门、预测、C数值核和SDK均继承；记录不是模型训练改进。真实平台/网关结果、正式评分与云同步均须另行核对。

## 构建及依赖

Python、NumPy、SwanLab 0.10.5及官方contest-harness-sdk 1.0.4随冻结基底继承。以下命令从本目录执行，基底必须已通过授权赛事材料/本地TAR加载；不联网安装依赖，也不含API key。

```powershell
docker image inspect xuheng-harness:b-bounded-c-fused-ready-20261128 --format '{{.Id}}'
# 必须与上方302ed...完整ID一致；否则停止，不能使用同名异版基底。
docker build --network none --pull=false --platform linux/amd64 -f Dockerfile.recording-overlay -t xuheng-harness:b-bounded-c-fused-recorded-20261128 .
docker run --rm --network none xuheng-harness:b-bounded-c-fused-recorded-20261128 describe
```

这套overlay可从已冻融合镜像准确重建记录版本；从更早镜像重建C融合库可使用随附`Dockerfile.fused-overlay`，该入口依赖已有本地编译器镜像`xuheng-harness:c-kernel-builder-local-20261128`和数值核基底`xuheng-harness:b-bounded-c-native-research-20261128`。编译参数为C11/O2、禁fast-math、禁浮点收缩，最终运行仍为linux/amd64。源码包不含`.so`、数据、权重或验收日志；缺少上述授权镜像/编译器依赖时，不能称为从零独立重建。

## 记录行为

每轮将实际比较、风险、选择、父候选所选SHA、资源和已披露用量写入两个小型state文件，再调用SDK save_state；finish附本轮record ID、局部experiment ID、实际入口/记录模块SHA、journal SHA及状态预算结果。记录模块不改变已算好的模型选择。预算同时限制SDK默认64文件/512MiB及当轮state_bytes、state_upload_bytes_per_round和明确file-count限额，检查整个状态目录；不会删改policy或模型。

可选记录放不下或目录失败会明确标为degraded/skipped，不会触发额外晋级或放宽风险门。原有mandatory state本身超限/不安全仍硬拒绝，与SDK不能上传该state一致。缺旧journal时只记录实际存在的轮次并标为局部覆盖，不补造前史。journal是在finish前准备的记录，是否最终完成由宿主finish回执确认。

没有`XUHENG_SWANLAB_DIR`时仅保存state和finish，不导入SwanLab。显式提供独立绝对可写目录时，每轮在隔离子进程用真实SwanLab SDK生成正规`run-*/*.swanlab`，project=zhixun、workspace=ZhangJin0926。实验名带局部ID、任务、轮和入口版本短SHA；config保留完整文件SHA和该轮trace。模式固定offline、探针和终端捕获关闭、SDK全局目录隔离，不读账户配置、不登录/同步。不允许日志目录包含state或位于state内。

容器正式运行示意（仅表示可挂载时的方式，不证明平台提供挂载/导出）：

```powershell
docker run --rm --network none --read-only --user 65534:65534 --tmpfs /tmp:rw,size=1g,mode=1777 --mount 'type=bind,src=OPERATOR_APPROVED_EMPTY_LOG_DIR,dst=/logs' -e XUHENG_SWANLAB_DIR=/logs xuheng-harness:b-bounded-c-fused-recorded-20261128 describe
```

describe不训练，也不产生轮次日志。正常训练由官方SDK宿主提供；本地验收以明确标记的建议替身替代外部模型，真实模型调用为0。正式无日志挂载时只依赖state/finish；是否能取回state、是否被赛事认可，必须由操作者与平台确认。日志不进入checkpoint或源码ZIP，赛后同步需单独授权并核对实际云URL和匿名可读性。

将此补丁移植到后续A/B方案时，只复制记录模块并在原方案已完成选择之后调用相同钩子，传实际state与rnd.limits，再save_state。保留原方案的训练、选版和风险检查，重新运行正常SDK验收和生成新版本指纹，不能直接沿用本候选的测试结论。

随包`tools/verify_contest_sdk.py`为本地固定建议替身测试，现已强制在子进程标为`local_sdk_test_fixed_stub`，不把其合成usage当真实Token。配对证据建议测试另用独立验收目录中的宿主，明确透传`local_sdk_test_evidence_stub`。这两种都是本地测试，不是真实Qwen。该测试工具修正不在运行镜像内，不改变生产训练/选模/预测；不要在正式镜像环境中设置任何`local_sdk_test_*`标记。
