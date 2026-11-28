# A配对+B有界+C融合+可追溯记录：本地研究待选

基底为冻结记录镜像 `sha256:95fc67002f0736e7c6e611aba1dfac6a65c5343a1bf8c56e4a5429201e7a6640`，继承B有界、C单条数值融合、state journal和显式SwanLab offline记录。仅移植已经独立工程审核的A当轮候选配对选择；原A来源为镜像 `sha256:23bf6446348c19d9f387a89604dee2791f2c463ee3b6a07f06e9b1592ceb7db2`。

A涉及5个Python文件：model.py、train.py、a_reviewer.py、a_reviewer_core.py、paired_policy.py；总入口只新增两行A审计字段赋值。记录模块完全继承95fc，保持已完成选择后record_round→save_state→finish。无C有序或其他被否决B方案。

## 本地重建

本包只有源码、配置和构建元数据，不含so、数据、预训练权重、预测、日志或凭据。重建依赖已合法获得的冻结父镜像及其依赖链，不是无依赖从零构建。先从父TAR加载或确认本机已有指定镜像，再执行：

```powershell
$expectedParent = 'sha256:95fc67002f0736e7c6e611aba1dfac6a65c5343a1bf8c56e4a5429201e7a6640'
$actualParent = docker image inspect xuheng-harness:b-bounded-c-fused-recorded-20261128 --format '{{.Id}}'
if ($LASTEXITCODE -ne 0 -or $actualParent.Trim() -ne $expectedParent) { throw 'Frozen parent mismatch' }
docker build --network none --pull=false --platform linux/amd64 -f Dockerfile.a-paired-recorded -t xuheng-harness:a-paired-b-bounded-c-fused-recorded-research-20261128 .
docker run --pull never --rm --network none xuheng-harness:a-paired-b-bounded-c-fused-recorded-research-20261128 describe
```

Docker构建时间等元数据可能改变镜像ID；重建后的runtime文件应匹配SOURCE_MANIFEST，再按同一宿主做独立输出验收。不能仅检查标签名就认定同版。旧父清单是来源快照，当前生效文件清单以本包SOURCE_MANIFEST为准。

## 使用与证据边界

A复核头系数、缩放和阈值只用当轮训练投影。头冻结后，在当轮公开校验比较同一MLP的原生与复核输出；原外层真实父主指标/风险/错误建议保父门不变。带头父先评分再撤头继续MLP/Adam，保存重载匹配才替换候选。预测只使用当前传感器行，无样本ID、历史或未来标签路由。

公开验证曾参与开发和选择。已有同一首轮MLP上Macro-F1 0.727938→0.859210、57条Acetaldehyde修正，但Toluene仅5条、最高偏移414条无改善，旧源内OOF诊断未过；不宣称隐藏集提升、真实Qwen选中、全部类别安全或赛事获奖。是否参加后续不计分试跑由真实回执后决定。

SwanLab、NumPy、官方SDK及C融合库均继承父镜像，没有增加依赖。不设置XUHENG_SWANLAB_DIR时只产生state/finish记录；显式给独立绝对可写目录时生成真实offline run，project=zhixun、workspace=ZhangJin0926。目录不可与state重叠。记录不登录、不上传，cloud_synced=false；日志失败或可选journal预算不足会披露退化，mandatory state超限硬拒绝。正式平台能否导出state或日志需另行确认。

XUHENG_RECORDING_ORIGIN的local_sdk_test_*仅用于本地建议替身验收；正式部署不要设置这些测试标记。未被网关报告的Token保持未知，不以替身usage冒充真实用量。完整SOURCE_MANIFEST绑定新增A全部源码及entry/helper文件，不把日志中的短入口SHA当作完整依赖清单；可选XUHENG_SOURCE_COMMIT只能填写实际对应的真实提交。

本地完整验收证据和选中模型在源码ZIP外独立保存。没有平台提交、真实模型调用或云同步；TAR为docker save的本机linux/amd64镜像。
