# A配对与记录融合：临时文件加固版

当前重建入口为Dockerfile.recording-tempfix，父仍为冻结95fc记录+C融合镜像，镜像标签为xuheng-harness:a-paired-b-bounded-c-fused-recorded-tempfix-20261128。

先核对父标签xuheng-harness:b-bounded-c-fused-recorded-20261128的实际ID必须为sha256:95fc67002f0736e7c6e611aba1dfac6a65c5343a1bf8c56e4a5429201e7a6640，再在本源码目录执行：

```powershell
docker build --network none --pull=false --platform linux/amd64 -f Dockerfile.recording-tempfix -t xuheng-harness:a-paired-b-bounded-c-fused-recorded-tempfix-20261128 .
docker run --pull never --rm --network none xuheng-harness:a-paired-b-bounded-c-fused-recorded-tempfix-20261128 describe
```

与原A+记录组合相比，仅修改记录函数的临时文件清理条件：成功独占创建之后才允许清理本次临时文件。预先存在同名.pending文件时保留原字节并报告可选记录失败，不改模型选择。正常保存输出不变；目标文件/非本次创建的文件不被本次失败清理。没有改训练、预测、生产门、A配对、B森林、C融合或SDK。

旧README/Dockerfile和父清单只作历史来源，当前入口及完整文件以SOURCE_MANIFEST为准。父及A来源提交见GIT_PROVENANCE（发布副本）或INTEGRATION_PROVENANCE；两个输入提交不代表整个新组合已经提交。源码不含so、数据、权重、日志或凭据，重建需要合法获得95fc父及其依赖链。此前公开效果与泛化限制、local_sdk_test标注、offline/state与云同步边界全部保留。
