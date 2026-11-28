# 无A分支：离线记录原子写入边界修复

此版仅在95fc记录镜像上修复`_write_atomic`的清理条件。预先存在的`.experiment_context.json.pending`或`.experiment_records.jsonl.pending`使独占创建失败时，旧版finally会删除那份既存文件；新版仅清理由本次成功创建的临时文件。既有state中的冲突文件保留，记录失败被明确写进finish，模型选择不因此改变。

A仍是原R32方案，没有整合A配对复核分支。入口、全部模型/训练/预测、B有界森林、C融合数值库和SDK均继承95fc。源码其他旧构建说明为历史入口，本版本构建使用：

```powershell
docker image inspect xuheng-harness:b-bounded-c-fused-recorded-20261128 --format '{{.Id}}'
# 必须为sha256:95fc67002f0736e7c6e611aba1dfac6a65c5343a1bf8c56e4a5429201e7a6640
docker build --network none --pull=false --platform linux/amd64 -f Dockerfile.atomic-recording -t xuheng-harness:b-bounded-c-fused-recorded-atomic-20261128 .
docker run --rm --network none xuheng-harness:b-bounded-c-fused-recorded-atomic-20261128 describe
```

依赖冻结基底及其授权依赖链，SwanLab0.10.5、contest-harness1.0.4、NumPy1.26.4均继承。纯源码不含数据、权重、编译库或日志。离线记录、state预算、显式目录、SDK隔离、finish查询和缺目录行为完全继承95fc；正式状态取回、赛事认可、实际网关/平台结果和云同步仍须另行确认。预先存在文件不因本次修复被删除，不表示允许不安全路径、越预算或任意并发修改state。
