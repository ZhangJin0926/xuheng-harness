# B有界_C融合：本地待选，不是已提交版

仅在原C核分支sha256:c73cdabc1641793a49a84b090466137132c00cfcbe51073405676f05a561f5c5上叠加冻结单条24→47变换融合。B/A训练与推理、SDK、路径校验完全继承。无数据或模型权重。

Dockerfile.fused-overlay 使用已有本地编译器镜像离线重编译；原forest.so仍从基底继承，缺库时原Model导入回退至NumPy。批输入/非标准单行布局走legacy C路径。

现有Dockerfile.contest/旧overlay属于继承基底的历史构建入口；本备选请只用Dockerfile.fused-overlay。打包或发布前仍须对应分支的三题30轮、私有源码快照/Git/PDF更新；本地多输入及回退证据在上两级。

此源码发行包提供完整 C 源文件和 Dockerfile.fused-overlay，镜像构建会在编译阶段生成 forest_fused.so。团队验证的编译产物 SHA-256 为 baf5aeda51af6b91ec7a5c158870a015e70cbe08382ab8e3a6c0235dc40e23cf。解压后的源码树包含 66 个文件。
