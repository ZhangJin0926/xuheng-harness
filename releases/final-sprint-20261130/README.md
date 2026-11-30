# 续衡引擎最终冲刺候选

冻结镜像为 `sha256:0a2d4be89e399c81b82382a6db7f1a14ba288da9c45cf956ad2f037be7467e34`。安装态 SDK 三题各完成十轮，同镜像上的公开验证为 A Macro-F1 0.926570、B RMSE 602.192383 分钟、C RMSE 47.536921 循环。完整源码归档的 SHA-256 和已验证的镜像 TAR 摘要见 RELEASE.json。

从有权使用的 B13a 完整源码归档重建：

```powershell
python releases/final-sprint-20261130/rebuild.py --base-zip path/to/source.zip --output ../sprint-build
```

也可以将从比赛工作台合法取得的原始 A、B、C 基线与 SDK 1.0.4 归档放入 `downloads/`，使用 `--downloads downloads` 替代 `--base-zip`。重建校验全部 158 个源文件摘要。构建入口见重建树内的 `README_FINAL.md` 和 `Dockerfile.final-overlay`。冻结比赛镜像使用已核验的原 TAR。

公开仓库提供队伍覆盖代码、必要补丁和重建清单。赛事原始包、数据、权重、日志及凭据由授权渠道管理。
