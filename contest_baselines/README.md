# 三题官方 CPU 基线代码来源

各任务目录保留赛题对应下载包 `baselines/` 下的 `__init__.py`、`data.py`、`model.py`、`predict.py`、`train.py` 和该题 `configs/<任务>.json`，按原字节复制。运行依赖为 NumPy 1.26.4，版本与三份原包一致。正式运行时，由平台提供公开训练、验证文件和父检查点。

| 目录 | 赛题平台下载包 | ZIP 的 SHA-256 | 任务 |
| --- | --- | --- | --- |
| `A` | `cpu-a-guide-20261110-v1.zip` | `7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851` | 六类气体识别 |
| `B` | `cpu-b-rul-20261110-v1.zip` | `68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68` | 轴承剩余寿命回归，单位分钟 |
| `C` | `cpu-c-guide-20261110-v1.zip` | `6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f` | 涡扇发动机剩余寿命回归，单位循环 |

源归档未提供独立许可证文件，原始代码的来源与赛题使用范围按平台发放材料声明。B 使用其 `cpu-b-rul` 更新包的训练模块和回归配置。项目编写的 `src/evo_engine/contest_model.py` 负责按任务选择这些原始模块，并对接训练和预测接口。
