# B 单向上调限制研究版本

父源码是 55e1b0eee88ad9276880c5eaeb289135b6420657，完整基底 ZIP SHA-256 为 6cc3fbc0824cfa312556f0cb9ed5eeae95f9bb20adf99a0c4dc6a881df19f51f。本包包含全部父源码和交付文件。运行位置及 overlay 位置的 geometric_pair.py 同步为 SHA-256 82a934b5277ed7df64cde13e6bd8eaeba7e9756551750df7484c05f4af1ae5e7。父清单以 PARENT_ 前缀保留。

该版本从当轮合法训练拟合几何头，公开验证仅在预先固定 q=.1/.25/.5/1 的候选中选择。已完成 B 题正常 SDK 十轮，第1和2轮采用候选，之后保父。最终公开 RMSE 634.752677，近端高估 P90 454.739324。A/C 运行源码与父版本一致，本研究版本未重新做 A/C 十轮。

三个公开轴承等权的阶段代理较 v11 提高，整体 RMSE 和40Hz长段存在退步。沿用同一增益跨度与效率3–5情景，总条件估分21.922–24.690，正式阶段映射与实际排名仍待平台测量。

精确研究镜像为 sha256:ce2d94e800949bcbc55dedd89694c95190b23afea752813314b808fd908ef26a，Linux/amd64。使用父镜像加载后可用 Dockerfile.q-overlay 重建，仅覆盖一个运行模块。Dockerfile.final-full 可从包内完整源码重建，工具链步骤沿用 README_FINAL.md。原 README_FINAL.md 记录父版本，当前版本以本页和更新后的清单为准。数据、模型权重和凭据由赛事宿主提供。
