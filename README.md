# 续衡引擎 R32 试运行源码

本私有快照对应 R32（第 32 轮核验）镜像构建输入。源码 ZIP 为 88,622 字节，SHA-256 为 d9457d4c2f1ffc821d6745d127832610a064a1be5ef69cef4a0e1cfb2c07a71f。单镜像 Linux/amd64 TAR 为 213,923,328 字节，SHA-256 为 deaee95cda1f051d1055069b2cac280782580512de30bd0e94882c1509cccd98，镜像清单为 sha256:c4ffe2455125b76a389b1e5d1c3934837099b1890eb0aabb6ba002d771410747。

仓库提供项目自编编排、工业模型适配、核验脚本、C 残差代码和相对于官方基线的最小差异补丁。参加本赛题且有权下载的人员可以从评测台取得原始归档。仓库内容范围限团队授权，完整比赛源码 ZIP 随赛事材料单独提供。摘要清单纪录每个重建输入和官方档案的精确字节。

## 精确重建

将赛题方发放的 A、B、C 公共基线 ZIP 及 Harness SDK 1.0.4 TAR.GZ 放到同一目录。文件名和摘要见 SOURCE_PROVENANCE.json。

在 Python 3.12 环境中运行以下命令。输出目录须不存在。

\`\`\`powershell
python -B tools/rebuild_from_official.py --downloads downloads --output ../r32-rebuilt
\`\`\`

脚本校验原始归档和提交文件、应用补丁，再逐文件核对冻结 R32 ZIP 的摘要。需要在本地试验时可加 --with-public-data。训练与预测的 Docker 构建命令见 CONTEST_README.md。基础镜像标签变化可能改变重建镜像的打包摘要。R32 归档已经过三题各十轮离线复验，平台结果以比赛平台回执为准。
