# 发布范围与复核方法

这个目录可以独立解压做离线统计。根目录 README 说明研究背景。[数据说明](data/README.md) 解释样本口径和图像来源。[论文编译说明](paper/BUILD.md) 给出独立编译步骤。

## 如何阅读源码

| 文件 | 用途 | 外部条件 |
| --- | --- | --- |
| [analysis/audit.py](analysis/audit.py)、[analysis/check.py](analysis/check.py) | 从相对时间戳和阶段摘要重算配对、统计、像素变化峰值 | Python 3.11+ 和 NumPy，按 README 执行 |
| [analysis/extract.py](analysis/extract.py)、[analysis/release_trace.py](analysis/release_trace.py) | 从私有记录生成摘要，后者解码释放时的视频 | 另需本次原始目录和 PyAV |
| [route.py](src/route.py)、[verify_edge.py](src/verify_edge.py) | 几何规划、视频边缘检查 | 外部模型、设备标定或场景数据 |
| [feedback.py](src/feedback.py)、[staged.py](src/staged.py)、[mission.py](src/mission.py)、[transfer_v1.py](src/transfer_v1.py) | 舵机反馈和不同阶段的控制快照 | 绑定实验设备和现场状态，部分入口能够驱动硬件 |
| [capture_pair.py](src/capture_pair.py)、[record_v1.py](src/record_v1.py)、[archive_v1.py](src/archive_v1.py) | 录制双摄，整理采集索引 | 使用摄像头或原始录像 |
| [sheep_split.py](src/sheep_split.py)、[sheep_motion.py](src/sheep_motion.py)、[sheep_chapters.py](src/sheep_chapters.py)、[sheep_check.py](src/sheep_check.py) | 拼接、按运动剪辑、制作章节和检查画面 | 使用原始记录、成片、编码器和本机字体 |

`requirements.txt` 只覆盖公开的数值复核。历史脚本中有路径、环境和参数依赖，部分会在导入时读取私有文件。请将 `src/` 作为研究记录阅读。记录使用的模型 XML、网格和机器人标定均未分发。摘要可以用于复算表格，无法独立复原所有实际动作或逐帧核查每次接触。

## 资料范围

本仓库包含六张实验场景图。论文中保留了一句经过英文翻译的抓取提示，README 概括了操作者的参与过程。原片、成片、完整日志、对话记录和设备标定留在仓库外。论文是技术草稿。仓库没有另行指定开源许可证。
