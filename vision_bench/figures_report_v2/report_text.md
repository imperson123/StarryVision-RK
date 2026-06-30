# Report Text Draft

## 实验定位

本轮实验是 WSL Ubuntu CPU 环境下的视觉推理预实验 / benchmark，使用预训练 yolov8n.pt 在 Mendeley Object Detection - Tennis Ball 数据集上进行推理评估。当前结果服务于后续 RKNN / NPU 推理链路优化和视觉模型轻量化章节，用于确定输入尺寸、延迟分布、检测命中和模型体积等迁移前基线。当前不是训练、不是微调，也不是 RK3588 NPU 实测。

## 数据集说明

脚本解析 data/mendeley_raw，当前识别到图像约 150 张、YOLO TXT 标注 150 个、XML 标注 0 个，解析得到 GT 框 150 个。YOLO TXT 按 normalized class xc yc w h 转换为像素框，用于生成目标中心、尺寸、面积比例和样例标注图。

## Benchmark 指标说明

CSV 中的 infer_ms/avg_infer_ms 被规范化为 inference_ms，fps 被规范化为 estimated_fps，recall50 被规范化为 gt_recall_like。若 read_ms、preprocess_ms、postprocess_ms 或 wall_total_ms 缺失，则相关阶段耗时或总耗时图会跳过；脚本不会用 inference latency 替代 wall total latency。

## 图表结论

本次共生成 38 张 PNG 图和完整索引。正文建议优先使用数据完整性矩阵、实验流程图、RKNN 迁移路线图、GT 样例图、推理延迟/FPS/输入尺寸曲线、检测命中权衡图、轻量化雷达图和报告摘要仪表盘。附录可放置分布图、箱线图、CDF、分位数、错误样例和高置信度样例。

## 数据不足

当前 benchmark 主要覆盖模型推理耗时、FPS 和检测匹配结果，尚未完整记录图像读取、预处理、后处理和 wall total latency。若需要端到端部署分析，应在后续 benchmark worker 中显式记录 read/preprocess/inference/postprocess/wall_total，并保存预测框坐标和置信度。

## 后续 RKNN/NPU 实机计划

后续建议以当前 CPU 预实验筛选出的输入尺寸和模型配置为候选，依次完成 ONNX 导出、RKNN 转换、量化校准、RK3588 NPU 实机推理 profiling，并补齐 NPU 端的端到端延迟、吞吐、内存占用、量化前后检测效果变化和失败样例分析。
