# Mendeley Tennis Ball CPU Benchmark

实验类型：主机端 CPU 推理预实验 / benchmark
运行环境：WSL Ubuntu
虚拟环境：.venv_aios_vision_cpu
数据集：Mendeley Object Detection - Tennis Ball，约 150 张图片
模型：yolov8n.pt 预训练模型
训练方式：未训练、未微调，仅进行推理统计
实验目标：
1. 统计视觉推理链路耗时；
2. 分析图像读取、预处理、模型推理、后处理耗时占比；
3. 为后续 RKNN / RK3588 NPU 实机实验建立指标模板；
4. 为视觉模型轻量化方向提供 CPU 侧基线。
