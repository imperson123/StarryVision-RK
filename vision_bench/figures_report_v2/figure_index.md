# Figure Index

本索引记录 figures_report_v2 中每张图的中文 caption、数据来源和建议使用位置。

## 00_data_completeness_matrix.png

- Title: Data Completeness Matrix
- Path: figures_report_v2/00_data_completeness_matrix.png
- Category: data completeness
- Data source: benchmark CSV + parsed dataset
- Recommended: 正文建议图
- Caption: 数据完整性矩阵：绿色表示当前 CSV 或数据集解析中存在该字段，红色表示尚未获得该指标。

## 01_experiment_pipeline.png

- Title: Current CPU Benchmark Pipeline
- Path: figures_report_v2/01_experiment_pipeline.png
- Category: overview
- Data source: project structure
- Recommended: 正文建议图
- Caption: 当前 WSL CPU 预实验流程图：从 Mendeley Tennis Ball 数据读取、YOLO TXT 标注解析，到 YOLOv8n CPU benchmark 与报告图表输出。

## 02_future_rknn_pipeline.png

- Title: Planned ONNX-RKNN-RK3588 Pipeline
- Path: figures_report_v2/02_future_rknn_pipeline.png
- Category: overview
- Data source: planned deployment
- Recommended: 正文建议图
- Caption: 后续 RKNN/NPU 迁移计划图：当前结果用于识别输入尺寸、延迟和检测效果权衡，尚不是 RK3588 NPU 实测。

## 03_current_work_position.png

- Title: Current Work Position
- Path: figures_report_v2/03_current_work_position.png
- Category: overview
- Data source: project context
- Recommended: 正文建议图
- Caption: 实验定位图：当前处在数据集验证与 CPU benchmark 阶段，ONNX/RKNN 转换和 RK3588 NPU 实机 profiling 属于后续工作。

## 04_file_type_statistics.png

- Title: Dataset File Type Statistics
- Path: figures_report_v2/04_file_type_statistics.png
- Category: dataset
- Data source: data/mendeley_raw
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 05_image_resolution_scatter.png

- Title: Image Resolution Scatter
- Path: figures_report_v2/05_image_resolution_scatter.png
- Category: dataset
- Data source: parsed dataset
- Recommended: 正文建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 06_image_width_distribution.png

- Title: Image Width Distribution
- Path: figures_report_v2/06_image_width_distribution.png
- Category: dataset
- Data source: parsed dataset
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 07_image_height_distribution.png

- Title: Image Height Distribution
- Path: figures_report_v2/07_image_height_distribution.png
- Category: dataset
- Data source: parsed dataset
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 08_image_aspect_ratio_distribution.png

- Title: Image Aspect Ratio Distribution
- Path: figures_report_v2/08_image_aspect_ratio_distribution.png
- Category: dataset
- Data source: parsed dataset
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 09_objects_per_image_distribution.png

- Title: Objects per Image Distribution
- Path: figures_report_v2/09_objects_per_image_distribution.png
- Category: dataset
- Data source: parsed annotations
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 10_bbox_center_heatmap.png

- Title: Bounding Box Center Heatmap
- Path: figures_report_v2/10_bbox_center_heatmap.png
- Category: dataset
- Data source: parsed annotations
- Recommended: 正文建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 11_bbox_size_scatter.png

- Title: Bounding Box Size Scatter
- Path: figures_report_v2/11_bbox_size_scatter.png
- Category: dataset
- Data source: parsed annotations
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 12_bbox_area_ratio_distribution.png

- Title: BBox Area Ratio Distribution
- Path: figures_report_v2/12_bbox_area_ratio_distribution.png
- Category: dataset
- Data source: parsed annotations
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 13_bbox_aspect_ratio_distribution.png

- Title: BBox Aspect Ratio Distribution
- Path: figures_report_v2/13_bbox_aspect_ratio_distribution.png
- Category: dataset
- Data source: parsed annotations
- Recommended: 附录建议图
- Caption: 数据集统计图：展示 Mendeley Tennis Ball 图像、标注框或文件组成的真实分布，用于报告的数据背景说明。

## 14_dataset_sample_grid_gt.png

- Title: Ground Truth Sample Grid
- Path: figures_report_v2/14_dataset_sample_grid_gt.png
- Category: dataset samples
- Data source: parsed annotations + images
- Recommended: 正文建议图
- Caption: GT 标注样例网格：绿色框为 YOLO TXT 解析得到的真实标注，用于说明数据集样例和小目标尺度。

## 18_inference_latency_bar.png

- Title: Inference Latency Bar
- Path: figures_report_v2/18_inference_latency_bar.png
- Category: latency/detection
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 推理耗时柱状图：使用 CSV 中真实 infer_ms 或 avg_infer_ms 规范化后的 inference_ms。

## 20_fps_bar.png

- Title: Estimated FPS Bar
- Path: figures_report_v2/20_fps_bar.png
- Category: latency/detection
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 估算 FPS 柱状图：来自 CSV fps 字段或由真实 inference_ms 推导，用于 CPU 预实验吞吐对比。

## 22_inference_latency_histogram.png

- Title: Inference Latency Histogram
- Path: figures_report_v2/22_inference_latency_histogram.png
- Category: latency
- Data source: per-image benchmark CSV
- Recommended: 正文建议图
- Caption: 延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。

## 24_inference_latency_boxplot.png

- Title: Inference Latency Boxplot
- Path: figures_report_v2/24_inference_latency_boxplot.png
- Category: latency
- Data source: per-image benchmark CSV
- Recommended: 正文建议图
- Caption: 延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。

## 25_latency_cdf_curve.png

- Title: Inference Latency CDF
- Path: figures_report_v2/25_latency_cdf_curve.png
- Category: latency
- Data source: per-image benchmark CSV
- Recommended: 正文建议图
- Caption: 延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。

## 26_latency_percentile_bar.png

- Title: Inference Latency Percentiles
- Path: figures_report_v2/26_latency_percentile_bar.png
- Category: latency
- Data source: per-image benchmark CSV
- Recommended: 附录建议图
- Caption: 延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。

## 27_fps_vs_input_size_line.png

- Title: FPS vs Input Size
- Path: figures_report_v2/27_fps_vs_input_size_line.png
- Category: latency/detection
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。

## 28_latency_vs_input_size_line.png

- Title: Latency vs Input Size
- Path: figures_report_v2/28_latency_vs_input_size_line.png
- Category: latency/detection
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 延迟统计图：基于真实 per-image 或 summary inference_ms/FPS 字段生成，不使用缺失的 wall_total_ms 替代。

## 29_detection_hit_rate_bar.png

- Title: Detection Recall-like Rate
- Path: figures_report_v2/29_detection_hit_rate_bar.png
- Category: latency/detection
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 检测效果图：基于真实 TP/GT、预测数量、recall50 或命中统计生成，用于分析预训练 YOLOv8n 的检测表现。

## 30_pred_count_distribution.png

- Title: Prediction Count Distribution
- Path: figures_report_v2/30_pred_count_distribution.png
- Category: detection
- Data source: per-image benchmark CSV
- Recommended: 附录建议图
- Caption: 检测效果图：基于真实 TP/GT、预测数量、recall50 或命中统计生成，用于分析预训练 YOLOv8n 的检测表现。

## 31_gt_vs_pred_count.png

- Title: GT vs Prediction Count
- Path: figures_report_v2/31_gt_vs_pred_count.png
- Category: detection
- Data source: per-image benchmark CSV
- Recommended: 附录建议图
- Caption: 检测效果图：基于真实 TP/GT、预测数量、recall50 或命中统计生成，用于分析预训练 YOLOv8n 的检测表现。

## 32_latency_detection_tradeoff.png

- Title: Latency-Detection Tradeoff
- Path: figures_report_v2/32_latency_detection_tradeoff.png
- Category: detection/lightweight
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 检测效果图：基于真实 TP/GT、预测数量、recall50 或命中统计生成，用于分析预训练 YOLOv8n 的检测表现。

## 33_fps_detection_tradeoff.png

- Title: FPS-Detection Tradeoff
- Path: figures_report_v2/33_fps_detection_tradeoff.png
- Category: detection/lightweight
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 检测效果图：基于真实 TP/GT、预测数量、recall50 或命中统计生成，用于分析预训练 YOLOv8n 的检测表现。

## 34_model_size_comparison.png

- Title: Model Size Comparison
- Path: figures_report_v2/34_model_size_comparison.png
- Category: latency/detection
- Data source: summary benchmark CSV
- Recommended: 附录建议图
- Caption: 轻量化分析图：结合模型体积、推理延迟、FPS 与检测命中指标，为后续 RKNN/NPU 迁移筛选候选配置。

## 35_latency_model_size_scatter.png

- Title: Latency vs Model Size
- Path: figures_report_v2/35_latency_model_size_scatter.png
- Category: detection/lightweight
- Data source: summary benchmark CSV
- Recommended: 附录建议图
- Caption: 轻量化分析图：结合模型体积、推理延迟、FPS 与检测命中指标，为后续 RKNN/NPU 迁移筛选候选配置。

## 36_lightweight_radar.png

- Title: Lightweight Radar Score
- Path: figures_report_v2/36_lightweight_radar.png
- Category: lightweight
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 轻量化分析图：结合模型体积、推理延迟、FPS 与检测命中指标，为后续 RKNN/NPU 迁移筛选候选配置。

## 37_overall_score_bar.png

- Title: Overall Lightweight Candidate Score
- Path: figures_report_v2/37_overall_score_bar.png
- Category: lightweight
- Data source: summary benchmark CSV
- Recommended: 正文建议图
- Caption: 轻量化分析图：结合模型体积、推理延迟、FPS 与检测命中指标，为后续 RKNN/NPU 迁移筛选候选配置。

## 38_success_failure_samples.png

- Title: Success/Failure Prediction Samples
- Path: figures_report_v2/38_success_failure_samples.png
- Category: samples
- Data source: YOLOv8n sample inference + annotations
- Recommended: 正文建议图
- Caption: 成功/失败检测样例图：红框为重新运行 YOLOv8n.pt CPU 推理得到的预测，绿虚线为 GT。

## 39_top_slow_samples.png

- Title: Top Slow Inference Samples
- Path: figures_report_v2/39_top_slow_samples.png
- Category: samples
- Data source: per-image benchmark CSV + images
- Recommended: 附录建议图
- Caption: 样例分析图：展示慢样例、高置信度样例或错误样例，辅助分析 CPU benchmark 的尾延迟和漏检情况。

## 40_top_confident_samples.png

- Title: Top Confident Prediction Samples
- Path: figures_report_v2/40_top_confident_samples.png
- Category: samples
- Data source: YOLOv8n sample inference
- Recommended: 附录建议图
- Caption: 样例分析图：展示慢样例、高置信度样例或错误样例，辅助分析 CPU benchmark 的尾延迟和漏检情况。

## 41_error_case_grid.png

- Title: Error Case Grid
- Path: figures_report_v2/41_error_case_grid.png
- Category: samples
- Data source: per-image benchmark CSV + sample inference
- Recommended: 附录建议图
- Caption: 样例分析图：展示慢样例、高置信度样例或错误样例，辅助分析 CPU benchmark 的尾延迟和漏检情况。

## 42_report_summary_dashboard.png

- Title: Report Summary Dashboard
- Path: figures_report_v2/42_report_summary_dashboard.png
- Category: dashboard
- Data source: all available data
- Recommended: 正文建议图
- Caption: 报告摘要仪表盘：汇总数据集、CPU 推理、检测标注和实验定位，强调当前为 WSL CPU 预实验。

## 43_prediction_sample_grid.png

- Title: Prediction Sample Grid
- Path: figures_report_v2/43_prediction_sample_grid.png
- Category: samples
- Data source: YOLOv8n sample inference + annotations
- Recommended: 正文建议图
- Caption: 预测框样例网格：至少 12 张图，红框为重新运行 YOLOv8n.pt CPU 推理得到的预测。

# Skipped Figures

- 15_latency_breakdown_stacked_bar.png: missing true read/preprocess/postprocess breakdown fields
- 16_latency_breakdown_percent.png: missing true read/preprocess/postprocess breakdown fields
- 17_total_latency_bar.png: missing required field(s): wall_total_ms
- 19_pre_post_latency_bar.png: missing preprocess_ms/postprocess_ms
- 21_wall_latency_histogram.png: missing required field(s): wall_total_ms
- 23_wall_latency_boxplot.png: missing required field(s): wall_total_ms