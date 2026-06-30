# Data Completeness Report

当前脚本扫描多个 outputs_mendeley 相关目录中的 raw、per-image 和 summary CSV。字段别名已规范化，但不会把 inference latency 伪装成 wall total latency。

## Present Fields

- image
- model
- imgsz
- repeat
- inference_ms
- estimated_fps
- image_hit
- matched_gt
- gt_count
- pred_count
- model_size_mb
- gt_recall_like

## Missing or Incomplete Fields

- read_ms: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。
- preprocess_ms: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。
- postprocess_ms: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。
- wall_total_ms: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。
- target_conf: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。
- confidence: 当前尚未获得该指标；后续可通过重新运行 benchmark、记录阶段耗时或解析检测结果补充。

## Skipped Figures

- 15_latency_breakdown_stacked_bar.png: missing true read/preprocess/postprocess breakdown fields
- 16_latency_breakdown_percent.png: missing true read/preprocess/postprocess breakdown fields
- 17_total_latency_bar.png: missing required field(s): wall_total_ms
- 19_pre_post_latency_bar.png: missing preprocess_ms/postprocess_ms
- 21_wall_latency_histogram.png: missing required field(s): wall_total_ms
- 23_wall_latency_boxplot.png: missing required field(s): wall_total_ms