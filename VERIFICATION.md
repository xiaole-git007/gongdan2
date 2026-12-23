# 验证方法与交付索引

## 实验约束

- 数据集 v1.0 继承源标注和工单 01 的冻结清单。测试集不训练、不校准阈值。抽样种子 42。模板无框是参考假设，不能当成已签核的正常产线样本。GT03 用面积小于 750 平方像素筛查，GT04 用鼠咬和毛刺同图筛查。GT07 用掩膜占比低于 0.2% 筛查。严重度与真实根因仍需人工判定。
- PCB 按原始 group 隔离候选，源标注图配 20 张不同图对的模板。D02、D03 在训练及验证池中做 40×40 灰度相关性近邻筛查，相关系数 ≥0.995 的测试样本保留原档，排除出本版候选。此法不能识别所有旋转、缩放或增强同源图。D04 是同设备留出，D05 才是外部域测试。D04 只取第一通道，D05 不参与调参。
- D01 YOLO11n 微调 18 轮。IoU ≥0.5 且同类一对一匹配。先按置信度降序，AP 以 0.001 底线保留预测后积分精度包络，宏平均有标注的类。工作点 0.25。与 Ultralytics 验证集日志的划分和插值方式不同。
- D02 PatchCore 轻量实现采用预训练 ResNet18 的二、三层特征及一万条随机记忆向量，训练只用正常图。正常验证图峰值第 95 百分位作图像阈值，像素第 99.5 百分位作定位阈值。128×128 最近邻缩放标注。AUPRO 按八连通区域等权，假阳性率积分到 0.3 后归一化。热图按单图缩放，仅供查看。
- D03 固定 ResNet18 及逻辑回归分类头，C=0.5，NG 概率至少 0.5 判异常。D04 用 64 维对数 Mel 和卷积自编码器，训练仅正常音频，8 轮 Adam，重构误差阈值取正常验证集第 95 百分位。D05 冻结相同权重，按源域、目标域和 3 个区段报告。AUPRC 用平均精度 AP。单类别任务省略未定义的曲线指标。
- 保存的 run.json、predictions.jsonl、分数数组与标签可直接复算。执行 python src/metrics.py experiments/任务ID/predictions.jsonl。D02 需保留原掩膜和同目录 npy。实验报告用运行 ID 关联模型 SHA-256、参数、原始路径、时间和输入顺序摘要。

## 复现验收

沿用 README 的环境。先生成五组实验和 reports/local/baseline.json。TC25 要求从独立克隆运行。以下示例从本地已准备资产的仓库根目录执行，使用新目录，实际克隆时也可把点替换为 GitHub 远端地址。

~~~powershell
$source=$PWD.Path
git clone . ../qc-check
Set-Location ../qc-check
foreach($name in 'models','datasets'){New-Item -ItemType Junction -Path $name -Target "$source/$name"}
Copy-Item "$source/web/vue.js" web
$env:PYTHONPATH="$PWD"
python tests/smoke.py | Select-Object -Last 1 | Set-Content -Encoding ascii "$source/reports/local/clone.json"
Set-Location $source
$env:PYTHONPATH="$PWD"
python tests/acceptance.py
python src/report.py
~~~

TC01–07 验证全量图像与 D04 波形、缺损输入及重复划分。TC08–17 核对指定场景第一条真实预测、误检情况和工况统计。TC09 按工单判定标准检查有无记录误报，同时查看报告中所有模板的误报数量。TC18–24 验证 API 契约、批量计数、关联查询、指标复算和导出。TC25 使用已准备好的外部资产与现有解释器，不覆盖全新安装。TC26 隔离注入异常，只验证错误链路。测试失败会记录在 tests.json，不能据此删除真实失败样本。

已安装 Node、Playwright、Edge 与 FFmpeg 时，可在服务在线时执行以下命令。录像记录真实浏览器操作，无配音。截图在 reports/demo 下。

~~~powershell
node tests/demo.cjs record
ffmpeg -framerate 5 -i reports/demo/live%05d.jpg -c:v libx264 -pix_fmt yuv420p -movflags +faststart reports/demo/demo.mp4
~~~

## 交付矩阵

| 编号 | 位置与验证 |
|---|---|
| 01 | Git 分支、提交、合并、v0.1.0 至 v1.0.0 标签 |
| 02 | src/prepare.py、audio_data.py、freeze.py、similarity.py |
| 03 | reports/local/quality.json、各数据集错误清单、近邻清单 |
| 04 | golden_test_set/manifest.jsonl、分组索引、versions、review/sample20.json |
| 05–07 | src/pcb.py、vision.py、sound.py、reports/local/baseline.json |
| 08–09 | src/api.py、web、start.py |
| 10–12 | src/metrics.py、badcases、experiments、reports/local/report.html |
| 13 | tests/acceptance.py、reports/local/tests.json、TC26.json、clone.json |
| 14 | AI_RECORD.md、工作台人工核验历史 |
| 15 | README.md、requirements.txt、/docs |
| 16 | reports/demo/demo.mp4 与各页面 PNG |

标签记录开发阶段。v1.0.0 代表候选交付快照，人工复核和教师签收另行记录。
