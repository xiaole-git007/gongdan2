# 工单2｜工业产品智能质检系统 MVP 验证

在本地对 PCB、螺丝、铸件及水泵声学数据运行五组验证。Vue 3 工作台通过 FastAPI 获取实际推理结果，可播放音频、查看框与掩膜、复算指标、导出 JSON 和记录复核意见。只在本机监听 127.0.0.1。当前是教学验证版，人工核验尚未完成。

[工单 01](https://github.com/xiaole-git007/industrial-inspection-lab) · [验收与复现说明](VERIFICATION.md) · [AI 使用记录](AI_RECORD.md)

## 已具备外部资产时启动

在仓库根目录使用 Windows PowerShell。推荐 Python 3.9.25 x64。已配置依赖的电脑可跳过环境安装步骤。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "$PWD"
$env:YOLO_CONFIG_DIR = "$PWD/outputs/ultra"
$env:YOLO_OFFLINE = 'true'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python start.py
~~~

打开 http://127.0.0.1:8022/ ，交互接口文档位于 /docs。启动时自动打开浏览器。退出服务可在服务窗口按 Ctrl+C。每次启动只运行一个服务进程。外部资产包括 datasets、models、web/vue.js。要浏览既有实验，另需 experiments 和 golden_test_set。缺少历史任务时可用「模型验证 → 批量运行」生成。首次从空仓库运行先按下节准备资产。

实测环境为 Windows、RTX 4060、Torch 2.3.0+cu121、torchvision 0.18.0+cu121、OpenCV 5.0.0.93、NumPy 1.26.4、Pydantic 2.10.6。requirements.txt 使用与 NumPy 1.x 兼容的 OpenCV 4.10 安装方案。版本或硬件差异可能影响热图和分数，验收应以对应实验保存的预测为准。CUDA 用户可预装对应的 PyTorch 2.3.0 和 torchvision 0.18.0 组合。CPU 可用但耗时更长。

## 从原始数据重建

第三方数据、运行时、预训练权重和训练结果独立管理。获取前请阅读相应数据条款。路径相对仓库根目录。src/assets.py 先检查已有文件，尝试下载缺失的公开资源并校验 SHA-256。手动放入 MVTec 螺丝单类原包。Kaggle 若要求登录则从页面获取对应版本。归档版本不匹配时请核对哈希，避免更改冻结断言。

| 目标文件 | 原始来源 | 核验 |
|---|---|---|
| datasets/raw/pcb.zip | [DeepPCB](https://github.com/tangsanli5201/DeepPCB) 提交 08e98c4db5922613fb97176eb3d6497d48260cb1 | src/assets.py |
| datasets/raw/screw.tar.xz | [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads) screw 单类 | src/assets.py |
| datasets/raw/cast | [Casting](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product) 版本 1 ZIP，保留无扩展名 | src/assets.py |
| datasets/raw/pump.zip | [MIMII](https://zenodo.org/records/3384388) 0_dB_pump.zip | MD5 488748295c3f60b25de07b58fe75b049 |
| datasets/raw/due.zip | [MIMII DUE](https://zenodo.org/records/4740355) dev_data_pump.zip | MD5 8c7090f0974336404070315a1e1445f4 |
| models/yolo11n.pt、models/resnet18.pth、web/vue.js | Ultralytics v8.3.0 资产、PyTorch ImageNet ResNet18、Vue 3.5.13 | URL 和完整 SHA-256 见 src/assets.py |

在新工作目录中执行。需有 curl，预留约 35 GB 磁盘空间。下载中断后重跑 download.py 续传。冻结脚本沿用工单 01 的解析逻辑，按完整归档重建，清单 SHA-256 必须为 d692b9bf11afde7dc5de4c8126cb1a41e10f0c75576d9f4b393b8719d14cf698。

~~~powershell
New-Item -ItemType Directory -Force outputs,models,datasets/raw | Out-Null
python src/assets.py
python src/download.py
python src/freeze.py datasets/raw datasets
python src/prepare.py
python src/similarity.py
python src/audio_data.py D04
python src/audio_data.py D05
python src/golden.py
python src/pcb.py
python src/vision.py
python src/sound.py
python src/infer.py D01 D02 D03 D04 D05
python src/report.py freeze
python start.py
~~~

每步确认成功再继续。重新训练请用新工作目录并重启服务，避免混用内存模型与新权重。src/report.py freeze 固定首次匹配完整样本序列的任务 ID，避免单条演示修改报告。测试和报告生成流程见 VERIFICATION.md。

## 操作指南

1. 在全景总览确认五组任务，数据管理查看划分、标签分布和原始目录。
2. 模型验证选择数据集和任务，留空阈值使用模型默认配置。点击图片可查看原尺寸图。音频以首通道播放。整批运行及单条推理均生成新的任务 ID。
3. 评测分析可切换历史实验、筛选错误、核对实际输出与期望、复算并下载实验 JSON。仅使用当前候选集的任务做正式核验。
4. 选择「抽检队列」并核对原样本与标签，在「人工核验」填写真实姓名或工号、依据、结论，导出 CSV。选「待核验」继续完成全量核验。需修订项保留记录，更改标签前另建版本并重新评估。

## 接口

~~~powershell
$root='http://127.0.0.1:8022/api'
$body=@{dataset_id='D01'; model_version='v0.2.0'; threshold=0.25} | ConvertTo-Json
$t=(Invoke-RestMethod "$root/tasks" -Method Post -ContentType application/json -Body $body).task_id
Invoke-RestMethod "$root/tasks/$t"
~~~

GET /api/catalog 返回索引。POST /api/tasks 加 case_id 即运行单条候选样本。轮询状态 queued、running、completed、partial 或 failed。GET /api/tasks/{t}/case/{c} 查询原始记录，GET /api/evidence/{t}/{c}/{raw|gt|pred|wav} 查看证据，GET /api/tasks/{t}/replay 复算，GET /api/tasks/{t}/report 下载 JSON。POST /api/tasks/{t}/review/{c} 接收 reviewer、verdict、note，GET /api/review.csv 导出记录。未做公网鉴权，禁止直接对公网开放该服务。

## 公开范围

本仓库只公开自编源码与说明文档，未附加项目许可证。第三方组件与数据适用各自的使用条件。样本、模型、实验、截图、演示视频、人工意见和签名留在本地。

[查看本轮实测指标与未通过用例](RESULTS.md)
