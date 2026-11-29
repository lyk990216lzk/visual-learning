# 基于多种深度学习经典模型的视觉学习系统

一个前后端分离的视觉学习与模型训练平台：

- 前端：Vue 3、Vite、Element Plus、ECharts
- 后端：Python、Django、Django REST Framework、PyTorch
- 数据库：MySQL；单容器演示也可使用 SQLite
- 视觉任务：图片识别、目标检测、语义分割

系统覆盖：

```text
数据集上传 → 训练任务 → 模型评估 → 视觉识别 → 多模型对比 → 识别历史
```

内置 10 种图片分类网络、5 种 YOLO 目标检测结构和 3 种语义分割网络。
经典分类网络和分割网络从零训练；YOLO 后端使用 Ultralytics，首次使用时可能
需要下载对应模型结构配置。

## 文档导航

- [功能概览](#一功能)
- [支持模型](#二支持的模型)
- [视觉识别流程](#三视觉识别流程)
- [识别历史](#四识别历史)
- [数据集格式](#五数据集格式)
- [运行环境](#六运行环境)
- [Docker 部署](#七docker-部署)
- [本地开发](#八本地开发)
- [默认账号](#九默认账号)
- [目录结构](#十目录结构)
- [主要 API](#十一主要-api)
- [Git 数据说明](#十二git-中不会保存的数据)
- [详细业务流程](#详细业务流程)
- [配置参数](#配置参数)
- [API 调用示例](#api-调用示例)
- [部署检查清单](#部署检查清单)
- [故障排查](#故障排查)
- [测试与验证](#十三测试)
- [已知限制](#十四已知限制)

## 系统架构

```text
浏览器
  │
  ├─ Vue 页面 / Element Plus / ECharts
  │
  └─ /api、/media
        │
        ▼
Django + DRF
  ├─ 认证与权限
  ├─ 数据集解析与统计
  ├─ 训练任务管理
  ├─ 识别记录与统计
  └─ SPA 静态页面托管
        │
        ├─ MySQL / SQLite
        │
        ├─ backend/data/datasets
        ├─ backend/data/weights
        ├─ backend/data/cache
        ├─ backend/media/uploads
        │
        └─ PyTorch
             ├─ torchvision 分类网络
             ├─ Ultralytics YOLO
             └─ FCN / U-Net / DeepLabv3
```

训练任务由 Django 进程中的后台线程启动。浏览器通过进度接口轮询任务状态，
任务完成时生成 `TrainedModel`，权重写入 `backend/data/weights/`。

## 一、功能

| 模块 | 能力 |
| --- | --- |
| 登录与权限 | Token 登录、路由守卫、普通用户和管理员权限 |
| 数据看板 | 数据集、模型、识别次数、置信度、耗时和运行环境 |
| 用户管理 | 新增、编辑、启停、重置密码和角色维护 |
| 数据集 | ZIP 上传、格式校验、样例预览和类别统计 |
| 模型训练 | 任务配置、设备选择、进度、曲线、日志和中止 |
| 视觉识别 | 功能、模型、训练任务、单图和批量识别 |
| 多模型对比 | 分类投票、检测 IoU 对比、分割像素一致性 |
| 识别历史 | 条件联动、批次聚合、统计、导出和明细 |
| 模型库 | 默认模型、指标、混淆矩阵、下载和删除 |
| 操作日志 | 左侧菜单入口，记录页面访问和请求成功/失败 |

## 二、支持的模型

### 图片识别

```text
LeNet-5、AlexNet、VGG-11、VGG-16、GoogLeNet
ResNet-18、ResNet-50、DenseNet-121、MobileNetV2、SqueezeNet
```

### 目标检测

```text
YOLOv3、YOLOv5、YOLOv8、YOLOv10、YOLOv11
```

### 语义分割

```text
FCN、U-Net、DeepLabv3
```

模型实现位于：

```text
backend/ml/zoo.py
backend/ml/registry.py
backend/ml/detection.py
backend/ml/segmentation.py
```

## 三、视觉识别流程

1. 选择识别功能：图片识别、目标检测或语义分割。
2. 选择网络结构。
3. 选择该结构下已完成的训练任务。
4. 选择单图识别或批量识别。
5. 选择数据集样例或本地图片。
6. 在结果页查看分类 Top-K、检测框或分割掩膜。

单图任务的数据集样例和本地图片互斥。批量识别单次最多处理 20 张图片。

多模型对比要求：

- 同一识别功能。
- 同一数据集。
- 2～6 个训练完成的模型。
- 为每个模型选择对应的训练任务。

对比结果的计算方式：

- 分类：按宏 F1/准确率选择参考模型，计算共识类别和一致率。
- 检测：以参考模型的检测实例为中心，通过类别和 BBox IoU 匹配。
- 分割：计算模型掩膜之间的像素一致率和分类别 IoU。

## 四、识别历史

筛选顺序：

```text
时间范围 → 识别功能 → 网络结构 → 任务名称
→ 预测类别 → 识别来源 → 文件名
```

查询行为：

- 网络结构随识别功能联动。
- 训练任务随功能和结构联动。
- 预测类别优先取自所选训练任务的类别列表。
- 统计卡片、图表和记录列表使用同一组条件。
- 默认按 `group_id` 聚合识别批次。
- 多模型对比和批量识别的明细可以在批次中展开。
- 支持 CSV 导出、删除记录和管理员清空。

操作日志保存在浏览器 `sessionStorage`：

```text
key: ir_operation_logs
最多保留约 300 条
```

它不是从 `work/` 或数据库读取的。

## 五、数据集格式

数据集通过 ZIP 上传，单个 ZIP 最大 500 MB。

### 图片识别

自动划分：

```text
dataset/
├── cat/
│   ├── 001.jpg
│   └── 002.jpg
└── dog/
    ├── 001.jpg
    └── 002.jpg
```

固定划分：

```text
dataset/
├── train/
│   ├── cat/
│   └── dog/
└── val/
    ├── cat/
    └── dog/
```

要求：至少 2 个类别、至少 4 张图片、每个类别非空。
支持 JPG、JPEG、PNG、BMP、GIF 和 WebP。

### 目标检测

```text
dataset/
├── data.yaml
├── images/train/
├── images/val/
├── labels/train/
└── labels/val/
```

图片与同名 YOLO `.txt` 标注必须一一对应。只提供 `train` 时，
训练阶段按验证集比例自动划分。

### 语义分割

```text
dataset/
├── classes.json
├── images/
│   ├── train/
│   └── val/
└── masks/
    ├── train/
    └── val/
```

要求：

- 图片和同名 PNG 掩膜尺寸一致。
- 掩膜为单通道 `L` 或调色板 `P` PNG。
- 像素值必须在 `0～类别数-1` 范围内。
- 至少包含背景和一个前景类别。

## 六、运行环境

- Python 3.10+
- `uv 0.11.17`
- Node.js 18+，仅开发或重新构建前端时需要
- MySQL 8.0 或 SQLite
- 可选 NVIDIA GPU / Apple MPS

安装 Python 依赖：

```bash
uv sync --frozen
```

构建前端：

```bash
cd frontend
npm ci
npm run build
```

生成目录：

```text
frontend/dist/
```

## 七、Docker 部署

### 构建前要求

Dockerfile 直接复制已构建的 `frontend/dist`，镜像内不会安装 Node：

```text
recognition/
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── backend/
└── frontend/dist/
```

修改前端源码后必须先执行：

```bash
cd frontend
npm ci
npm run build
```

### 启动

```bash
docker compose config
docker compose up -d --build
docker compose ps
```

访问：

```text
http://服务器IP:8000
```

应用容器启动时自动执行：

```bash
python manage.py migrate --noinput
python manage.py create_default_user
python manage.py runserver 0.0.0.0:8000 --noreload
```

### MySQL

Compose 使用 `mysql:8.0`：

```text
数据库：image_recognition
用户：ir_user
密码：ir_pass_2026
root 密码：root_pass_2026
应用连接地址：mysql:3306
```

### 数据目录

当前 Compose 将数据挂载到：

```text
/data/recognition/backend-data → /app/backend/data
/data/recognition/media        → /app/backend/media
/data/recognition/mysql        → /var/lib/mysql
```

需要提前保证 `/data` 有足够空间。

### GPU

Compose 使用 NVIDIA 设备预留。CUDA 主机需要：

```text
NVIDIA 驱动
NVIDIA Container Toolkit
Docker GPU runtime
```

检查：

```bash
docker compose exec app python -c \
"import torch; print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

当前训练任务不会自动把一个任务分散到多张 GPU。

### 镜像构建方式

Dockerfile 使用多阶段构建：

```text
dependencies 阶段
├── 安装 uv
├── uv sync --frozen
└── 生成 /opt/venv

runtime 阶段
├── 安装 OpenCV 等系统库
├── 复制 /opt/venv
├── 复制后端代码
└── 复制 frontend/dist
```

uv 下载缓存不进入最终镜像。CUDA 版 PyTorch 会使最终镜像达到数 GB。

## 八、本地开发

### SQLite

```bash
export IR_DB_ENGINE=sqlite

uv sync --frozen

cd backend
uv run python manage.py migrate
uv run python manage.py create_default_user
uv run python manage.py build_demo_dataset
uv run python manage.py runserver 8000
```

### MySQL

`backend/config/settings.py` 当前默认使用 SQLite（零配置演示）。使用 MySQL 时必须显式设置
`IR_DB_ENGINE=mysql`；容器内由 `docker-compose.yml` 注入该变量，因此双容器部署默认连 MySQL。
业务账号口令的默认值以 `settings.py` 和 `docker-compose.yml` 中的 `ir_pass_2026` 为准。

```bash
export IR_DB_ENGINE=mysql
export IR_DB_NAME=image_recognition
export IR_DB_USER=ir_user
export IR_DB_PASSWORD=ir_pass_2026
export IR_DB_HOST=127.0.0.1
export IR_DB_PORT=3306

cd backend
uv run python manage.py migrate
uv run python manage.py create_default_user
uv run python manage.py runserver 8000
```

已有 SQLite 数据迁移到 MySQL：

```bash
bash scripts/migrate_to_mysql.sh
```

### 前端开发

```bash
cd frontend
npm run dev
```

默认地址：

```text
http://localhost:5173
```

Vite 会将 `/api` 和 `/media` 代理到 `http://127.0.0.1:8000`。

可使用：

```bash
VITE_BACKEND=http://127.0.0.1:8500 npm run dev
```

## 九、默认账号

| 账号 | 密码 | 角色 |
| --- | --- | --- |
| admin | admin123 | 管理员 |
| student | 123456 | 普通用户 |

创建或重置：

```bash
python manage.py create_default_user
python manage.py create_default_user --reset
```

隐藏登录页演示账号提示：

```bash
export IR_SHOW_DEMO_ACCOUNT=0
```

该设置不会删除已有账号。

## 十、目录结构

```text
recognition/
├── backend/
│   ├── config/
│   ├── apps/recognition/
│   │   ├── views/
│   │   ├── management/commands/
│   │   └── migrations/
│   ├── ml/
│   ├── data/                  # 数据集、权重和缓存，不提交 Git
│   ├── media/                 # 识别图片，不提交 Git
│   └── manage.py
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   ├── components/
│   │   ├── layouts/
│   │   ├── router/
│   │   ├── store/
│   │   ├── styles/
│   │   ├── utils/
│   │   └── views/
│   ├── public/
│   ├── dist/                  # 构建产物，不提交 Git
│   ├── vite.config.js
│   └── package.json
├── docs/
├── scripts/
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── requirements.txt
```

## 十一、主要 API

所有业务接口前缀为 `/api/`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/auth/login/` | 登录 |
| POST | `/api/auth/logout/` | 退出 |
| GET/PATCH | `/api/auth/profile/` | 当前用户 |
| POST | `/api/auth/password/` | 修改密码 |
| GET | `/api/auth/config/` | 登录页配置 |
| GET/POST | `/api/users/` | 用户列表 / 创建 |
| PATCH/DELETE | `/api/users/{id}/` | 编辑 / 删除用户 |
| GET/POST | `/api/datasets/` | 数据集列表 / ZIP 上传 |
| POST | `/api/datasets/build-demo/` | 生成演示数据集 |
| GET | `/api/datasets/{id}/samples/` | 数据集样例 |
| GET/POST | `/api/training-runs/` | 任务列表 / 创建任务 |
| GET | `/api/training-runs/recognizable/` | 可用于识别的任务 |
| GET | `/api/training-runs/{id}/samples/` | 任务数据集样例 |
| GET | `/api/training-runs/{id}/progress/` | 训练进度 |
| GET | `/api/training-runs/{id}/log/` | 训练日志 |
| POST | `/api/training-runs/{id}/cancel/` | 中止训练 |
| GET | `/api/trained-models/` | 已训练模型 |
| POST | `/api/trained-models/{id}/activate/` | 激活默认模型 |
| POST | `/api/trained-models/{id}/evaluate/` | 重新评估 |
| GET | `/api/trained-models/{id}/download/` | 下载权重 |
| POST | `/api/recognize/` | 单图分类 |
| POST | `/api/recognize/batch/` | 批量识别 |
| POST | `/api/recognize/compare/` | 多模型对比 |
| GET | `/api/recognize/sample/` | 内置样例图 |
| GET | `/api/records/` | 识别历史，可加 `grouped=1` |
| GET | `/api/records/stats/` | 历史统计 |
| GET | `/api/records/options/` | 可用任务、结构和类别 |
| DELETE | `/api/records/{id}/` | 删除记录 |
| POST | `/api/records/clear/` | 清空记录 |

## 十二、Git 中不会保存的数据

以下内容被 `.gitignore` 忽略：

```text
.venv/
work/
backend/db.sqlite3
backend/data/
backend/media/
frontend/node_modules/
frontend/dist/
```

因此从 GitHub 克隆后需要：

1. 安装 Python 和前端依赖。
2. 重新构建 `frontend/dist`。
3. 创建数据库并执行迁移。
4. 重新上传数据集或生成演示数据。
5. 重新训练模型。

已有业务数据需要单独备份：

```text
backend/data/
backend/media/
MySQL 数据库
```

## 详细业务流程

### 1. 登录与权限

系统使用 DRF Token 认证。登录成功后，前端把 Token 和用户信息保存到浏览器，
Axios 会自动添加：

```http
Authorization: Token <token>
```

权限分为：

- 普通用户：查看看板、模型、识别、对比和识别历史。
- 管理员：额外拥有数据集成、训练任务、模型管理、删除识别记录和用户管理权限。

接口权限以后端校验为准，不能只通过隐藏前端按钮实现安全控制。

### 2. 数据集生命周期

```text
选择 ZIP
  ↓
上传到临时目录
  ↓
解压
  ↓
识别实际数据根目录
  ↓
按任务类型校验
  ↓
写入 Dataset
  ↓
扫描类别和样本统计
  ↓
供训练任务选择
```

上传接口只接受 `.zip`，默认限制为 500 MB。

数据根目录规则：

- 如果 ZIP 内只有一个顶层文件夹，该文件夹被视为数据集根目录。
- 如果 ZIP 内直接包含 `train/` 或类别目录，则解压目录直接作为根目录。
- 数据集名称必须唯一。
- 校验失败时，已经解压的数据会清理。

数据集表保存：

```text
名称、任务类型、说明、目录路径
类别数、类别名、类别分布
图片总数、训练数量、验证数量
```

### 3. 训练数据划分

#### 图片识别

- 有 `train/val` 或 `train/test`：使用固定划分。
- 只有类别目录：按 `val_split` 分层随机划分。

#### 目标检测

- 有 `images/val` 和 `labels/val`：使用固定划分。
- 只有训练集：图片与标注成对随机划分。

#### 语义分割

- 同时有 `images/val` 和 `masks/val`：使用固定划分。
- 只有 `images/train + masks/train`：图片与掩膜成对随机划分。

因此，固定划分数据不会被训练参数中的 `val_split` 再次切分。

### 4. 训练任务状态

```text
pending    排队中
running    训练中
success    已完成
failed     训练失败
canceled   已中止或提前停止
```

训练任务保存：

- 网络结构、识别功能、数据集。
- epochs、batch size、学习率、优化器、调度器。
- 输入尺寸、线程数、验证集比例、随机种子。
- 训练设备、数据增强、标签平滑、类别权重。
- 当前进度、当前 epoch、历史曲线和日志。
- 最终指标、耗时和错误信息。

训练完成后自动生成已训练模型。若该结构和功能下没有激活模型，或新模型指标更高，
新模型会自动设为默认模型。

### 5. 训练指标

图片识别：

```text
accuracy
macro precision / recall / F1
混淆矩阵
分类别指标
```

目标检测：

```text
mAP50
mAP50-95
precision
recall
```

语义分割：

```text
pixel accuracy
mean IoU
classification IoU
混淆矩阵
```

### 6. 训练设备

训练任务支持：

| 值 | 含义 |
| --- | --- |
| `gpu` / `cuda` | 使用 CUDA GPU |
| `cpu` | 使用 CPU |
| `mps` | Apple Silicon Metal |
| `auto` | 按 CUDA → MPS → CPU 自动选择 |

显式选择不可用的 GPU 或 MPS 会返回错误；`auto` 会降级到 CPU。

T4 等支持 FP16 的 GPU 在训练分类和分割任务时会启用 CUDA 混合精度。

### 7. 模型和权重

已训练模型保存：

```text
权重路径、网络结构、任务类型、数据集
类别列表、类别数、输入尺寸
验证指标、参数量、文件大小
是否激活
```

权重目录：

```text
backend/data/weights/<数据集名称>/
```

数据库保存相对路径，读取时由 `backend/apps/recognition/paths.py` 解析为绝对路径。

### 8. 单图与批量识别

单图识别：

```text
一张图片 + 一个已训练模型
```

批量识别：

```text
最多 20 张图片 + 一个已训练模型
```

单图和批量识别都会为每张图片写入 `PredictionRecord`，并保存图片副本。

分类推理当前固定使用 CPU；检测和分割推理可以接收 `device` 参数。

### 9. 多模型对比

对比约束：

```text
同一识别功能
同一数据集
2～6 个模型
每个模型都有已完成训练任务
权重文件存在
```

最佳模型选取：

- 分类：宏 F1，其次准确率。
- 检测：mAP50-95，其次 mAP50。
- 分割：mIoU。

检测实例匹配：

1. 以最佳模型的检测实例作为参考。
2. 按类别和 BBox IoU 一对一匹配。
3. 超过阈值的同类实例视为相同实例。
4. 高 IoU 但类别不同记为类别冲突。
5. 其他模型未匹配的检测框记为额外实例。

分割对比：

- 比较模型掩膜之间的像素一致率。
- 按类别计算 IoU。
- 最佳模型作为参考结果。

### 10. 识别批次

`PredictionRecord.group_id` 表示一次识别请求：

- 单图上传：通常一个批次一条结果。
- 批量识别：同一批次包含多张图片的结果。
- 多模型对比：同一张图片、多个模型共享一个 `group_id`。

识别历史增加 `grouped=1` 时，会按 `group_id` 聚合，而不是直接把每条模型结果
显示成重复图片。

### 11. 操作日志

操作日志不是后端审计表，而是当前浏览器会话日志：

```text
页面访问
API 开始、成功、失败
请求耗时
当前用户
错误信息
关键业务结果
```

日志保存在浏览器 `sessionStorage`，不会进入 MySQL、`work/` 或 GitHub。

## 数据模型关系

```text
Dataset
  └── TrainingRun
        └── TrainedModel
              └── PredictionRecord

User
  └── PredictionRecord
```

核心表：

| 表 | 内容 |
| --- | --- |
| `Dataset` | 数据集路径、任务类型、类别和样本统计 |
| `TrainingRun` | 训练配置、状态、日志、指标和产出模型 |
| `TrainedModel` | 权重、类别、输入尺寸和评估指标 |
| `PredictionRecord` | 识别批次、模型、图片、结果、置信度和耗时 |
| `User` | Django 用户和 Token |

## 配置参数

### Django

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DJANGO_DEBUG` | `1` | 开启开发错误页和可浏览 API |
| `DJANGO_SECRET_KEY` | 开发默认值 | 正式部署必须替换 |
| `IR_SHOW_DEMO_ACCOUNT` | `1` | 是否显示登录页演示账号提示 |

### 数据库

| 环境变量 | 默认值 |
| --- | --- |
| `IR_DB_ENGINE` | `mysql` |
| `IR_DB_NAME` | `image_recognition` |
| `IR_DB_USER` | `ir_user` |
| `IR_DB_PASSWORD` | `ir_pass_2026` |
| `IR_DB_HOST` | `127.0.0.1` |
| `IR_DB_PORT` | `3306` |

`IR_DB_ENGINE=sqlite` 时使用 `backend/db.sqlite3`。

### 数据和线程

| 环境变量 | 用途 |
| --- | --- |
| `IR_DATA_DIR` | 覆盖数据集、权重和上传临时目录的根位置 |
| `IR_TORCH_THREADS` | 覆盖 CPU 训练线程数 |

### 前端

| 环境变量 | 用途 |
| --- | --- |
| `VITE_BACKEND` | 仅 Vite 开发代理的后端地址 |

开发示例：

```bash
VITE_BACKEND=http://127.0.0.1:8500 npm run dev
```

该变量不会写入生产版 Axios 请求地址。生产版仍使用相对路径 `/api`。

## API 调用示例

### 登录

```bash
curl -X POST http://127.0.0.1:8000/api/auth/login/ \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"admin123"}'
```

保存返回的 Token：

```bash
TOKEN='登录返回的 token'
```

### 上传数据集

```bash
curl -X POST http://127.0.0.1:8000/api/datasets/ \
  -H "Authorization: Token $TOKEN" \
  -F 'name=我的分类数据集' \
  -F 'task_type=classification' \
  -F 'description=课程实验数据' \
  -F 'file=@dataset.zip'
```

### 创建训练任务

```bash
curl -X POST http://127.0.0.1:8000/api/training-runs/ \
  -H "Authorization: Token $TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "ResNet18 实验",
    "task_type": "classification",
    "architecture": "resnet18",
    "dataset": 1,
    "epochs": 10,
    "batch_size": 32,
    "learning_rate": 0.01,
    "weight_decay": 0.0001,
    "optimizer": "sgd",
    "scheduler": "cosine",
    "image_size": 64,
    "num_workers": 0,
    "val_split": 0.2,
    "label_smoothing": 0,
    "seed": 42,
    "device": "gpu",
    "augment": true,
    "max_batches_per_epoch": 0,
    "class_weighted_loss": false
  }'
```

### 查询可识别任务

```bash
curl -H "Authorization: Token $TOKEN" \
  'http://127.0.0.1:8000/api/training-runs/recognizable/?task_type=classification'
```

### 单图识别

```bash
curl -X POST http://127.0.0.1:8000/api/recognize/ \
  -H "Authorization: Token $TOKEN" \
  -F 'image=@test.jpg' \
  -F 'trained_model=1' \
  -F 'top_k=5'
```

### 批量识别

```bash
curl -X POST http://127.0.0.1:8000/api/recognize/batch/ \
  -H "Authorization: Token $TOKEN" \
  -F 'images=@one.jpg' \
  -F 'images=@two.jpg' \
  -F 'trained_model=1'
```

### 多模型对比

```bash
curl -X POST http://127.0.0.1:8000/api/recognize/compare/ \
  -H "Authorization: Token $TOKEN" \
  -F 'image=@test.jpg' \
  -F 'task_type=classification' \
  -F 'trained_models=1,2,3' \
  -F 'top_k=3'
```

### 识别历史

```bash
curl -G -H "Authorization: Token $TOKEN" \
  'http://127.0.0.1:8000/api/records/' \
  --data-urlencode 'grouped=1' \
  --data-urlencode 'task_type=classification' \
  --data-urlencode 'architecture=resnet18' \
  --data-urlencode 'training_run=1' \
  --data-urlencode 'label=cat' \
  --data-urlencode 'days=14'
```

## 部署检查清单

### 构建前

- [ ] 已执行 `npm ci && npm run build`
- [ ] `frontend/dist/index.html` 存在
- [ ] `frontend/dist/assets/` 存在
- [ ] `uv.lock` 与 `pyproject.toml` 存在
- [ ] 已确认 Docker Hub / GHCR 可以访问
- [ ] 已为 Docker 配置镜像加速或代理
- [ ] 已安装 NVIDIA Container Toolkit

### 数据目录

- [ ] `/data` 有足够空间
- [ ] `/data/recognition/backend-data` 可写
- [ ] `/data/recognition/media` 可写
- [ ] `/data/recognition/mysql` 可由 MySQL 容器使用

### 启动后

- [ ] `docker compose ps` 中 MySQL 为 healthy
- [ ] `docker compose ps` 中 app 正常运行
- [ ] `/api/health/` 返回成功
- [ ] 页面可以登录
- [ ] `torch.cuda.is_available()` 为 `True`
- [ ] `torch.cuda.device_count()` 与服务器 GPU 数一致

## 数据备份与恢复

### 必须备份

```text
MySQL 数据库
/data/recognition/backend-data
/data/recognition/media
frontend/dist
```

### 不需要备份

```text
.venv
frontend/node_modules
work/.uv-cache
Docker 构建缓存
```

数据库备份示例：

```bash
docker compose exec mysql mysqldump \
  -uir_user -pir_pass_2026 image_recognition \
  > recognition-db.sql
```

恢复时数据库必须为空或结构兼容：

```bash
docker compose exec -T mysql mysql \
  -uir_user -pir_pass_2026 image_recognition \
  < recognition-db.sql
```

文件备份：

```bash
tar -czf recognition-data.tar.gz \
  /data/recognition/backend-data \
  /data/recognition/media
```

只恢复数据库而不恢复模型权重和媒体图片，会导致模型下载、识别图片预览等接口失败。

## 故障排查

### `ModuleNotFoundError`

```bash
uv sync --frozen
uv run python backend/manage.py check
```

### `Access denied for user`

检查 Compose 和数据库中实际账号是否一致：

```bash
docker compose exec app env | grep IR_DB
docker compose logs mysql
```

MySQL 环境变量只在首次初始化空数据目录时创建账号。

### Docker Hub 拉取超时

检查：

```bash
curl -I --max-time 10 https://registry-1.docker.io/v2/
docker info | grep -A 5 -i 'Registry Mirrors'
```

需要配置 Docker daemon 镜像加速器、代理，或离线导入镜像。

### GPU 容器报 `could not select device driver`

```bash
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

### 页面 404 或 `COPY frontend/dist` 失败

```bash
cd frontend
npm ci
npm run build
test -f dist/index.html
```

### 识别历史中图片 404

数据库记录存在，但对应文件不在：

```text
/app/backend/media/uploads/
```

需要迁移原来的 `backend/media/`。

### 语义分割上传失败

检查：

- 掩膜是否为 `L` 或 `P` PNG。
- 图片与掩膜是否同名。
- 尺寸是否一致。
- 像素是否超过类别数。
- 是否把 `255` 当作无效像素没有转换。

### 大文件上传超时

前端默认 Axios 超时为 120 秒。VOC 等大 ZIP 在慢速网络下可能超时。
可缩小数据集、提高网络速度，或修改上传接口超时配置。

## 十三、测试

后端：

```bash
cd backend
IR_DB_ENGINE=sqlite uv run python manage.py test apps.recognition.tests ml -v 1
```

前端：

```bash
cd frontend
npm run build
```

Compose：

```bash
docker compose config
```

## 十四、已知限制

- 训练当前使用 Django 进程内线程，不是 Celery 独立任务队列。
- 多 GPU 服务器默认主要使用单张 GPU。
- 图片分类推理固定使用 CPU；检测和分割可以传递显式推理设备。
- 语义分割掩膜不能包含 `255` 等越界像素，公开数据集需要先转换。
- 大文件上传受前端 120 秒 Axios 超时和网络速度影响。
- `runserver` 适合课程演示，正式部署应使用 Gunicorn/Nginx。
- Docker Hub 网络受限时，需要配置镜像加速器、代理或离线导入镜像。
