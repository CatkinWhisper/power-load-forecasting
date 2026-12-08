# 基于 LSTM 的区域短期电力负荷预测系统

## 项目简介

以 PJM East 区域小时级负荷数据为对象，预测未来 24 小时逐小时负荷。
对比 LSTM、Prophet、XGBoost 三种模型，并通过累加式特征消融分析时序特征贡献。
系统采用 FastAPI + React 前后端分离架构。

## 截图

![系统界面](docs/figures/fig6-2_system.png)
![系统架构](docs/figures/architecture.png)

## 技术栈

- 后端：FastAPI、pandas 3.1、scikit-learn、PyTorch（LSTM）、XGBoost、Prophet
- 前端：React 19、Ant Design 6、Vite 8、ECharts 6

## 环境要求

- Python 3.11+（pandas 3.1 要求；开发与验证环境：Python 3.13）
- Node.js 20.19+ 或 22.12+（Vite 8 要求；开发与验证环境：Node.js 24）
- 无需 GPU

## 快速开始

### 1. 后端

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

仓库已包含训练好的模型与实验结果，可直接启动 API 演示。如需重跑数据处理或实验（需先将原始数据放到 `backend/data/raw/PJME_hourly.csv`，见下文「数据来源」），再执行：

```powershell
python scripts/prepare_data.py      # 生成特征表
python scripts/run_experiments.py   # 运行实验（约 40-90 分钟）
python scripts/make_figures.py      # 生成论文图表
uvicorn app.main:app --port 8000    # 启动 API
```

### 2. 前端

```powershell
cd frontend
npm install
npm run dev
```

访问 http://localhost:5173

### 3. 测试

```powershell
cd backend
pytest -v
```

> `tests/test_api.py` 依赖 `prepare_data.py` 与 `run_experiments.py` 生成的产物；尚未生成时可先运行上述脚本，或使用 `pytest -v --ignore=tests/test_api.py` 仅运行其余测试。

## 主要接口

- `GET /api/health`：健康检查
- `GET /api/overview/statistics`：数据概览统计
- `GET /api/overview/series`：负荷时间序列
- `GET /api/forecast?date=2018-03-15&model=lstm`：指定日期未来 24 小时预测（`lstm` / `xgb` / `prophet`）
- `GET /api/models`：可用预测模型列表
- `GET /api/comparison/metrics`：模型指标对比
- `GET /api/comparison/hourly`：分时段误差
- `GET /api/experiments/ablation`：特征消融结果（F0-F3）

## 目录说明

- `backend/src/`：数据处理、特征工程、模型、评估
- `backend/app/`：FastAPI 服务
- `backend/scripts/`：数据准备、实验、图表脚本
- `frontend/src/`：React 页面
- `docs/figures/`：论文图表与系统截图

## 模型与结果说明

- 仓库已包含训练好的模型（`backend/data/models/`，其中 XGBoost 模型约 24MB）、特征表（`backend/data/processed/`）与实验结果（`backend/results/`），**可直接启动 API 演示、无需重新训练**。
- 如需重训，运行 `python scripts/prepare_data.py` 与 `python scripts/run_experiments.py`（见上文「快速开始」），首次完整运行约 40–90 分钟。

## 数据来源

PJM Interconnection 小时级负荷数据，来源 Kaggle：https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption

**原始 CSV 未随仓库提交**。如需重跑 `prepare_data.py`，请自行从 Kaggle 下载并放到 `backend/data/raw/PJME_hourly.csv`。
