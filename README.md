# WPF RNN vs ARIMA (SDWPF)

## Reproduce (Windows)

1. Create venv & install
    ```bat
    python -m venv .venv
    .\.venv\Scripts\activate
    pip install -r requirements.txt
    ````
2. Put parquet

    * data/raw/sdwpf_2001_2112_full.parquet

3. Run all

    ```bat
    run_all.bat
    ```

4. Outputs:
    * outputs/processed/  (farm series & splits)
    * outputs/datasets/   (npz datasets)
    * outputs/runs/       (metrics/preds)
    * outputs/report/     (report.md + figures)



## 项目结构

### 项目根目录

- `README.md`
  项目说明文档：本文档。
- `requirements.txt`
  运行项目所需的环境
- `run_all.bat`
  Windows 一键运行脚本：把多个步骤串起来（预处理→数据集→训练/评估→生成报告）。

------

### `configs/`

- `exp_farm.yaml`
  主配置文件：定义输入输出路径、时间窗口参数（L/H/频率）、模型超参（GRU/LSTM/ARIMA）、以及后续扩展所需的参数。

------

### `data/raw/`

- `sdwpf_2001_2112_full.parquet`
  原始数据(未上传到Github上)

------

### `outputs/`（全部是输出结果，不用改）

#### `outputs/processed/`：风场级中间结果

这些文件由 `src/preprocess_farm.py` 生成。

- `farm_series.parquet`
  全量风场级时间序列（按时间聚合后的结果），通常包含：
  - `Tmstamp`
  - `P_farm`（风场总功率/聚合功率）
  - `valid_ratio`、`is_valid_time`（评估掩码相关）
  - 以及你构造的风场级气象均值/方向均值等特征
- `farm_train.parquet` / `farm_val.parquet` / `farm_test.parquet`
  对 `farm_series` 按时间切分得到的 train/val/test 序列（用于后续滑窗造样本）。
- `meta.yaml`
  预处理阶段的元信息：例如 `valid_time_ratio`、列信息、统计量等，用于记录本次处理的“数据概况”。

------

#### `outputs/datasets/`：滑窗监督学习数据（NPZ）

这些文件由 `src/make_dataset_farm.py` 生成。
核心作用：把风场级序列变成深度学习可直接读的 `(X, y, mask)`。

##### 1）带 tag 的数据集文件（消融实验用）

- `farm_train_<tag>.npz / farm_val_<tag>.npz / farm_test_<tag>.npz`
  每个 npz 一般含：

  - `X`：形状 `(样本数, L, 特征维)`
  - `y`：形状 `(样本数, H)`（raw 量纲）
  - `y_scaled`：缩放后的 y（训练更稳）
  - `mask`：形状 `(样本数, H)`（只在可评估点算指标）
  - `t0`：每个样本对应的预测起点时间戳
  - `scale`：缩放因子（p99.5）

  你目前有这些 tag：

  - `base`：P_farm_in + 气象均值 + 时间 + valid_ratio
  - `no_meteo`：去掉气象均值
  - `no_time`：去掉时间特征
  - `no_valid_ratio`：去掉 valid_ratio
  - `no_pf_in`：去掉历史功率输入（P_farm_in）

- `farm_train.npz / farm_val.npz / farm_test.npz`
  这是**默认（无 tag）**版本的数据集，通常是你最早阶段用的那套（或旧配置）。现在消融主要用带 tag 的版本。

##### 2）元信息与缩放参数

- `dataset_meta_<tag>.yaml`（以及 `dataset_meta.yaml`）
  记录该数据集版本的参数与特征列：L、H、特征名列表、tag 开关等，方便复现实验并避免“我忘了当时用的哪些特征”。
- `scaler_<tag>.npz`（以及 `scaler.npz`）
  保存缩放参数（例如 p99.5），训练/反缩放预测会用到，保证 train/val/test 一致尺度。

------

#### `outputs/runs/`：模型运行结果（指标+预测+汇总）

这里是每次模型跑完输出的结果。你所有对比表/图基本都来自这里。

##### 根目录下的汇总文件（由评估脚本生成）

- `summary_test.yaml`
  汇总：persistence_strict / arima / gru 等的总体指标（raw）。
- `summary_test_detail.yaml`
  含 per-horizon 的 `mae_h / rmse_h / score_h` 数组（逐步长指标）。
- `summary_test_overall.csv`
  每个模型一行（overall MAE/RMSE/Score），用于报告表格。
- `summary_test_detail.csv`
  每个模型 × 每个 horizon 一行（方便画图）。
- `ablation_gru_test_overall.csv`
  消融实验汇总（每个 tag 一行 overall 指标）。
- `ablation_gru_test_detail.csv`
  消融实验逐 horizon 指标（每个 tag × horizon）。
- `compare_models_overall.csv` / `compare_models_detail.csv` / `compare_models_overall.yaml`
  用于 GRU vs LSTM（或更多模型）对比的汇总输出。

##### 每个模型的子目录（由训练/基线脚本生成）

- `runs/persistence/metrics_test.yaml`
  persistence sanity 版本的 test 指标（早期用于验证流程）。

- `runs/persistence_strict/metrics_test.yaml`
  strict persistence 的 test 指标（对齐最严格的基线）。

- `runs/arima/metrics_test.yaml` + `pred_test.npz`
  ARIMA 的 test 指标与预测。注意 ARIMA 因拟合失败会导致有效点更少，所以它的 mask 覆盖可能不同。

- `runs/gru*/`（很多个）

  - `best.pt`：验证集最优权重（early stopping 保存）
  - `metrics_test.yaml`：测试指标（注意训练脚本里可能是 scaled 指标，但最终 raw 指标一般用 `pred_test.npz` 重新算）
  - `pred_test.npz`：保存 y/yhat/mask（通常 y/yhat 是 raw 量纲，方便统一比较）

  后缀含义：

  - `gru/`：旧的默认 GRU 版本（无 tag）
  - `gru_base/`：消融 tag=base
  - `gru_no_meteo/`：去掉气象均值
  - `gru_no_pf_in/`：去掉历史功率输入（验证其重要性）
  - `gru_no_time/`：去掉时间特征
  - `gru_no_valid_ratio/`：去掉 valid_ratio

- `runs/lstm_no_meteo/`

  - `best.pt / metrics_test.yaml / pred_test.npz`
    LSTM 在 no_meteo 设置下的训练结果与预测，用于和 GRU 对比。

------

#### `outputs/report/`：自动报告（Markdown）

这些由 `src/make_report_md.py` 生成：

- `report.md`
  自动汇总的实验报告（Markdown版），会把 overall 表、消融表、对比表写进去。
- `fig_score_h.png`
  分预测步长的 Score 曲线图（通常 persistence vs best model）。
- `fig_ablation.png`
  消融实验柱状图（tag vs Score）。

------

### `src/`：源码与脚本

#### 基线与统计模型

- `baseline_persistence.py`
  persistence（sanity）基线：用于快速验证评估链路能跑通。
- `baseline_persistence_strict.py`
  strict persistence：更严谨的基线口径（对齐 t0、mask）。
- `baseline_arima.py`
  ARIMA 滚动拟合预测脚本，输出 metrics/pred。

#### 数据检查与预处理

- `check_data.py`
  检查原始 parquet 的字段、时间范围、缺失、负值等。
- `preprocess_farm.py`
  机组级 → 风场级聚合、清洗、切分、写 meta；生成 `outputs/processed/*`。

#### 数据集的创建

- `make_dataset_farm.py`
  把 `processed` 里的 farm_train/val/test 序列滑窗成 `datasets/*.npz`；
  也支持 tag + 消融开关（用来生成 base/no_meteo/no_time/...）。
- `farm_dataset.py`
  通用工具模块：
  - `masked_mae_rmse`（你所有评估脚本/训练脚本都依赖）
  - 可能还包含窗口构造、mask 处理等函数（核心“协议”在这里）。

#### 训练

- `train_gru.py`
  训练 GRU，多步预测，保存 best.pt + pred_test.npz。
- `train_lstm.py`
  训练 LSTM，和 GRU 结构一致用于公平对比。

#### 评估/汇总/导出

- `eval_summary_test.py`
  汇总多个模型总体指标到 `summary_test.yaml`。
- `eval_horizon_detail.py`
  生成 per-horizon 指标（score_h 等）到 yaml。
- `export_horizon_csv.py`
  把 per-horizon yaml 导出成 csv）。
- `eval_ablation_gru.py`
  汇总消融实验各 tag 指标到 ablation csv。
- `eval_compare_preds.py`
  对比多个 pred_test.npz（比如 gru_no_meteo vs lstm_no_meteo）并导出 compare csv/yaml。

#### 报告生成

- `make_report_md.py`
  自动读取 runs 里的 csv，生成 report.md 和图。

------

### `src/__pycache__/`

- `farm_dataset.cpython-313.pyc`
  Python 自动生成的缓存文件



