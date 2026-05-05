# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## 📋 项目概览

**Binance AI 量化交易系统 v2** - 基于 LightGBM 的机器学习驱动加密货币量化交易系统

- **核心范式**: AI + 传统技术指标融合策略
- **预测目标**: 未来4小时价格方向（UP / DOWN / FLAT）
- **特征维度**: 50+ 工程化特征
- **风控系统**: 多层级自适应风控

---

## 🏛️ 架构总览

```
入口 → 数据 → 特征 → 模型 → 策略 → 回测/执行 → 可视化
  │      │      │      │      │        │          │
  └── main.py  │      │      │        │          └── src/web/dashboard.py
         └── src/data/binance_data.py  │        │
                └── src/features/technical.py  │
                       └── src/models/predictor.py
                              └── src/strategy/strategy.py
                                    └── src/backtest/engine.py
                                          └── src/execution/trader.py
```

### 核心模块与职责

| 模块 | 文件 | 核心职责 | 修改时注意 |
|------|------|---------|-----------|
| **数据层** | `src/data/binance_data.py` | K线获取、代理、缓存 | 修改时确保 `fetch_klines()` 返回 DataFrame 格式一致 |
| **特征层** | `src/features/technical.py` | 50+ 特征计算、动态目标 | 新增特征需同步更新 `PricePredictor._get_feature_cols()` |
| **AI模型** | `src/models/predictor.py` | LightGBM 训练/预测、模型持久化 | 新增参数需同步 `config/config.yaml` |
| **策略层** | `src/strategy/strategy.py` | 市场状态识别、信号融合、风控规则 | 修改风控逻辑需同时更新回测引擎 |
| **回测引擎** | `src/backtest/engine.py` | 逐K线模拟、绩效统计 | 修改需确保与策略层接口兼容 |
| **执行层** | `src/execution/trader.py` | 模拟/实盘交易连接 | 新增交易所需保持接口统一 |
| **Web层** | `src/web/dashboard.py` | 实时监控面板 | 新增图表需同步前端模板 |

---

## 🔧 常用命令

### 核心运行命令

```bash
# ========== 基础运行模式 ==========

# 运行回测（最常用，验证策略效果）
python main.py --mode backtest

# 模拟交易（Paper Trading）
python main.py --mode paper

# 启动 Web 监控面板 (http://127.0.0.1:8888)
python main.py --mode web

# 仅训练模型
python main.py --mode train

# ========== 自定义参数 ==========

# 指定配置文件
python main.py --mode backtest --config config/my_config.yaml

# 指定 Web 端口
python main.py --mode web --port 9999

# 详细日志输出
python main.py --mode backtest --log-level DEBUG
```

### 开发与调试

```bash
# 查看当前环境依赖
pip list | grep -E "lightgbm|pandas|ccxt|ta"

# 单独运行数据获取测试
python -c "from src.data.binance_data import BinanceDataFetcher; import asyncio; import yaml; cfg=yaml.safe_load(open('config/config.yaml')); print(asyncio.run(BinanceDataFetcher(cfg).fetch_klines(limit=100)).shape)"

# 单独测试特征工程
python -c "from src.features.technical import FeatureEngineer; print('FeatureEngineer loaded')"

# 清理缓存数据
rm -f data/historical/*.csv data/models/*.pkl
```

---

## ⚙️ 配置与数据

### 关键配置位置

| 配置项 | 文件路径 | 说明 |
|--------|---------|------|
| **全局配置** | `config/config.yaml` | API密钥、交易参数、模型超参 |
| **K线缓存** | `data/historical/*.csv` | 自动缓存，无需重复下载 |
| **训练模型** | `data/models/*.pkl` | 训练好的 LightGBM 模型文件 |
| **回测结果** | `data/backtest_results/*.csv` | 权益曲线、交易记录 |

### 配置修改原则

1. **修改交易参数**: 编辑 `config/config.yaml` → `strategy` 区块
2. **修改模型超参**: 编辑 `config/config.yaml` → `model.lightgbm` 区块
3. **新增配置项**: 需在对应模块 `__init__` 中添加读取逻辑
4. **敏感信息**: 绝不提交 API Key 到 Git（已在 `.gitignore` 保护）

---

## 🧠 数据流与关键约定

### 数据管道约定

```
原始K线 (OHLCV)
    ↓
FeatureEngineer.compute_all() → 50+ 特征列
    ↓
PricePredictor.predict() → 新增预测列:
    - prediction: UP/DOWN/FLAT
    - pred_confidence: 0~1
    - pred_up_proba / pred_down_proba / pred_flat_proba
    - signal_strength: -1~1
    ↓
Strategy.evaluate_signal() → 最终决策 {action, reason, position_size}
```

### 重要接口规范

```python
# 特征工程输入输出
Input:  DataFrame with [open, high, low, close, volume]
Output: DataFrame with 50+ feature columns

# AI预测输入输出
Input:  DataFrame with features
Output: DataFrame with [prediction, pred_confidence, ...]

# 策略评估输入
Input:  df (最近200根K线), ai_signal, positions, pnl
Output: {action: BUY|SELL|HOLD, reason: str, position_size: float}
```

---

## 📊 代码修改影响范围

| 修改模块 | 需要同步验证的模块 | 验证方式 |
|---------|-------------------|---------|
| `technical.py` 新增特征 | `predictor.py` | 运行 `--mode train` 检查特征数 |
| `predictor.py` 修改预测 | `strategy.py`, `engine.py` | 运行完整回测 |
| `strategy.py` 调整风控 | `engine.py` | 检查回测交易数是否合理 |
| `binance_data.py` | 所有模块 | 验证 DataFrame 列名是否一致 |

---

## ⚠️ 注意事项

### 数据安全

- 绝不提交 `config/config.yaml` 中的真实 API Key
- 所有模型和数据文件都在 `.gitignore` 中
- 实盘前务必在测试网充分验证

### 开发陷阱

1. **未来信息泄露**: 特征工程绝对不能使用 `shift(-n)` 未来数据
2. **回测过拟合**: 避免针对特定历史数据优化参数
3. **时序划分**: 训练集必须是更早的数据，测试集必须是最新数据
4. **浮点数精度**: 仓位计算使用 `round(quantity, 6)` 避免精度问题

---

*此文件为 Claude Code 项目上下文指南，最后更新: 2026*
