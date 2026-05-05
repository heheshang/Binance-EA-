"""
Phase2 进度报告脚本 — 汇总当前优化状态

用法: python scripts/progress_report.py [--symbol BTCUSDT]
"""
import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


def load_phase2_report(symbol: str) -> dict | None:
    report_path = ROOT / "data" / "optimization_reports" / f"phase2_report_{symbol}.json"
    if report_path.exists():
        with open(report_path) as f:
            return json.load(f)
    return None


def load_best_params(symbol: str) -> dict | None:
    params_path = ROOT / "data" / "optimization_reports" / f"best_params_{symbol}.yaml"
    if params_path.exists():
        import yaml
        with open(params_path) as f:
            return yaml.safe_load(f)
    return None


def format_report(symbols=None):
    if symbols is None:
        symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]

    lines = []
    lines.append("📊 **Phase2 优化进度报告**")
    lines.append(f"🕐 {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")

    for sym in symbols:
        report = load_phase2_report(sym)
        lines.append(f"─── {sym} ───")

        if report is None:
            lines.append("❌ 未运行 Phase2 优化")
            lines.append("")
            continue

        lines.append(f"✅ 已完成 | 🕐 {report.get('timestamp', 'N/A')}")
        lines.append(f"⏱ 耗时: {report.get('total_time_s', 0):.0f}s")

        # 准确率对比
        baseline = report.get("baseline", {})
        ensemble = report.get("ensemble", {})
        hpo = report.get("hpo", {})

        base_acc = baseline.get("test_accuracy", 0)
        ens_acc = ensemble.get("test_accuracy", 0)
        hpo_val_acc = hpo.get("best_val_accuracy", 0)

        lines.append(f"  • 基准准确率:     {base_acc:.2%}")
        lines.append(f"  • HPO 验证准确率: {hpo_val_acc:.2%}")
        lines.append(f"  • 集成测试准确率: {ens_acc:.2%}")

        # CV 结果
        cv_base = report.get("cv_baseline", {})
        cv_opt = report.get("cv_optimized", {})
        lines.append(f"  • CV (基准):  {cv_base.get('mean_accuracy', 0):.2%} ± {cv_base.get('std_accuracy', 0):.2%}")
        lines.append(f"  • CV (优化):  {cv_opt.get('mean_accuracy', 0):.2%} ± {cv_opt.get('std_accuracy', 0):.2%}")

        # 特征
        fs = report.get("feature_selection", {})
        lines.append(f"  • 特征: {fs.get('original_count', 0)} → {fs.get('after_correlation', 0)}")

        # 集成模型
        lines.append(f"  • 集成: {ensemble.get('n_models', 0)} 模型, 平均 {ensemble.get('mean_val_accuracy', 0):.2%}")

        lines.append("")

    # 下一步建议
    lines.append("**📋 下一步建议:**")
    lines.append("")

    all_done = all(load_phase2_report(s) is not None for s in symbols)
    if not all_done:
        remaining = [s for s in symbols if load_phase2_report(s) is None]
        lines.append(f"🔴 未完成: {', '.join(remaining)}")
        lines.append(f"   运行: `python scripts/phase2_full_optimize.py --symbol SYMBOL`")
        lines.append("")

    lines.append("1. **Phase3 策略增强** — 多时间框架过滤 + 空头偏置参数")
    lines.append("2. **Phase4 风控升级** — Kelly 仓位 + 波动率调整")
    lines.append("3. **Phase5 生产准备** — 通知系统 + 自动重训 + 模拟交易验证")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Phase2 进度报告")
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "BNBUSDT"])
    parser.add_argument("--save", action="store_true", help="保存到文件")
    args = parser.parse_args()

    report = format_report(args.symbols)
    print(report)

    if args.save:
        out_path = ROOT / "data" / "optimization_reports" / "latest_report.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(report)
        print(f"\n✅ 已保存: {out_path}")


if __name__ == "__main__":
    main()
