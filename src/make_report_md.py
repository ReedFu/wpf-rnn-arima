import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "nan"
    return f"{x:.{nd}f}"


def df_to_md_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    if len(df) > max_rows:
        df = df.head(max_rows)
    return df.to_markdown(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="outputs/runs")
    ap.add_argument("--out_dir", default="outputs/report")
    ap.add_argument("--title", default="Wind Power Forecasting Report (Farm-level)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    # --- load files (skip if missing) ---
    paths = {
        "summary_overall": run_dir / "summary_test_overall.csv",
        "summary_detail": run_dir / "summary_test_detail.csv",
        "ablation_overall": run_dir / "ablation_gru_test_overall.csv",
        "ablation_detail": run_dir / "ablation_gru_test_detail.csv",
        "compare_overall": run_dir / "compare_models_overall.csv",
        "compare_detail": run_dir / "compare_models_detail.csv",
    }

    dfs = {}
    for k, p in paths.items():
        if p.exists():
            dfs[k] = pd.read_csv(p)
        else:
            dfs[k] = None

    # --- best model selection (from compare_overall if present; else from summary_overall) ---
    best_model = None
    best_score = None
    if dfs["compare_overall"] is not None and len(dfs["compare_overall"]) > 0:
        d = dfs["compare_overall"].sort_values("score")
        best_model = d.iloc[0]["model"]
        best_score = float(d.iloc[0]["score"])
    elif dfs["summary_overall"] is not None and len(dfs["summary_overall"]) > 0:
        d = dfs["summary_overall"].sort_values("score")
        best_model = d.iloc[0]["model"]
        best_score = float(d.iloc[0]["score"])

    # --- write report.md ---
    report_path = out_dir / "report.md"

    lines = []
    lines.append(f"# {args.title}\n")
    lines.append("## 1. 实验设置\n")
    lines.append("- 任务：风场级短期功率预测（P_farm），滑窗输入 L=36（6小时），预测 H=6（1小时）。\n")
    lines.append("- 指标：Masked MAE / RMSE / Score=(MAE+RMSE)/2，mask 由 `is_valid_time` 生成。\n")
    lines.append("- 说明：本报告自动从 `outputs/runs/*.csv` 汇总生成。\n")

    lines.append("## 2. 总体对比（Test, raw 量纲）\n")
    if dfs["summary_overall"] is not None:
        lines.append(df_to_md_table(dfs["summary_overall"].sort_values("score")) + "\n")
    else:
        lines.append("> 未找到 summary_test_overall.csv，请先运行 export_horizon_csv.py\n\n")

    if best_model is not None:
        lines.append(f"**当前最佳（按 Score 最小）：{best_model}（Score={fmt(best_score, 3)}）**\n\n")

    lines.append("## 3. 分预测步长对比（per-horizon, raw 量纲）\n")
    if dfs["summary_detail"] is not None:
        # 只展示 score（更直观）
        pivot = dfs["summary_detail"].pivot_table(
            index="horizon_minutes", columns="model", values="score", aggfunc="mean"
        ).reset_index()
        lines.append("### 3.1 Score @ horizon(minutes)\n")
        lines.append(df_to_md_table(pivot) + "\n")
    else:
        lines.append("> 未找到 summary_test_detail.csv，请先运行 export_horizon_csv.py\n\n")

    lines.append("## 4. 消融实验（GRU features ablation, raw 量纲）\n")
    if dfs["ablation_overall"] is not None:
        lines.append(df_to_md_table(dfs["ablation_overall"].sort_values("score")) + "\n")
        # 简要结论（自动提取最差/最好）
        d = dfs["ablation_overall"].sort_values("score")
        best_tag = d.iloc[0]["tag"]
        worst_tag = d.iloc[-1]["tag"]
        lines.append(f"- 最好配置：`{best_tag}`\n")
        lines.append(f"- 最差配置：`{worst_tag}`\n\n")
    else:
        lines.append("> 未找到 ablation_gru_test_overall.csv，请先完成第 10 步消融汇总\n\n")

    lines.append("## 5. GRU vs LSTM（raw 量纲）\n")
    if dfs["compare_overall"] is not None:
        lines.append(df_to_md_table(dfs["compare_overall"].sort_values("score")) + "\n")
    else:
        lines.append("> 未找到 compare_models_overall.csv，请先运行 eval_compare_preds.py\n\n")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] saved {report_path}")

    # --- optional figures (matplotlib) ---
    # 只有在用户环境有 matplotlib 时才画（你 requirements 里有）
    try:
        import matplotlib.pyplot as plt

        # fig 1: score-horizon for persistence_strict + best of compare (if available)
        if dfs["summary_detail"] is not None:
            sd = dfs["summary_detail"].copy()
            # pick two models to plot: persistence_strict + best_model (if exists)
            keep = ["persistence_strict"]
            if best_model is not None and best_model not in keep:
                keep.append(best_model)
            sd = sd[sd["model"].isin(keep)]

            fig1 = out_dir / "fig_score_h.png"
            for m in keep:
                dd = sd[sd["model"] == m].sort_values("horizon_minutes")
                if len(dd) == 0:
                    continue
                plt.plot(dd["horizon_minutes"], dd["score"], marker="o", label=m)
            plt.xlabel("Horizon (minutes)")
            plt.ylabel("Score (raw)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(fig1, dpi=160)
            plt.close()
            print(f"[OK] saved {fig1}")

        # fig 2: ablation bar (overall score)
        if dfs["ablation_overall"] is not None:
            ao = dfs["ablation_overall"].sort_values("score")
            fig2 = out_dir / "fig_ablation.png"
            plt.figure()
            plt.bar(ao["tag"].astype(str), ao["score"].astype(float))
            plt.ylabel("Score (raw)")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.savefig(fig2, dpi=160)
            plt.close()
            print(f"[OK] saved {fig2}")

    except Exception as e:
        print(f"[WARN] skip figures due to: {e}")


if __name__ == "__main__":
    main()
