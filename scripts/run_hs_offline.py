"""
离线运行硫酸预测：用导出的历史数据"回放"，不需要连生产库。

    # 假装现在是 2026-04-08 14:00，跑一次
    python scripts/run_hs_offline.py --as-of "2026-04-08 14:00"

    # 回放一段时间，每分钟一次，上一次输出作为下一次的 last_hs（与线上一致）
    python scripts/run_hs_offline.py --start "2026-04-08 14:00" --end "2026-04-08 16:00"
"""
import argparse

import pandas as pd

from wastewater_copilot.config import PROJECT_ROOT, Settings
from wastewater_copilot.data import make_data_source
from wastewater_copilot.hs import HsParams, HsPredictor
from wastewater_copilot.hs.service import DEFAULT_MODEL
from wastewater_copilot.sinks import DryRunSink


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--ph-target", type=float, help="默认取 .env 中的 COPILOT_PH_TARGET")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    settings = Settings.from_env()
    source = make_data_source(settings)
    predictor = HsPredictor(source, settings.model_dir / args.model)
    params = HsParams(ph_target=args.ph_target if args.ph_target is not None else settings.ph_target)
    lo, hi = source.time_range()
    print(f"数据源: {settings.data_source}，可用时间 {lo} ~ {hi}")

    if args.start:
        times = pd.date_range(args.start, args.end, freq="1min")
        rows, last_hs = [], None
        for t in times:
            d = predictor.predict(params, last_hs=last_hs, as_of=t)
            last_hs = d.final_hs_per
            rows.append(d.to_dict())
        out = pd.DataFrame(rows).drop(columns="trace")
        path = PROJECT_ROOT / "outputs" / f"hs_replay_{times[0]:%Y%m%d_%H%M}.csv"
        path.parent.mkdir(exist_ok=True)
        out.to_csv(path, index=False, encoding="utf-8-sig")
        print(out[["time", "in1_ph", "pred_hs_per", "after_band", "final_hs_per"]].to_string(index=False))
        print(f"\n已保存 {path}")
    else:
        d = predictor.predict(params, as_of=pd.Timestamp(args.as_of) if args.as_of else None)
        print(f"\n[{d.time}] 最终吨水药耗 {d.final_hs_per}（投加流量 {d.hs_flow} L/h）\n决策轨迹：")
        for i, step in enumerate(d.trace, 1):
            print(f"  {i}. {step}")
        DryRunSink().publish_hs(d)


if __name__ == "__main__":
    main()
