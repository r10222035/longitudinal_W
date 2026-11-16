#!/usr/bin/env python3
"""Execute vectorized cutflow for ATLAS WW Opposite-Sign (OS) analysis on Delphes ROOT files.

Usage:
    python Sample/selection/run_ww_os_cutflow.py \\
        --ew-root /path/to/WW_OS_EW_inclusive.root \\
        --top-root /path/to/ttbar_dilepton.root \\
        --qcd-root /path/to/WW_OS_QCD.root \\
        --lumi 140.0
"""

from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

# Ensure local module path resolution
_SELECTION_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SELECTION_DIR.parent.parent
if str(_SELECTION_DIR) not in sys.path:
    sys.path.insert(0, str(_SELECTION_DIR))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import uproot
import awkward as ak
from core.ww_os_uproot import CUT_NAMES, process_tree_cutflow

# Generator cross sections from MadGraph5 run cards (pb)
XSEC_MAP = {
    "WW_OS_EW_inclusive": 0.01280,  # ~12.80 fb
    "ttbar_dilepton": 6.540,        # ~6540 fb
    "WW_OS_QCD": 0.3648,            # ~364.8 fb
}

# ATLAS Table 2 reference yields (L = 140 fb^-1)
ATLAS_REF = {
    "WW_OS_EW_inclusive": {"2jet": 158, "3jet": 54, "total": 212, "unc": 30},
    "ttbar_dilepton": {"2jet": 2394, "3jet": 1625, "total": 4019, "unc": 231},
    "WW_OS_QCD": {"2jet": 1214, "3jet": 514, "total": 1728, "unc": 283},
}


def analyze_channel(name: str, file_paths: List[str], xsec_pb: float, lumi_fb: float) -> Dict[str, Any]:
    """Processes ROOT files for a specific channel and computes cutflow statistics."""
    total_events = 0
    total_cut_counts = [0] * len(CUT_NAMES)
    total_sr_2jet = 0
    total_sr_3jet = 0

    t0 = time.time()
    for fp in file_paths:
        if not os.path.isfile(fp):
            print(f"⚠️  警告: 找不到檔案 {fp}，略過。")
            continue
        try:
            with uproot.open(fp) as f:
                if "Delphes" not in f:
                    print(f"⚠️  警告: {fp} 中未包含 'Delphes' Tree，略過。")
                    continue
                tree = f["Delphes"]
                res = process_tree_cutflow(tree)

            total_events += res["n_total"]
            for i in range(len(CUT_NAMES)):
                total_cut_counts[i] += res["cut_counts"][i]
            total_sr_2jet += res["n_sr_2jet"]
            total_sr_3jet += res["n_sr_3jet"]
        except Exception as e:
            print(f"❌ 讀取 {fp} 失敗: {e}")

    elapsed = time.time() - t0
    
    # Efficiency calculation
    lumi_pb = lumi_fb * 1000.0  # 1 fb^-1 = 1000 pb^-1
    steps_data = []
    prev_count = total_events

    for i, cname in enumerate(CUT_NAMES):
        count = total_cut_counts[i]
        step_eff = (count / prev_count * 100.0) if prev_count > 0 else 0.0
        cumul_eff = (count / total_events * 100.0) if total_events > 0 else 0.0
        raw_yield = (count / total_events) * xsec_pb * lumi_pb if total_events > 0 else 0.0
        
        steps_data.append({
            "step": i,
            "name": cname,
            "count": count,
            "step_eff_pct": step_eff,
            "cumul_eff_pct": cumul_eff,
            "raw_expected": raw_yield,
        })
        prev_count = count

    final_sr_count = total_cut_counts[-1]
    sr_eff = final_sr_count / total_events if total_events > 0 else 0.0
    raw_sr_yield = sr_eff * xsec_pb * lumi_pb
    raw_2jet_yield = (total_sr_2jet / total_events) * xsec_pb * lumi_pb if total_events > 0 else 0.0
    raw_3jet_yield = (total_sr_3jet / total_events) * xsec_pb * lumi_pb if total_events > 0 else 0.0

    # Tau cascade scale factor (Signal only: 11% cascade from W -> tau -> l)
    tau_scale = 1.0 / (1.0 - 0.11) if "EW" in name else 1.0
    adj_sr_yield = raw_sr_yield * tau_scale
    adj_2jet_yield = raw_2jet_yield * tau_scale
    adj_3jet_yield = raw_3jet_yield * tau_scale

    return {
        "channel": name,
        "xsec_pb": xsec_pb,
        "n_files": len(file_paths),
        "total_events": total_events,
        "elapsed_sec": elapsed,
        "steps": steps_data,
        "sr_count": final_sr_count,
        "sr_2jet_count": total_sr_2jet,
        "sr_3jet_count": total_sr_3jet,
        "sr_eff_pct": sr_eff * 100.0,
        "raw_sr_yield": raw_sr_yield,
        "raw_2jet_yield": raw_2jet_yield,
        "raw_3jet_yield": raw_3jet_yield,
        "adj_sr_yield": adj_sr_yield,
        "adj_2jet_yield": adj_2jet_yield,
        "adj_3jet_yield": adj_3jet_yield,
    }


def print_cutflow_table(res: Dict[str, Any], lumi_fb: float):
    """Prints a beautiful markdown table of the cutflow for a single channel."""
    ch = res["channel"]
    n_tot = res["total_events"]
    xsec = res["xsec_pb"]
    print("\n" + "=" * 90)
    print(f"📊 通道 Cutflow 統計: {ch}")
    print(f"   輸入事例數: {n_tot:,} | 截面: {xsec} pb | 積分亮度: {lumi_fb} fb^-1 | 費時: {res['elapsed_sec']:.2f}s")
    print("=" * 90)
    print(f"{'步驟名稱':<36} | {'通過數 (Events)':<15} | {'步驟邊際效率':<12} | {'累積效率':<10} | {'預期事例 (Raw)':<14}")
    print("-" * 90)
    for s in res["steps"]:
        print(f"{s['name']:<36} | {s['count']:>15,d} | {s['step_eff_pct']:>11.2f}% | {s['cumul_eff_pct']:>9.3f}% | {s['raw_expected']:>14.2f}")
    print("-" * 90)


def print_summary_comparison(results: List[Dict[str, Any]], lumi_fb: float):
    """Prints summary comparison against ATLAS Table 2 reference."""
    print("\n" + "#" * 105)
    print(f"🎯 信號區 (Signal Region) 產額對比彙整 (L = {lumi_fb} fb^-1)")
    print("#" * 105)
    print(f"{'物理過程 (Process)':<20} | {'截面 (pb)':<9} | {'SR 累積效率':<11} | {'原始預期 (Raw)':<15} | {'含tau推估 (+11%)':<17} | {'ATLAS 標稱水準 (Table 2)':<24}")
    print("-" * 105)

    for r in results:
        ch = r["channel"]
        xsec = f"{r['xsec_pb']:.4f}"
        eff = f"{r['sr_eff_pct']:.3f}%"
        raw_str = f"{r['raw_sr_yield']:.1f} (2j:{r['raw_2jet_yield']:.1f}, 3j:{r['raw_3jet_yield']:.1f})"
        if "EW" in ch:
            adj_str = f"{r['adj_sr_yield']:.1f} (2j:{r['adj_2jet_yield']:.1f}, 3j:{r['adj_3jet_yield']:.1f})"
        else:
            adj_str = "--- (無tau修正)"
        
        ref = ATLAS_REF.get(ch, {})
        if ref:
            ref_str = f"{ref['total']} ± {ref['unc']} (2j:{ref['2jet']}, 3j:{ref['3jet']})"
        else:
            ref_str = "N/A"

        print(f"{ch:<20} | {xsec:<9} | {eff:<11} | {raw_str:<15} | {adj_str:<17} | {ref_str:<24}")

    print("-" * 105)
    print("💡 說明：")
    print("  1. '原始預期 (Raw)' 為 MadGraph 直接輕子衰變 (W -> e nu, mu nu) 模擬之結果。")
    print("  2. '含tau推估' 係依論文標記乘上 1 / (1 - 0.11) ≈ 1.124 之級聯 tau 貢獻，用於精確核對 ATLAS 總量。")
    print("  3. 產額細分為 2-jet 與 3-jet 類別，直接對標 ATLAS 論文 Table 2。")
    print("#" * 105 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Run ATLAS WW OS Cutflow Analysis on Delphes ROOT files.")
    parser.add_argument("--ew-root", type=str, nargs="+", default=[],
                        help="Path(s) or glob pattern for WW_OS_EW_inclusive ROOT files.")
    parser.add_argument("--top-root", type=str, nargs="+", default=[],
                        help="Path(s) or glob pattern for ttbar_dilepton ROOT files.")
    parser.add_argument("--qcd-root", type=str, nargs="+", default=[],
                        help="Path(s) or glob pattern for WW_OS_QCD ROOT files.")
    parser.add_argument("--sample-dir", type=str, default="",
                        help="Auto-discover all samples under specified directory (e.g., /datagpunas-1/fyhsieh/vbs_project/MG_sample/amd).")
    parser.add_argument("--lumi", type=float, default=140.0,
                        help="Integrated luminosity in fb^-1. Default: 140.0")
    parser.add_argument("--output-json", type=str, default="cutflow_summary.json",
                        help="Path to save output JSON cutflow summary.")
    return parser.parse_args()


def resolve_file_list(arg_list: List[str]) -> List[str]:
    files = []
    for item in arg_list:
        if "*" in item or "?" in item:
            files.extend(glob.glob(item))
        else:
            files.append(item)
    return sorted(list(set(files)))


def main():
    args = parse_args()

    channels = {}
    if args.sample_dir and os.path.isdir(args.sample_dir):
        sdir = Path(args.sample_dir)
        channels["WW_OS_EW_inclusive"] = sorted(glob.glob(str(sdir / "WW_OS_EW_inclusive" / "*.root")))
        channels["ttbar_dilepton"] = sorted(glob.glob(str(sdir / "ttbar_dilepton" / "*.root")))
        channels["WW_OS_QCD"] = sorted(glob.glob(str(sdir / "WW_OS_QCD" / "*.root")))
    else:
        if args.ew_root:
            channels["WW_OS_EW_inclusive"] = resolve_file_list(args.ew_root)
        if args.top_root:
            channels["ttbar_dilepton"] = resolve_file_list(args.top_root)
        if args.qcd_root:
            channels["WW_OS_QCD"] = resolve_file_list(args.qcd_root)

    if not any(channels.values()):
        print("❌ 錯誤: 未提供任何有效 ROOT 輸入檔。請使用 --ew-root, --top-root, --qcd-root 或 --sample-dir。")
        sys.exit(1)

    print(f"🚀 開始執行 ATLAS WW 異號 (Opposite-Sign) 向量化 Cutflow 統計 [引擎: Uproot]...")
    print(f"   積分亮度: {args.lumi} fb^-1")
    for ch, flist in channels.items():
        print(f"   • {ch}: {len(flist)} 個 ROOT 檔案")

    results = []
    for ch, flist in channels.items():
        if not flist:
            continue
        xsec = XSEC_MAP.get(ch, 1.0)
        res = analyze_channel(ch, flist, xsec, args.lumi)
        results.append(res)
        print_cutflow_table(res, args.lumi)

    print_summary_comparison(results, args.lumi)

    # Save JSON summary
    out_json = Path(args.output_json)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "lumi_fb": args.lumi,
            "results": results,
        }, f, indent=2)
    print(f"💾 統計數據已成功輸出至: {out_json.resolve()}")


if __name__ == "__main__":
    main()
