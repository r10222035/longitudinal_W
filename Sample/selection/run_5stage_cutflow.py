#!/usr/bin/env python3
"""
5-Stage Cutflow Benchmark for Same-Sign WW VBS Analysis.
Evaluates 100,000 events per physical process strictly adhering to
the selection criteria specified in Note/same_sign_ww_wrap/main.tex:

  Stage 0: Total events (100,000)
  Stage 1: Same-sign dilepton identification (N_lep == 2, same charge, pT > 27, eta cuts, crack veto)
  Stage 2: Dilepton mass & Z-veto (m_ll > 20 GeV; for ee: |eta_e| < 1.37 and |m_ee - m_Z| > 15 GeV)
  Stage 3: Missing transverse momentum (MET > 30 GeV)
  Stage 4: Tagging jets & b-jet veto (N_jet >= 2, pT(j1) > 65, pT(j2) > 35, 0 b-jets with pT > 20, |eta| < 2.5)
  Stage 5: VBS dijet topology (m_jj > 500 GeV, |Delta y_jj| > 2.0)
"""

from __future__ import annotations
import os
import sys
import time
import json
import concurrent.futures
from pathlib import Path

# Fix CPyCppyy warning if running in conda environment
conda_prefix = os.environ.get("CONDA_PREFIX", "")
if conda_prefix:
    os.environ["CPPYY_API_PATH"] = f"{conda_prefix}/include/CPyCppyy"

import ROOT

DELPHES_SO = "/datagpunas-1/fyhsieh/conda/envs/ROOT/lib/libDelphes.so"
if os.path.exists(DELPHES_SO):
    ROOT.gSystem.Load(DELPHES_SO)

Z_MASS = 91.1876
Z_VETO_WINDOW = 15.0

STAGE_NAMES = [
    "Initial events",
    "Same-sign dilepton identification",
    "Dilepton mass and Z-veto",
    "Missing transverse momentum",
    "Tagging jets and b-jet veto",
    "VBS dijet topology (SR)",
]


def _is_in_electron_crack(eta: float) -> bool:
    return 1.37 < abs(eta) < 1.52


def _build_sr_leptons(event):
    leptons = []
    # Electrons: pT > 27, |eta| < 2.47, exclude crack [1.37, 1.52]
    for e in event.Electron:
        if e.PT > 27.0 and abs(e.Eta) < 2.47:
            if _is_in_electron_crack(e.Eta):
                continue
            vec = ROOT.TLorentzVector()
            vec.SetPtEtaPhiM(e.PT, e.Eta, e.Phi, 0.000511)
            leptons.append({"p4": vec, "charge": e.Charge, "flavor": "e"})

    # Muons: pT > 27, |eta| < 2.5
    for m in event.Muon:
        if m.PT > 27.0 and abs(m.Eta) < 2.5:
            vec = ROOT.TLorentzVector()
            vec.SetPtEtaPhiM(m.PT, m.Eta, m.Phi, 0.10566)
            leptons.append({"p4": vec, "charge": m.Charge, "flavor": "mu"})

    leptons.sort(key=lambda x: x["p4"].Pt(), reverse=True)
    return leptons


def _build_sr_jets(event):
    jets = []
    for j in event.Jet:
        if abs(j.Eta) < 4.5 and j.PT > 25.0:
            vec = ROOT.TLorentzVector()
            vec.SetPtEtaPhiM(j.PT, j.Eta, j.Phi, j.Mass)
            btag = bool(j.BTag) if hasattr(j, "BTag") else False
            jets.append({"p4": vec, "btag": btag})

    jets.sort(key=lambda x: x["p4"].Pt(), reverse=True)
    return jets


def _has_btagged_veto_jet(event):
    for j in event.Jet:
        if j.PT > 20.0 and abs(j.Eta) < 2.5:
            if bool(j.BTag) if hasattr(j, "BTag") else False:
                return True
    return False


def eval_event_stage(event) -> int:
    """
    Evaluates the event and returns the highest stage passed (0 to 5).
    0: Only initial event
    1: Passes Stage 1 (Same-sign dilepton)
    2: Passes Stage 2 (m_ll > 20 & Z-veto)
    3: Passes Stage 3 (MET > 30)
    4: Passes Stage 4 (Tagging jets & b-veto)
    5: Passes Stage 5 (VBS dijet topology)
    """
    # Stage 1: Same-sign dilepton identification
    leptons = _build_sr_leptons(event)
    if len(leptons) != 2:
        return 0
    l1, l2 = leptons[0], leptons[1]
    if l1["charge"] != l2["charge"]:
        return 0

    # Stage 2: Dilepton mass & Z-veto
    ll_p4 = l1["p4"] + l2["p4"]
    if ll_p4.M() <= 20.0:
        return 1
    is_ee = (l1["flavor"] == "e" and l2["flavor"] == "e")
    if is_ee:
        if abs(l1["p4"].Eta()) >= 1.37 or abs(l2["p4"].Eta()) >= 1.37:
            return 1
        if abs(ll_p4.M() - Z_MASS) <= Z_VETO_WINDOW:
            return 1

    # Stage 3: Missing transverse momentum
    if event.MissingET.GetSize() == 0:
        return 2
    met = event.MissingET[0]
    if met.MET <= 30.0:
        return 2

    # Stage 4: Tagging jets & b-jet veto
    jet_objs = _build_sr_jets(event)
    if len(jet_objs) < 2:
        return 3
    if _has_btagged_veto_jet(event):
        return 3
    j1, j2 = jet_objs[0]["p4"], jet_objs[1]["p4"]
    if j1.Pt() <= 65.0 or j2.Pt() <= 35.0:
        return 3

    # Stage 5: VBS dijet topology
    m_jj = (j1 + j2).M()
    if m_jj <= 500.0:
        return 4
    if abs(j1.Rapidity() - j2.Rapidity()) <= 2.0:
        return 4

    return 5



def _process_chunk(root_path: str, start: int, end: int) -> list[int]:
    """Processes entry range [start, end) and returns counts per stage."""
    # Ensure libDelphes.so is loaded in worker process
    if os.path.exists(DELPHES_SO):
        ROOT.gSystem.Load(DELPHES_SO)

    f = ROOT.TFile.Open(root_path)
    if not f or f.IsZombie():
        raise RuntimeError(f"Cannot open ROOT file: {root_path}")
    tree = f.Get("Delphes")
    if not tree:
        f.Close()
        raise RuntimeError(f"Delphes tree not found in {root_path}")

    # counts[s] counts how many events passed at least Stage s (s = 0..5)
    counts = [0] * 6
    for i in range(start, end):
        tree.GetEntry(i)
        highest_stage = eval_event_stage(tree)
        for s in range(highest_stage + 1):
            counts[s] += 1

    f.Close()
    return counts


def analyze_sample(root_path: str, max_events: int = 100000, n_workers: int = 16) -> dict:
    f = ROOT.TFile.Open(root_path)
    tree = f.Get("Delphes")
    total_in_tree = int(tree.GetEntries()) if tree else 0
    f.Close()

    n_to_process = min(total_in_tree, max_events)
    chunk_size = max(1, n_to_process // n_workers)
    tasks = []
    for c in range(n_workers):
        start = c * chunk_size
        end = (c + 1) * chunk_size if c < n_workers - 1 else n_to_process
        tasks.append((root_path, start, end))

    print(f"  -> Processing {n_to_process:,} events across {n_workers} chunks...")
    t0 = time.time()
    total_counts = [0] * 6

    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_process_chunk, r, s, e) for r, s, e in tasks]
        for fut in concurrent.futures.as_completed(futures):
            chunk_counts = fut.result()
            for s in range(6):
                total_counts[s] += chunk_counts[s]

    elapsed = time.time() - t0
    print(f"  ✓ Finished in {elapsed:.2f}s ({n_to_process / elapsed:.0f} ev/s)")
    return {
        "n_processed": n_to_process,
        "elapsed_sec": elapsed,
        "counts": total_counts,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="5-Stage Cutflow Benchmark for Same-Sign WW")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker threads")
    parser.add_argument("--events", type=int, default=100000, help="Max events per process")
    parser.add_argument("--output-json", type=str, default="Sample/selection_results/cutflow_5stage_100k.json",
                        help="Path to output JSON")
    args = parser.parse_args()

    base_dir = "/data05-4/fyhsieh/public/vbs_project/MG_sample/amd"

    # Define the 7 processes: 4 for Table 1, 3 for Table 2
    samples = {
        # Table 1: Unpolarized Signal & Backgrounds
        "EW_WWjj": f"{base_dir}/WWjj_EW/WWjj_EW_10001.root",
        "QCD_WWjj": f"{base_dir}/WWjj_QCD/WWjj_QCD_10001.root",
        "EW_WZjj": f"{base_dir}/WZjj_EW/WZjj_EW_10001.root",
        "QCD_WZjj": f"{base_dir}/WZjj_QCD/WZjj_QCD_10001.root",
        # Table 2: Polarized Signals in WW-cmf
        "LL_cmf": f"{base_dir}/WWjj_EW-LL-WW_cmf/WWjj_EW-LL-WW_cmf_10001.root",
        "LT_cmf": f"{base_dir}/WWjj_EW-LT-WW_cmf/WWjj_EW-LT-WW_cmf_10001.root",
        "TT_cmf": f"{base_dir}/WWjj_EW-TT-WW_cmf/WWjj_EW-TT-WW_cmf_10001.root",
    }

    results = {}
    print("=" * 70)
    print("🚀 Starting 5-Stage Selection Cutflow Benchmark (100,000 events/sample)")
    print(f"   Workers: {args.workers}")
    print("=" * 70)

    for name, path in samples.items():
        print(f"\n[{name}] Input: {path}")
        if not os.path.exists(path):
            print(f"  ❌ ERROR: File not found: {path}")
            continue
        res = analyze_sample(path, max_events=args.events, n_workers=args.workers)
        results[name] = res

    # Ensure output dir exists
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Saved full results to {out_path}")

    # Print Summary Tables
    print("\n" + "=" * 90)
    print("📊 TABLE 1: Unpolarized Signal and Backgrounds (100,000 events)")
    print("=" * 90)
    header = f"{'Selection Stage':<38} | {'EW WWjj':>10} | {'QCD WWjj':>10} | {'EW WZjj':>10} | {'QCD WZjj':>10}"
    print(header)
    print("-" * len(header))
    for s_idx, s_name in enumerate(STAGE_NAMES):
        c_ew_ww = results.get("EW_WWjj", {}).get("counts", [0]*6)[s_idx]
        c_qcd_ww = results.get("QCD_WWjj", {}).get("counts", [0]*6)[s_idx]
        c_ew_wz = results.get("EW_WZjj", {}).get("counts", [0]*6)[s_idx]
        c_qcd_wz = results.get("QCD_WZjj", {}).get("counts", [0]*6)[s_idx]
        print(f"{s_name:<38} | {c_ew_ww:>10,d} | {c_qcd_ww:>10,d} | {c_ew_wz:>10,d} | {c_qcd_wz:>10,d}")

    print("\n" + "=" * 80)
    print("📊 TABLE 2: Polarized Signals in WW-cmf (100,000 events)")
    print("=" * 80)
    header2 = f"{'Selection Stage':<38} | {'W_L W_L jj':>10} | {'W_L W_T jj':>10} | {'W_T W_T jj':>10}"
    print(header2)
    print("-" * len(header2))
    for s_idx, s_name in enumerate(STAGE_NAMES):
        c_ll = results.get("LL_cmf", {}).get("counts", [0]*6)[s_idx]
        c_lt = results.get("LT_cmf", {}).get("counts", [0]*6)[s_idx]
        c_tt = results.get("TT_cmf", {}).get("counts", [0]*6)[s_idx]
        print(f"{s_name:<38} | {c_ll:>10,d} | {c_lt:>10,d} | {c_tt:>10,d}")

    print("=" * 80)


if __name__ == "__main__":
    main()
