"""Vectorized event selection cuts for ATLAS WW Opposite-Sign analysis using Uproot & Awkward Array.

Strictly follows the Signal Region (SR) selection criteria defined in Note/atlas_opposite_sign_ww.tex:
- Exactly 1 electron and 1 muon with opposite charge (e+- mu-+)
- Lepton pT > 27 GeV (both)
- Lepton |eta| < 2.47 (e, excl. crack 1.37-1.52), |eta| < 2.5 (mu)
- 3rd Lepton Veto: veto additional lepton with pT > 10 GeV
- Dilepton invariant mass m_emu > 80 GeV
- Missing transverse energy MET > 15 GeV
- Jet multiplicity: exactly 2 or 3 jets (pT > 25 GeV, |eta| < 4.5)
- b-jet veto: 0 b-jets (pT > 20 GeV, |eta| < 2.5, DL1r 85% WP)
- Lepton centrality: zeta > 0.5 (relative to the two leading jets in pT)
"""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import awkward as ak
import uproot

# Canonical cut stage labels
CUT_NAMES = [
    "Total",
    "Exactly 1e and 1mu (pT > 27 GeV)",
    "Opposite Charge (e+- mu-+)",
    "3rd Lepton Veto (pT > 10 GeV)",
    "Dilepton Mass (m_emu > 80 GeV)",
    "MET > 15 GeV",
    "Jet Multiplicity (N_jets in [2, 3])",
    "b-jet Veto (0 b-jets)",
    "Lepton Centrality (zeta > 0.5)",
]

DELPHES_BRANCHES = [
    "Electron.PT",
    "Electron.Eta",
    "Electron.Phi",
    "Electron.Charge",
    "Muon.PT",
    "Muon.Eta",
    "Muon.Phi",
    "Muon.Charge",
    "Jet.PT",
    "Jet.Eta",
    "Jet.Phi",
    "Jet.Mass",
    "Jet.BTag",
    "MissingET.MET",
    "MissingET.Phi",
]


def process_tree_cutflow(tree: uproot.TTree, entry_start: int | None = None, entry_stop: int | None = None) -> Dict[str, Any]:
    """Evaluates vectorized SR cutflow on a Delphes TTree.
    
    Returns a dictionary containing:
      - 'cut_counts': list of event counts surviving each step
      - 'cut_names': names of the cut steps
      - 'n_sr_2jet': events passing all SR cuts with exactly 2 jets
      - 'n_sr_3jet': events passing all SR cuts with exactly 3 jets
      - 'n_total': total events processed
    """
    # Read arrays
    arrays = tree.arrays(DELPHES_BRANCHES, entry_start=entry_start, entry_stop=entry_stop)
    n_events = len(arrays)
    if n_events == 0:
        return {
            "n_total": 0,
            "cut_counts": [0] * len(CUT_NAMES),
            "cut_names": CUT_NAMES,
            "n_sr_2jet": 0,
            "n_sr_3jet": 0,
        }

    # Step 0: Total
    m0_total = np.ones(n_events, dtype=bool)

    # 1. Electron & Muon selection
    # Electron: pT > 27, |eta| < 2.47, exclude crack [1.37, 1.52]
    elec_pt = arrays["Electron.PT"]
    elec_eta = arrays["Electron.Eta"]
    elec_abs_eta = np.abs(elec_eta)
    elec_in_crack = (elec_abs_eta > 1.37) & (elec_abs_eta < 1.52)
    elec_pass = (elec_pt > 27.0) & (elec_abs_eta < 2.47) & (~elec_in_crack)
    n_elec_pass = ak.num(elec_pt[elec_pass])

    # Muon: pT > 27, |eta| < 2.5
    muon_pt = arrays["Muon.PT"]
    muon_eta = arrays["Muon.Eta"]
    muon_abs_eta = np.abs(muon_eta)
    muon_pass = (muon_pt > 27.0) & (muon_abs_eta < 2.5)
    n_muon_pass = ak.num(muon_pt[muon_pass])

    # Step 1: Exactly 1 e and 1 mu
    m1_dilepton = m0_total & (n_elec_pass == 1) & (n_muon_pass == 1)

    # 2. Opposite charge: e+- mu-+
    # Safe indexing for events with exactly 1 passing electron and 1 passing muon
    elec_charge = ak.fill_none(ak.firsts(arrays["Electron.Charge"][elec_pass]), 0)
    muon_charge = ak.fill_none(ak.firsts(arrays["Muon.Charge"][muon_pass]), 0)
    is_opp_charge = (elec_charge * muon_charge) < 0
    m2_opp_charge = m1_dilepton & ak.to_numpy(is_opp_charge)

    # 3. Third lepton veto: no additional lepton with pT > 10 GeV
    # Additional electron: pT > 10, |eta| < 2.47
    elec_veto = (elec_pt > 10.0) & (elec_abs_eta < 2.47)
    n_elec_veto = ak.num(elec_pt[elec_veto])

    # Additional muon: pT > 10, |eta| < 2.5
    muon_veto = (muon_pt > 10.0) & (muon_abs_eta < 2.5)
    n_muon_veto = ak.num(muon_pt[muon_veto])

    # If event has exactly 1 selected electron and 1 selected muon, no third lepton means:
    # n_elec_veto == 1 and n_muon_veto == 1
    m3_third_veto = m2_opp_charge & (n_elec_veto == 1) & (n_muon_veto == 1)
    m3_third_veto = ak.to_numpy(m3_third_veto)

    # 4. Dilepton invariant mass: m_emu > 80 GeV
    e_pT = ak.fill_none(ak.firsts(elec_pt[elec_pass]), 0.0)
    e_eta = ak.fill_none(ak.firsts(elec_eta[elec_pass]), 0.0)
    e_phi = ak.fill_none(ak.firsts(arrays["Electron.Phi"][elec_pass]), 0.0)
    m_e = 0.000511

    mu_pT = ak.fill_none(ak.firsts(muon_pt[muon_pass]), 0.0)
    mu_eta = ak.fill_none(ak.firsts(muon_eta[muon_pass]), 0.0)
    mu_phi = ak.fill_none(ak.firsts(arrays["Muon.Phi"][muon_pass]), 0.0)
    m_mu = 0.10566

    e_px = e_pT * np.cos(e_phi)
    e_py = e_pT * np.sin(e_phi)
    e_pz = e_pT * np.sinh(e_eta)
    e_E = np.sqrt(m_e**2 + e_px**2 + e_py**2 + e_pz**2)

    mu_px = mu_pT * np.cos(mu_phi)
    mu_py = mu_pT * np.sin(mu_phi)
    mu_pz = mu_pT * np.sinh(mu_eta)
    mu_E = np.sqrt(m_mu**2 + mu_px**2 + mu_py**2 + mu_pz**2)

    tot_E = e_E + mu_E
    tot_px = e_px + mu_px
    tot_py = e_py + mu_py
    tot_pz = e_pz + mu_pz

    m_ll_sq = tot_E**2 - (tot_px**2 + tot_py**2 + tot_pz**2)
    m_ll = np.sqrt(np.maximum(ak.to_numpy(m_ll_sq), 0.0))

    m4_mll = m3_third_veto & (m_ll > 80.0)

    # 5. Missing transverse energy: MET > 15 GeV
    met_val = ak.fill_none(ak.firsts(arrays["MissingET.MET"]), 0.0)
    m5_met = m4_mll & (ak.to_numpy(met_val) > 15.0)

    # 6. Jet multiplicity: exactly 2 or 3 jets with pT > 25, |eta| < 4.5
    jet_pt = arrays["Jet.PT"]
    jet_eta = arrays["Jet.Eta"]
    jet_abs_eta = np.abs(jet_eta)
    jet_pass = (jet_pt > 25.0) & (jet_abs_eta < 4.5)
    n_jets = ak.to_numpy(ak.num(jet_pt[jet_pass]))

    m6_jets = m5_met & ((n_jets == 2) | (n_jets == 3))

    # 7. b-jet veto: 0 b-jets with pT > 20, |eta| < 2.5 (DL1r 85% WP, BTag bit 0)
    jet_btag = arrays["Jet.BTag"]
    bjet_pass = (jet_pt > 20.0) & (jet_abs_eta < 2.5) & ((jet_btag & 1) != 0)
    n_bjets = ak.to_numpy(ak.num(jet_pt[bjet_pass]))

    m7_bveto = m6_jets & (n_bjets == 0)

    # 8. Lepton centrality: zeta > 0.5
    # zeta = min( min(eta_l1, eta_l2) - min(eta_j1, eta_j2), max(eta_j1, eta_j2) - max(eta_l1, eta_l2) )
    # Extract leading two jets for each event
    pass_jets_eta = jet_eta[jet_pass]
    # Pad to at least 2 entries so indexing [:, 0] and [:, 1] never raises IndexError
    padded_jets_eta = ak.pad_none(pass_jets_eta, target=2)
    j1_eta = ak.fill_none(padded_jets_eta[:, 0], 0.0)
    j2_eta = ak.fill_none(padded_jets_eta[:, 1], 0.0)

    e_eta_arr = ak.to_numpy(e_eta)
    mu_eta_arr = ak.to_numpy(mu_eta)
    j1_eta_arr = ak.to_numpy(j1_eta)
    j2_eta_arr = ak.to_numpy(j2_eta)

    min_lep_eta = np.minimum(e_eta_arr, mu_eta_arr)
    max_lep_eta = np.maximum(e_eta_arr, mu_eta_arr)
    min_jet_eta = np.minimum(j1_eta_arr, j2_eta_arr)
    max_jet_eta = np.maximum(j1_eta_arr, j2_eta_arr)

    backward_margin = min_lep_eta - min_jet_eta
    forward_margin = max_jet_eta - max_lep_eta
    zeta = np.minimum(backward_margin, forward_margin)

    m8_centrality = m7_bveto & (zeta > 0.5)

    # Final SR breakdown by jet multiplicity
    m_sr_2jet = m8_centrality & (n_jets == 2)
    m_sr_3jet = m8_centrality & (n_jets == 3)

    masks = [
        m0_total,
        m1_dilepton,
        m2_opp_charge,
        m3_third_veto,
        m4_mll,
        m5_met,
        m6_jets,
        m7_bveto,
        m8_centrality,
    ]

    cut_counts = [int(np.sum(m)) for m in masks]

    return {
        "n_total": n_events,
        "cut_counts": cut_counts,
        "cut_names": CUT_NAMES,
        "n_sr_2jet": int(np.sum(m_sr_2jet)),
        "n_sr_3jet": int(np.sum(m_sr_3jet)),
    }
