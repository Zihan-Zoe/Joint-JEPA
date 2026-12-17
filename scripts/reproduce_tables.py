#!/usr/bin/env python3
"""Print and verify all 6 paper tables directly from the archived JSON results in results/."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def load(rel: str) -> dict:
    return json.loads((RES / rel).read_text())


def main() -> None:
    print("=== TABLE 1 & 2: Main 4-Domain Joint-JEPA (N=300, Seed 42) ===")
    for env in ("tworoom", "cube", "pusht", "reacher"):
        jo = load(f"table1_table2_main_4envs/v76_joint_jepa_{env}_seed42.json")
        ji = load(f"table1_table2_main_4envs/v76_joint_jepa_iid_{env}_seed42.json")
        om = jo["open_and_unseen_masks"]
        print(
            f"  {env:8s} | Joint-iid 1Shot/CEM: {ji['cl_1shot']['sr']:5.1f}% / {ji['cl_cem']['sr']:5.1f}% "
            f"| Joint-orth 1Shot/CEM: {jo['cl_1shot']['sr']:5.1f}% / {jo['cl_cem']['sr']:5.1f}% "
            f"| InvR2={om['inv_net_impulse_r2']:.3f} | Infill={om['unseen_infill_u2_r2']:.3f} | ActSep={om['act_sep_ratio']:.2f}"
        )

    print("\n=== TABLE 3: Diagnosing & Curing Action Blindness (Reacher N=300) ===")
    cov = load("table3_action_blindness/reacher_joint_cov_kl_on_ub.json")
    sig = load("table3_action_blindness/reacher_joint_sigreg_on_ub.json")
    r_iid = load("table3_action_blindness/v74_official_sigreg_random_only_seed42.json")
    r_orth = load("table3_action_blindness/v74_orth_sigreg_random_only_seed42.json")
    print(f"  Joint Cov/KL Reg on [u;b]     | ActSep={cov['open_loop_and_geometry']['counterfactual']['act_sep_ratio']:.3f} | CEM={cov['closed_loop']['suite1a_cem']['sr']:.1f}%")
    print(f"  Joint SIGReg on [u;b]         | ActSep={sig['open_loop_and_geometry']['counterfactual']['act_sep_ratio']:.3f} | CEM={sig['closed_loop']['suite1a_cem']['sr']:.1f}%")
    print(f"  Pure i.i.d. Random (iid SIG)  | ActSep={r_iid['emergence']['act_sep_ratio']:.3f} | CEM={r_iid['closed_loop']['cem_1a']['sr']:.1f}%")
    print(f"  Pure i.i.d. Random (orth SIG) | ActSep={r_orth['emergence']['act_sep_ratio']:.3f} | CEM={r_orth['closed_loop']['cem_1a']['sr']:.1f}%")

    print("\n=== TABLE 4a: FluidRowing-NS & BallInCup Physics + OOD (N=300) ===")
    v77a = load("table4_fluid_ballincup_ood.json")
    for dom in ("fluid", "ballincup"):
        for tag, r in v77a[dom].items():
            summary = " | ".join(f"{k}={v['sr']:.1f}%" for k, v in r["closed_loop"].items())
            print(f"  {dom:10s} {tag:10s} | {summary}")

    print("\n=== TABLE 4b: Preplay 1B / S2 OOD & Unseen Block-Backward ===")
    v77b = load("table4_preplay_ood_unseen_bwd.json")
    for env in ("tworoom", "cube", "pusht", "reacher"):
        jo = v77b[env]["joint_orth"]
        fo = v77b[env]["fwd_orth"]
        bwd = f"u0={jo['open_physics']['unseen_bwd_u0_r2']:+.3f}/u1={jo['open_physics']['unseen_bwd_u1_r2']:+.3f}"
        print(
            f"  {env:8s} | Fwd={ {k: v['sr'] for k, v in fo['closed_loop'].items()} } "
            f"| Joint={ {k: v['sr'] for k, v in jo['closed_loop'].items()} } | UnseenBwd({bwd})"
        )

    print("\n=== TABLE 5: End-to-End From-Scratch Raw-Pixel ViT-Tiny (N=300) ===")
    v78_tr = load("table5_pixel_vit_tworoom.json")
    v78_bc = load("table5_pixel_vit_ballincup.json")
    tr_l = v78_tr["tworoom"]["lewm"]["cem"]
    tr_j = v78_tr["tworoom"]["pixel_joint_jepa"]
    bc_l = v78_bc["ballincup"]["lewm_v64b_sameckpt"]["pure_cem"]
    bc_j = v78_bc["ballincup"]["pixel_joint_jepa"]
    print(
        f"  TwoRoom  | Official LeWM (18.03M) CEM: {tr_l['sr']:5.1f}% ({tr_l['dist_px']}px, {tr_l['wall_s']}s) "
        f"| Pixel Joint-JEPA (8.15M) 1Shot/CEM: {tr_j['1shot']['sr']:5.1f}% ({tr_j['1shot']['wall_s']}s) / {tr_j['cem']['sr']:5.1f}%"
    )
    print(
        f"  BallInCup| Official LeWM (18.03M) CEM: {bc_l['sr']:5.1f}% ({bc_l['wall_s']}s) "
        f"| Pixel Joint-JEPA (8.15M) 1Shot/CEM: {bc_j['1shot']['sr']:5.1f}% ({bc_j['1shot']['ball_cm']}cm) / {bc_j['cem']['sr']:5.1f}% ({bc_j['cem']['ball_cm']}cm)"
    )


if __name__ == "__main__":
    main()
