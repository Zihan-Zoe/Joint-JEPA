# Archived Benchmark JSON Results

Every file in this folder maps directly to a table in the paper (*MVA-JEPA: Masked Video–Action Joint-Embedding Prediction*) and can be verified via:

```bash
python scripts/reproduce_tables.py
```

| File / Folder | Paper Table | Description |
| :--- | :---: | :--- |
| `table1_table2_main_4envs/` | Tables 1 & 2 | 4 official domains (`TwoRoom`, `3D Cube`, `Push-T`, `Reacher`), `MVA-JEPA` (`i.i.d.` & `Orth-SIGReg`) |
| `table3_action_blindness/` | Table 3 | Action-Blindness diagnosis (`Joint Cov/KL Reg on [u;b]`, `Joint SIGReg on [u;b]`, pure i.i.d. random masking) |
| `table4_fluid_ballincup_ood.json` | Tables 2 & 4 | `FluidRowing-NS` (zero-dye 2D Navier–Stokes + moving camera + visual OOD) & `BallInCup` (moving camera + physics OOD) |
| `table4_preplay_ood_unseen_bwd.json` | Tables 2 & 4 | Hard 1B & invisible-obstacle S2 OOD suites + boundary-exposed Unseen Block-Backward audit across 4 core domains |
| `table5_pixel_vit_tworoom.json` | Table 5 | End-to-end from-scratch raw-pixel `ViT-Tiny`: `Pixel MVA-JEPA` (`8.15M`) vs. Official `LeWM` (`18.03M`) on `TwoRoom` |
| `table5_pixel_vit_ballincup.json` | Table 5 | End-to-end from-scratch raw-pixel `ViT-Tiny`: `Pixel MVA-JEPA` (`8.15M`) vs. Official `LeWM` (`18.03M`) on `BallInCup` |
| `table6_orth_sigreg_audit/` | Table 6 | Single-variable `Orth-SIGReg` vs. `i.i.d. SIGReg` projection slope ($M \in \{4,16,64,256,512,1024\}$) & 5-domain audit |
