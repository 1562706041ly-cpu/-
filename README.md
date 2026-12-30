# v1 Baseline & Ablation Audit

Branch: `experiment/v1-baseline-ablation-audit`

Current status: **registration draft committed; formal smoke test and full run are not yet authorized**.

Registration: [register_v1_baseline_ablation.md](register_v1_baseline_ablation.md)

## Freeze blockers before smoke

1. Confirm the existing source-only MSP classifier implementation (architecture, training protocol, calibration and inference interface). Do not improvise a classifier after seeing results.
2. Confirm covariance regularization for Mahalanobis using source-only data and freeze its numerical fallback.
3. Implement/test the sample-level unknown-cluster handoff for A3 without using T_eval labels. T_adapt must define the unknown candidate clusters; T_eval assignment must use a frozen label-free rule.
4. Confirm the common K0=10 over-segmentation and rho_s merge interface is callable for B0/B1/B2 and A3.
5. Add explicit label-access separation: prediction code must not load `ya` or `ye`; evaluation loads labels only after predictions/configuration are frozen.

## Smoke policy

Use one previously inspected centrifugal-pump development run only. Smoke checks are for code path, preprocessing equality, deterministic outputs, metric calculations, and label isolation. Do not inspect or report performance metrics, and do not use smoke output to tune thresholds.

After blockers are resolved, commit code hashes and smoke logs, update registration status to frozen, then run the complete three-device × three-seed audit in one batch.
