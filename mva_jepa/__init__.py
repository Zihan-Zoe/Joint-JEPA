"""MVA-JEPA: Masked Video–Action Joint-Embedding Prediction."""

from mva_jepa.masks import (
    make_forward_block_mask,
    make_inverse_block_mask,
    make_planning_block_mask,
    make_unseen_backward_mask,
    make_unseen_infill_mask,
    sample_block_span_masks,
)
from mva_jepa.metrics import effective_rank, eval_counterfactual_actsep, fit_ridge_probe
from mva_jepa.model import ForwardOnlyJEPA, MVAJEPABlock, PixelMVAJEPA, mva_jepa_loss
from mva_jepa.planner import plan_1shot, plan_forward_cem, plan_joint_cem, plan_pixel_joint
from mva_jepa.sigreg import FlexibleSIGReg, measure_sigreg_estimator_variance

__all__ = [
    "FlexibleSIGReg",
    "ForwardOnlyJEPA",
    "MVAJEPABlock",
    "PixelMVAJEPA",
    "effective_rank",
    "eval_counterfactual_actsep",
    "fit_ridge_probe",
    "mva_jepa_loss",
    "make_forward_block_mask",
    "make_inverse_block_mask",
    "make_planning_block_mask",
    "make_unseen_backward_mask",
    "make_unseen_infill_mask",
    "measure_sigreg_estimator_variance",
    "plan_1shot",
    "plan_forward_cem",
    "plan_joint_cem",
    "plan_pixel_joint",
    "sample_block_span_masks",
]
