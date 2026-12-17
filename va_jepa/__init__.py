"""VA-JEPA: Masked Video–Action Joint-Embedding Prediction."""

from va_jepa.masks import (
    make_forward_block_mask,
    make_inverse_block_mask,
    make_planning_block_mask,
    make_unseen_backward_mask,
    make_unseen_infill_mask,
    sample_block_span_masks,
)
from va_jepa.metrics import effective_rank, eval_counterfactual_actsep, fit_ridge_probe
from va_jepa.model import ForwardOnlyJEPA, VAJEPABlock, PixelVAJEPA, va_jepa_loss
from va_jepa.planner import plan_1shot, plan_forward_cem, plan_joint_cem, plan_pixel_joint
from va_jepa.sigreg import FlexibleSIGReg, measure_sigreg_estimator_variance

__all__ = [
    "FlexibleSIGReg",
    "ForwardOnlyJEPA",
    "VAJEPABlock",
    "PixelVAJEPA",
    "effective_rank",
    "eval_counterfactual_actsep",
    "fit_ridge_probe",
    "va_jepa_loss",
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
