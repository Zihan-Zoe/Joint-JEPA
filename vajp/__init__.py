"""Masked Video–Action Prediction."""

from vajp.masks import (
    make_forward_block_mask,
    make_inverse_block_mask,
    make_planning_block_mask,
    make_unseen_backward_mask,
    make_unseen_infill_mask,
    sample_block_span_masks,
)
from vajp.metrics import effective_rank, eval_counterfactual_actsep, fit_ridge_probe
from vajp.model import ForwardOnlyPredictor, VAJPBlock, PixelVAJP, vajp_loss
from vajp.planner import plan_1shot, plan_forward_cem, plan_joint_cem, plan_pixel_joint
from vajp.sigreg import FlexibleSIGReg, measure_sigreg_estimator_variance

__all__ = [
    "FlexibleSIGReg",
    "ForwardOnlyPredictor",
    "VAJPBlock",
    "PixelVAJP",
    "effective_rank",
    "eval_counterfactual_actsep",
    "fit_ridge_probe",
    "vajp_loss",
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
