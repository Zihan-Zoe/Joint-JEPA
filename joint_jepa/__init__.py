"""Joint-JEPA: Rethinking World Models as Multimodal Predictive Learning."""

from joint_jepa.masks import (
    make_forward_block_mask,
    make_inverse_block_mask,
    make_planning_block_mask,
    make_unseen_backward_mask,
    make_unseen_infill_mask,
    sample_block_span_masks,
)
from joint_jepa.metrics import effective_rank, eval_counterfactual_actsep, fit_ridge_probe
from joint_jepa.model import ForwardOnlyJEPA, JointJEPABlock, PixelJointJEPA, joint_jepa_loss
from joint_jepa.planner import plan_1shot, plan_forward_cem, plan_joint_cem, plan_pixel_joint
from joint_jepa.sigreg import FlexibleSIGReg, measure_sigreg_estimator_variance

__all__ = [
    "FlexibleSIGReg",
    "ForwardOnlyJEPA",
    "JointJEPABlock",
    "PixelJointJEPA",
    "effective_rank",
    "eval_counterfactual_actsep",
    "fit_ridge_probe",
    "joint_jepa_loss",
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
