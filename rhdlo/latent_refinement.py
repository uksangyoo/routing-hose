"""Test-time latent refinement: optimize only the mechanics codes against
completed interactions, with the network weights frozen (paper Eq. 3)."""
from __future__ import annotations

import torch


def refine_latents(dynamics, batch, initial, row_world=None, *, steps=80, lr=.05, anchor_weight=.1,
                   zero_action_anchor=False, fixed_first_node=False, retain_best=False):
    """Fit independent latent rows; never update network weights or use queries.

    Inputs and prediction MSE use checkpoint-normalized coordinates. The anchor
    is a mean over latent dimensions. Per-world objectives are summed, so each
    latent gets the same Adam update as a separate fit (including Adam's
    epsilon), irrespective of batch size. The optional routing amendments
    (``zero_action_anchor``, ``fixed_first_node``) fit the same corrected
    prediction the controller uses, and ``retain_best`` returns each world's
    best regularized iterate. The defaults give the plain anchored fit.
    """
    if steps<0 or lr<=0 or anchor_weight<0:
        raise ValueError('Invalid latent refinement settings')
    if any(p.requires_grad for p in dynamics.parameters()):
        raise ValueError('Freeze dynamics parameters before fitting z')
    if dynamics.training:
        raise ValueError('Use evaluation mode for latent refinement')
    if initial.ndim!=2 or len(initial)<1:
        raise ValueError('Expected one initial code per world')
    if row_world is None:
        if len(initial)!=1:raise ValueError('Multiple worlds require explicit row identities')
        row_world=torch.zeros(len(batch['pre']),dtype=torch.long,device=initial.device)
    if row_world.shape!=(len(batch['pre']),) or row_world.dtype!=torch.long:
        raise ValueError('Invalid context row identities')
    counts=torch.bincount(row_world,minlength=len(initial)).to(initial.dtype)
    if len(counts)!=len(initial) or bool((counts==0).any()):
        raise ValueError('Every code needs completed calibration interactions')
    prior=initial.detach().clone()
    z=prior.clone().requires_grad_(True)
    mask=batch['node_mask']
    null=batch['action'].clone();null[:,2:]=0.
    def losses(code):
        pred=dynamics(batch['pre'],batch['action'],batch['pegs'],code[row_world],
                      batch['peg_mask'],mask)
        if zero_action_anchor:
            baseline=dynamics(batch['pre'],null,batch['pegs'],code[row_world],
                              batch['peg_mask'],mask)
            pred=batch['pre']+pred-baseline
        if fixed_first_node:
            pred=torch.cat([batch['pre'][:,:1],pred[:,1:]],dim=1)
        sq=(pred-batch['post']).square()
        per_row=(sq*mask[...,None]).sum(dim=(1,2))/(3*mask.sum(-1).clamp_min(1))
        per_world=torch.zeros_like(counts).index_add(0,row_world,per_row)/counts
        anchor=(code-prior).square().mean(-1)
        return per_world,per_world+anchor_weight*anchor
    with torch.no_grad():before,best_total=losses(prior)
    best_z=prior.clone();best_iteration=torch.zeros(len(initial),dtype=torch.long,device=z.device)
    def remember(total,iteration):
        nonlocal best_z,best_total,best_iteration
        with torch.no_grad():
            improved=total<best_total
            best_z=torch.where(improved[:,None],z.detach(),best_z)
            best_total=torch.where(improved,total.detach(),best_total)
            best_iteration=torch.where(improved,iteration,best_iteration)
    opt=torch.optim.Adam([z],lr=lr)
    with torch.enable_grad():
        for iteration in range(steps):
            _,objective=losses(z)
            if not bool(torch.isfinite(objective).all()):
                raise RuntimeError('Nonfinite latent refinement objective')
            if retain_best:remember(objective,iteration)
            opt.zero_grad(set_to_none=True)
            objective.sum().backward()
            opt.step()
    with torch.no_grad():after,total=losses(z)
    if retain_best:
        remember(total,steps)
        z=best_z
        with torch.no_grad():after,total=losses(z)
    if not bool(torch.isfinite(z).all() and torch.isfinite(total).all()):
        raise RuntimeError('Nonfinite refined code')
    diagnostics=dict(steps=steps,learning_rate=lr,anchor_weight=anchor_weight,
        anchor_reduction='mean',context_mse_before=before.cpu().tolist(),
        context_mse_after=after.cpu().tolist(),objective_after=total.cpu().tolist(),
        latent_change_l2=(z-prior).norm(dim=-1).detach().cpu().tolist(),
        interactions_per_world=counts.int().cpu().tolist())
    if zero_action_anchor or fixed_first_node or retain_best:
        diagnostics.update(zero_action_anchor=zero_action_anchor,fixed_first_node=fixed_first_node,
                           retain_best=retain_best,selected_iteration=(best_iteration if retain_best else
                           torch.full_like(best_iteration,steps)).cpu().tolist())
    return z.detach(),diagnostics
