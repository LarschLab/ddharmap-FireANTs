# Copyright (c) 2026 Rohit Jena. All rights reserved.
#
# This file is part of FireANTs, distributed under the terms of
# the FireANTs License version 1.0. A copy of the license can be found
# in the LICENSE file at the root of this repository.
#
# IMPORTANT: This code is part of FireANTs and its use, reproduction, or
# distribution must comply with the full license terms, including:
# - Maintaining all copyright notices and bibliography references
# - Using only approved (re)-distribution channels
# - Proper attribution in derivative works
#
# For full license details, see: https://github.com/rohitrango/FireANTs/blob/main/LICENSE


''' class for SGD for compositive warps '''
import torch
from torch.nn import functional as F
from fireants.utils.imageutils import jacobian as jacobian_fn
from fireants.interpolator import fireants_interpolator
from fireants.registration.optimizers.adam import _get_smoothing_wrapper, compose_n_warps
from fireants.interpolator.grid_sample import device_aware_interpolate
import logging
logger = logging.getLogger(__name__)
from typing import Optional

class WarpSGD:
    ''' at the moment we only support a single warp function
    also supports multi-scale (by simply interpolating to the target size)

    shape of warp = [B, H, W, [D], dims]
    '''
    def __init__(self, warp, lr,
                 momentum=0, dampening=0, weight_decay=0, nesterov=False, scaledown=False, multiply_jacobian=False,
                 smoothing_gaussians=None, grad_gaussians=None,
                 freeform=False,
                 compose_n=10,     # apply (Id + update)^n before composing with existing warp
                 # "per_voxel": each voxel's step is normalized on its own (scaled by `scaledown`).
                 # "global_max": ANTs SyN rule; the whole update is scaled so its largest vector
                 # moves `lr` voxels of the current level, keeping relative force magnitudes.
                 step_normalization: str = "per_voxel",
                 # distributed params
                 rank: int = 0,
                 dim_to_shard: int = 0,
                 dtype: torch.dtype = torch.float32):
        # init
        self.dtype = dtype
        self.freeform = freeform
        if freeform:
            logger.warning("Freeform warps are not supported yet, setting freeform to False")
            freeform = False

        if nesterov and (momentum <= 0 or dampening != 0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening")
        if momentum < 0.0:
            raise ValueError("Invalid momentum value: {}".format(momentum))
        if weight_decay < 0.0:
            raise ValueError("Invalid weight_decay value: {}".format(weight_decay))
        if lr < 0.0:
            raise ValueError("Invalid lr value: {}".format(lr))
        if step_normalization not in ("per_voxel", "global_max"):
            raise ValueError(f"Invalid step_normalization: {step_normalization}")
        if step_normalization == "global_max" and scaledown:
            raise ValueError("scaledown only applies to step_normalization='per_voxel'")
        self.step_normalization = step_normalization
        self.n_dims = len(warp.shape) - 2
        # Step frame for step_normalization="global_max" (see set_step_frame). None means the
        # warp's own normalized coordinates are treated as the space the step is taken in.
        self.physical_to_warp = None
        self.fixed_torch2phy = None
        # get half resolutions
        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        self.warp = warp
        self.lr = lr
        self.momentum = momentum
        self.dampening = dampening
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.multiply_jacobian = multiply_jacobian
        self.compose_n = compose_n
        self.scaledown = scaledown   # if true, the scale the gradient even if norm is below 1
        self.velocity = torch.zeros_like(warp, dtype=dtype) if momentum > 0 else None
        self.permute_imgtov = (0, *range(2, self.n_dims+2), 1)  # [N, HWD, dims] -> [N, HWD, dims] -> [N, dims, HWD]
        self.permute_vtoimg = (0, self.n_dims+1, *range(1, self.n_dims+1))  # [N, dims, HWD] -> [N, HWD, dims]
        self.eps = 1e-10
        # set grid
        self.batch_size = batch_size = warp.shape[0]
        # init grid
        self.affine_init = torch.eye(self.n_dims, self.n_dims+1, device=warp.device, dtype=dtype)[None].expand(batch_size, -1, -1).contiguous()
        self.initialize_grid(warp.shape[1:-1])
        # gaussian smoothing parameters (if any)
        self.smoothing_gaussians = smoothing_gaussians
        self.grad_gaussians = grad_gaussians
        # distributed params
        self.rank = rank
        self.dim_to_shard = dim_to_shard
        # get padding lengths
        if self.smoothing_gaussians is not None:
            self.padding_smoothing = [len(x) for x in self.smoothing_gaussians] if isinstance(self.smoothing_gaussians, (list, tuple)) else [len(self.smoothing_gaussians) for _ in range(self.n_dims)]
            self.padding_smoothing = (self.padding_smoothing[self.dim_to_shard] - 1) // 2
        else:
            self.padding_smoothing = 0
        # get wrapper around smoothing for distributed / not distributed
        self.smoothing_wrapper = _get_smoothing_wrapper(self)

    def cleanup(self):
        # manually clean up
        del self.velocity
        del self.grid

    def set_data_and_size(self, warp, size, grid_copy=None):
        ''' change the optimization variables sizes '''
        self.warp = warp
        mode = 'bilinear' if self.n_dims == 2 else 'trilinear'
        if self.velocity is not None:
            self.velocity = device_aware_interpolate(self.velocity.detach().permute(*self.permute_vtoimg), size=size, mode=mode, align_corners=True,
                                ).permute(*self.permute_imgtov)
        self.half_resolution = 1.0/(max(warp.shape[1:-1]) - 1)
        self.initialize_grid(size, grid_copy=grid_copy)

    def initialize_grid(self, size, grid_copy=None):
        ''' initialize the grid (so that we can use it independent of the grid elsewhere) '''
        if fireants_interpolator.use_ffo:
            self.grid = None
        else:
            if grid_copy is None:
                self.grid = F.affine_grid(self.affine_init, [self.batch_size, 1, *size], align_corners=True).detach()
            else:
                self.grid = grid_copy

    def zero_grad(self):
        ''' set the gradient to none '''
        self.warp.grad = None

    def augment_jacobian(self, u):
        # Multiply u (which represents dL/dphi most likely) with Jacobian indexed by J[..., xyz, ..., phi]
        if fireants_interpolator.use_ffo:
            #TODO: Implement Jacobian computation for fused grid sampler
            logger.warning("Using fused grid sampler, Jacobian is not computed, returning input")
            return u
        else:
            jac = jacobian_fn(self.warp.data + self.grid, normalize=True)  # [B, dims, H, W, [D], dims]
            if self.n_dims == 2:
                ujac = torch.einsum('bxhwp,bhwp->bhwx', jac, u)
            else:
                ujac = torch.einsum('bxhwdp,bhwdp->bhwdx', jac, u)
            return ujac

    def step(self, loss: Optional[torch.Tensor] = None):
        ''' check for momentum, and other things '''
        grad = self.warp.grad.data.detach()
        if self.multiply_jacobian:
            grad = self.augment_jacobian(grad)
        # add weight decay term
        if self.weight_decay > 0:
            grad.add_(self.warp.data, alpha=self.weight_decay)
        # add momentum
        if self.momentum > 0:
            if self.velocity is None:
                self.velocity = self.warp.data
            else:
                self.velocity.mul_(self.momentum).add_(grad, alpha=1-self.dampening)
            # update equation for nesterov or not
            buf = self.velocity
            if self.nesterov:
                # grad = grad.add(buf, alpha=self.momentum)
                grad.add_(buf, alpha=self.momentum)
            else:
                # grad = buf
                grad.copy_(buf)
        if self.step_normalization == "global_max":
            return self._global_max_step(grad)
        ## renormalize and update warp (per pixel)
        gradmax = self.eps + grad.norm(p=2, dim=-1, keepdim=True)
        # gradmean = gradmax.flatten(1).mean(1)  # [B,]
        # gradmean = gradmean.reshape(-1, *([1])*(self.n_dims+1)).expand(*gradmax.shape)
        # gradmax[gradmax < gradmean] = gradmean[gradmax < gradmean]

        ## renormalize and update warp
        # gradmax = self.eps + grad.norm(p=2, dim=-1, keepdim=True).flatten(1).max(1).values
        # gradmax = gradmax.reshape(-1, *([1])*(self.n_dims+1))
        # if scaledown is "True", then we scale down even if the norm is below 1, otherwise we only divide the ones where the norm
        # is greater than 1
        if not self.scaledown:
            gradmax = torch.clamp(gradmax, min=1)
        # grad = grad / gradmax * self.half_resolution   # norm is now 0.5r
        grad.div_(gradmax).mul_(self.half_resolution)
        # multiply by learning rate
        grad.mul_(-self.lr)
        self._compose_update(grad)

    def set_step_frame(self, physical_to_warp: torch.Tensor, fixed_torch2phy: torch.Tensor) -> None:
        """Take global-max steps in fixed physical space, as ANTs SyN does.

        The warp stores displacements in its own normalized coordinates (for a Greedy or SyN
        forward warp: normalized *moving* coordinates, added after the affine). A gradient step
        in those coordinates scales each physical axis by the square of its normalized-unit
        length, so a moving image that is wide in x/y but thin in z barely moves in z. With a
        frame, the step is steepest descent for a displacement delta in fixed physical space
        (um), scaled so its largest vector moves `lr` voxels of the current fixed grid, and the
        old warp is composed at the matching fixed-grid offset.

        Args:
            physical_to_warp: [B, D, D] linear map S from a fixed-space physical displacement to
                the warp's stored coordinates. Greedy/SyN forward warp: moving phy2torch @ affine;
                SyN reverse warp: fixed phy2torch (linear parts).
            fixed_torch2phy: [B, D, D] linear part of the fixed image's normalized-to-physical map.

        Raises:
            ValueError: if step_normalization is not "global_max" or compose_n > 1.
        """
        if self.step_normalization != "global_max":
            raise ValueError("a step frame only applies to step_normalization='global_max'")
        if self.compose_n > 1:
            raise ValueError("a step frame requires compose_n == 1")
        self.physical_to_warp = physical_to_warp.detach().to(self.warp.dtype)
        self.fixed_torch2phy = fixed_torch2phy.detach().to(self.warp.dtype)

    def _global_max_step(self, grad: torch.Tensor):
        """ANTs SyN step rule: the whole update is scaled so its largest vector moves `lr` voxels.

        `grad` is dL/du in the warp's stored coordinates. With frame S (physical_to_warp) and
        fixed scaling T_f, the physical steepest-descent direction is delta = -S^T grad, its
        length in fixed-grid voxels is |diag((n - 1) / 2) T_f^-1 delta|, and the stored update is
        S delta. Without a frame S = T_f = I (the warp's normalized coordinates are the metric).
        Vector component i belongs to spatial axis (n_dims - 1 - i) (torch grid order).
        """
        if self.physical_to_warp is None:
            physical = -grad
            grid_offset = physical
        else:
            physical = -torch.einsum('bji,b...j->b...i', self.physical_to_warp, grad)
            grid_offset = torch.einsum('bij,b...j->b...i', torch.linalg.inv(self.fixed_torch2phy), physical)
        spatial = grad.shape[1:-1]
        voxels_per_unit = torch.tensor([(n - 1) / 2 for n in reversed(spatial)], device=grad.device, dtype=grad.dtype)
        voxel_length = (grid_offset * voxels_per_unit).norm(p=2, dim=-1)
        maximum = voxel_length.flatten(1).amax(dim=1).clamp_min(self.eps)
        scale = (self.lr / maximum).reshape(-1, *([1] * (self.n_dims + 1)))
        grid_offset = grid_offset * scale
        if self.physical_to_warp is None:
            return self._compose_update(grid_offset)
        update = torch.einsum('bij,b...j->b...i', self.physical_to_warp, physical * scale)
        return self._compose_update(update, grid_offset=grid_offset)

    def _compose_update(self, update: torch.Tensor, grid_offset: Optional[torch.Tensor] = None):
        """Compose the (already scaled) update with the current warp, then smooth it.

        new warp(x) = update(x) + warp(x + grid_offset(x)). `grid_offset` is the update expressed
        as an offset on the warp's own grid; it defaults to `update` itself, which is exact only
        when the warp's stored coordinates are the grid's normalized coordinates.
        """
        if grid_offset is None:
            grid_offset = update
        if self.compose_n > 1:
            update = compose_n_warps(update, self.compose_n, self.affine_init, self.grid)
        if self.freeform:
            update.add_(self.warp.data)
        else:
            update.add_(fireants_interpolator.warp_composer(self.warp.data, affine=self.affine_init, v=grid_offset, grid=self.grid, align_corners=True))
        if self.smoothing_gaussians is not None:
            update = self.smoothing_wrapper(update, self.smoothing_gaussians, self.padding_smoothing)
        self.warp.data.copy_(update)
