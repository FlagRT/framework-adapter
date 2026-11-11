"""Scoped F.embedding bridge; provider kernels live outside this package."""
import inspect
import torch
import torch.nn.functional as F
from .bridge import ElementwiseAdapter, _lock
from .embedding_policy import (EmbeddingSignature, EmbeddingQualification,
    EmbeddingPolicy, load_embedding_records)


class EmbeddingAdapter(ElementwiseAdapter):
    def __init__(self, policy, environment, runtime, gems):
        if policy.operator != 'embedding': raise ValueError('Policy operator mismatch')
        super().__init__({},environment,runtime,gems)
        self.policies={'embedding':policy}
        self.gradient_copies=0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # nn.Embedding.forward uses this entry. No claim to intercept arbitrary ATen.
        if func is not F.embedding: return func(*args,**(kwargs or {}))
        self.check()
        bound=inspect.signature(F.embedding).bind(*args,**(kwargs or {}))
        bound.apply_defaults(); b=bound.arguments
        weight,indices=b['weight'],b['input']
        reason=None
        if type(weight) not in (torch.Tensor, torch.nn.Parameter) or type(indices) is not torch.Tensor:
            reason='tensor_subclass'
        elif (b['padding_idx'] is not None or b['max_norm'] is not None
              or b['norm_type'] != 2.0 or b['scale_grad_by_freq'] or b['sparse']):
            reason='embedding_options'
        elif weight.device != indices.device:
            reason='device_mismatch'
        elif torch.is_autocast_enabled(weight.device.type): reason='autocast'
        elif (weight.layout != torch.strided or indices.layout != torch.strided
              or not weight.is_contiguous() or not indices.is_contiguous()): reason='layout'
        else:
            signature=EmbeddingSignature(tuple(weight.shape),tuple(indices.shape),
                                         str(weight.dtype),str(indices.dtype))
            reason=self.policies['embedding'].reason(self.environment,(signature,weight.device.type))
            if not reason and not signature.valid(): reason='embedding_signature'
            if not reason and (int(indices.min()) < 0 or int(indices.max()) >= weight.shape[0]):
                # Do not send unsafe row addresses to a kernel without bounds checks.
                reason='index_range'
            if not reason and not bool(torch.isfinite(weight).all()): reason='nonfinite_input'
        if reason:
            self.native_reason(reason,'embedding')
            return func(*args,**(kwargs or {}))
        return _Embedding.apply(weight,indices,self)

    def invoke(self, stage, weight_shape, indices, value):
        self.check(backward_worker=stage=='backward')
        if not _lock.acquire(blocking=False):
            self.failed=True
            raise RuntimeError('Concurrent target call rejected')
        try:
            self.runtime.synchronize(value.device.index)
            if stage=='forward':
                out=self.gems.embedding(value,indices,-1,False,False)
                expected=tuple(indices.shape)+(weight_shape[1],)
            else:
                out=self.gems.embedding_backward(value,indices,weight_shape[0],-1,False,False)
                expected=weight_shape
            self.runtime.synchronize(value.device.index)
            if (tuple(out.shape)!=expected or out.dtype!=value.dtype or out.device!=value.device
                    or out.layout!=torch.strided or not bool(torch.isfinite(out).all())):
                raise RuntimeError('Embedding target output contract violation')
            self.record('flaggems',stage,'completed','embedding')
            return out
        except BaseException:
            self.failed=True
            self.record('flaggems',stage,'error_no_retry','embedding')
            raise
        finally: _lock.release()


class _Embedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices, adapter):
        ctx.adapter=adapter; ctx.weight_shape=tuple(weight.shape)
        ctx.dtype=weight.dtype; ctx.device=weight.device
        ctx.save_for_backward(indices)
        return adapter.invoke('forward',ctx.weight_shape,indices,weight)

    @staticmethod
    def backward(ctx, grad):
        adapter=ctx.adapter; adapter.check(backward_worker=True)
        try:
            indices,=ctx.saved_tensors
        except BaseException:
            adapter.failed=True
            raise
        if (torch.is_grad_enabled() or grad.layout!=torch.strided or grad.dtype!=ctx.dtype
                or grad.device!=ctx.device or not bool(torch.isfinite(grad).all())):
            adapter.failed=True
            raise RuntimeError('Unadmitted embedding gradient; abort without retry')
        # A sum over fields yields a zero-stride expanded gradient in DeepFM.
        # The provider accepts dense contiguous values; materialize the view
        # without changing values/dtype or implementing any kernel math.
        if not grad.is_contiguous():
            grad=grad.contiguous()
            adapter.gradient_copies+=1
        return adapter.invoke('backward',ctx.weight_shape,indices,grad),None,None
