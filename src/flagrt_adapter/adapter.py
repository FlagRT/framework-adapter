"""One scope for configured unary and two-input operators; no nested modes."""
import torch.nn.functional as F
from .bridge import ElementwiseAdapter
from .embedding import EmbeddingAdapter


class FrameworkAdapter(EmbeddingAdapter):
    def __init__(self, policies, environment, runtime, gems):
        unary = {name: policy for name, policy in policies.items() if name != 'embedding'}
        ElementwiseAdapter.__init__(self, unary, environment, runtime, gems)
        if 'embedding' in policies:
            if policies['embedding'].operator != 'embedding':
                raise ValueError('Policy operator mismatch')
            self.policies['embedding'] = policies['embedding']
        self.gradient_copies = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.embedding and 'embedding' in self.policies:
            return EmbeddingAdapter.__torch_function__(self, func, types, args, kwargs)
        return ElementwiseAdapter.__torch_function__(self, func, types, args, kwargs)
