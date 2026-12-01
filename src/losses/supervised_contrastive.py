"""Numerically stable supervised contrastive objective for Paddle tensors."""
import paddle
from paddle import nn
from paddle.nn import functional as F
class SupervisedContrastiveLoss(nn.Layer):
    def __init__(self, temperature=0.07):
        super().__init__()
        if temperature <= 0: raise ValueError("temperature must be positive")
        self.temperature=temperature
    def forward(self, features, labels):
        labels=labels.reshape([-1]); valid=labels >= 0
        x=F.normalize(features,axis=-1); logits=paddle.matmul(x,x,transpose_y=True)/self.temperature
        n=features.shape[0]; eye=paddle.eye(n,dtype='int32').astype('bool'); pair=(labels[:,None] == labels[None,:]) & valid[:,None] & valid[None,:] & (~eye)
        allowed=(~eye) & valid[None,:]
        neg_inf=paddle.full_like(logits, -1e9); logden=paddle.logsumexp(paddle.where(allowed,logits,neg_inf),axis=1,keepdim=True)
        logprob=logits-logden; count=pair.astype(features.dtype).sum(axis=1); anchor=valid & (count>0)
        means=(paddle.where(pair,logprob,paddle.zeros_like(logprob))).sum(axis=1)/paddle.clip(count,min=1)
        loss=-(paddle.where(anchor,means,paddle.zeros_like(means))).sum()/paddle.clip(anchor.astype(features.dtype).sum(),min=1)
        return loss
    @staticmethod
    def combined(ce_loss,supcon_loss,ce_weight=1.0,supcon_weight=0.1): return ce_weight*ce_loss+supcon_weight*supcon_loss
