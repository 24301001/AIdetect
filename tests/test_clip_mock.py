"""Mock-backbone tests; never load real pretrained weights or data."""
import pytest
paddle=pytest.importorskip('paddle')
from src.models.clip import LinearProbe, MLPProbe, LayerwiseProbe, MeanFusionProbe, TinyVisionBackbone
from src.models.clip.rine_head import RINEHead
from src.losses import SupervisedContrastiveLoss
def test_probe_shapes():
    x=paddle.randn([3,3,2,2]); b=TinyVisionBackbone()
    assert list(LinearProbe(b)(x).shape)==[3,2]
    assert list(MLPProbe(b)(x).shape)==[3,2]
    assert list(LayerwiseProbe(b,layer=3)(x).shape)==[3,2]
    assert list(MeanFusionProbe(b)(x).shape)==[3,2]
def test_rine_weights():
    head=RINEHead(input_dim=8,projection_dim=4); x=paddle.randn([2,12,8]); _,f,w=head(x,True)
    assert list(f.shape)==[2,4]
    assert paddle.allclose(w.sum(axis=1),paddle.ones([2,4]),atol=1e-5)
def test_supcon_no_positive_finite():
    loss=SupervisedContrastiveLoss()(paddle.randn([2,4]),paddle.to_tensor([-1,-1]))
    assert bool(paddle.isfinite(loss))

def test_supcon_positive_and_gradient():
    features=paddle.randn([4,8]); features.stop_gradient=False
    loss=SupervisedContrastiveLoss()(features,paddle.to_tensor([0,0,1,1])); loss.backward()
    assert bool(paddle.isfinite(loss)) and features.grad is not None

def test_frozen_backbone_and_trainable_head():
    model=LinearProbe(TinyVisionBackbone()); x=paddle.randn([2,3,2,2]); logits=model(x); logits.sum().backward()
    assert all(p.stop_gradient for p in model.backbone.parameters())
    assert model.classifier.weight.grad is not None
