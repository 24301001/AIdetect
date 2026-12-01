"""Mock-backbone tests; never load real pretrained weights or data."""
import pytest
paddle=pytest.importorskip('paddle')
from src.models.clip import CLIPDetector, LinearProbe, MLPProbe, LayerwiseProbe, MeanFusionProbe, TinyVisionBackbone
from src.models.clip.rine_head import RINEHead
from src.losses import SupervisedContrastiveLoss
from src.training.checkpoint import save_checkpoint, load_checkpoint, save_head, load_head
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

def test_intermediate_feature_shape():
    embedding, layers = TinyVisionBackbone()(paddle.randn([2,3,2,2]), return_intermediate=True)
    assert list(embedding.shape)==[2,512]
    assert list(layers.shape)==[2,12,768]

def test_adapter_residual_and_gradient():
    from src.models.clip.backbone import Adapter
    adapter=Adapter(width=8,bottleneck=3)
    x=paddle.randn([2,5,8]); y=adapter(x)
    assert list(y.shape)==[2,5,8]
    y.sum().backward()
    assert adapter.down.weight.grad is not None
    assert adapter.up.weight.grad is not None

def test_adapter_is_used_by_frozen_detector():
    backbone=TinyVisionBackbone(adapter_layers=[0],adapter_dim=4)
    model=CLIPDetector(backbone=backbone,train_mode='adapter')
    logits=model(paddle.randn([2,3,2,2])); logits.sum().backward()
    adapter=backbone.adapters['layer_0']
    assert list(logits.shape)==[2,2]
    assert all(p.stop_gradient for name,p in backbone.named_parameters() if 'adapters' not in name)
    assert adapter.up.weight.grad is not None

def test_rine_detector_shapes():
    model=CLIPDetector(backbone=TinyVisionBackbone(),feature_mode='rine')
    logits,features=model(paddle.randn([2,3,2,2]),return_features=True)
    assert list(logits.shape)==[2,2] and list(features.shape)==[2,256]

def test_checkpoint_round_trip(tmp_path):
    first=LinearProbe(TinyVisionBackbone()); path=str(tmp_path/'model.pdparams')
    save_checkpoint(path,first,metadata={'test':True})
    second=LinearProbe(TinyVisionBackbone()); state=load_checkpoint(path,second)
    assert state['metadata']['test'] is True
    for left,right in zip(first.parameters(),second.parameters()):
        assert paddle.allclose(left,right)

def test_yaml_factory(tmp_path):
    config=tmp_path/'linear.yaml'
    config.write_text('model: linear\ntrain_mode: frozen\n',encoding='utf-8')
    from src.models.clip.factory import build_experiment
    model,optimizer,_=build_experiment(str(config))
    assert model is not None and optimizer is not None

def test_invalid_modes_and_adapter_layers_fail_fast():
    with pytest.raises(ValueError,match='train_mode'):
        CLIPDetector(backbone=TinyVisionBackbone(),train_mode='frozen_typo')
    with pytest.raises(ValueError,match='adapter_layers'):
        TinyVisionBackbone(adapter_layers=[12])
