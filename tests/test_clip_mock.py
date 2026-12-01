"""Mock-backbone tests; never load real pretrained weights or data."""
import pytest
paddle=pytest.importorskip('paddle')
from paddle.nn import functional as F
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
    backbone=TinyVisionBackbone()
    images=paddle.randn([2,3,2,2])
    embedding, layers = backbone(images, return_intermediate=True)
    assert list(embedding.shape)==[2,512]
    assert list(layers.shape)==[2,12,768]
    flattened=images.reshape([2,-1]); flattened=F.pad(flattened,[0,max(0,12-flattened.shape[1])])[:,:12]
    state=backbone.input_projection(flattened); expected=[]
    for block in backbone.blocks:
        state=state+block(state); expected.append(state)
    assert bool(paddle.allclose(layers,paddle.stack(expected,axis=1),atol=1e-6))

def test_clip_quick_gelu_matches_definition():
    from src.models.clip.backbone import QuickGELU
    values=paddle.to_tensor([-1.0,0.0,1.0])
    expected=values/(1+paddle.exp(-1.702*values))
    assert bool(paddle.allclose(QuickGELU()(values),expected,atol=1e-6))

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

def test_adapter_is_inserted_in_clip_backbone_block_loop(monkeypatch):
    from src.models.clip import backbone as backbone_module
    class MockBlock(paddle.nn.Layer):
        def __init__(self,width=768,heads=12):
            super().__init__(); self.scale=self.create_parameter([width],default_initializer=paddle.nn.initializer.Constant(1.01))
        def forward(self,x): return x*self.scale
    monkeypatch.setattr(backbone_module,'TransformerBlock',MockBlock)
    backbone=backbone_module.CLIPBackbone(adapter_layers=[0],adapter_dim=8)
    model=CLIPDetector(backbone=backbone,train_mode='adapter')
    logits,layers=backbone(paddle.randn([1,3,224,224]),return_intermediate=True)
    assert list(logits.shape)==[1,512] and list(layers.shape)==[1,12,768]
    model(paddle.randn([1,3,224,224])).sum().backward()
    assert backbone.adapters['layer_0'].up.weight.grad is not None

def test_rine_detector_shapes():
    model=CLIPDetector(backbone=TinyVisionBackbone(),feature_mode='rine')
    logits,features=model(paddle.randn([2,3,2,2]),return_features=True)
    assert list(logits.shape)==[2,2] and list(features.shape)==[2,256]
    logits.sum().backward()
    assert model.classifier.weight.grad is not None
    assert model.rine.importance.weight.grad is not None

def test_checkpoint_round_trip(tmp_path):
    first=LinearProbe(TinyVisionBackbone()); path=str(tmp_path/'model.pdparams')
    save_checkpoint(path,first,metadata={'test':True})
    second=LinearProbe(TinyVisionBackbone()); state=load_checkpoint(path,second)
    assert state['metadata']['test'] is True
    for left,right in zip(first.parameters(),second.parameters()):
        assert paddle.allclose(left,right)
    head_path=str(tmp_path/'head.pdparams')
    save_head(head_path,first.classifier)
    expected=first.classifier.weight.clone()
    first.classifier.weight.set_value(paddle.zeros_like(first.classifier.weight))
    load_head(head_path,first.classifier)
    assert paddle.allclose(first.classifier.weight,expected)

def test_yaml_factory(tmp_path):
    config=tmp_path/'linear.yaml'
    config.write_text('model: linear\ntrain_mode: frozen\n',encoding='utf-8')
    from src.models.clip.factory import build_experiment
    model,optimizer,_=build_experiment(str(config))
    assert model is not None and optimizer is not None

def test_feature_cache_projected_and_intermediate(tmp_path):
    from scripts.clip.extract_features import extract_loader
    model=LinearProbe(TinyVisionBackbone())
    batch={'image':paddle.randn([2,3,2,2]),'label':paddle.to_tensor([0,1]),
           'generator_id':['real','mock'],'sample_id':['a','b']}
    with pytest.raises(ValueError,match='deterministic'):
        extract_loader(model,[batch],str(tmp_path/'missing.npz'),'train','test','clip',deterministic=False)
    for feature_type,expected in [('projected',(2,512)),('intermediate',(2,12,768))]:
        path=tmp_path/(feature_type+'.npz')
        extract_loader(model,[batch],str(path),'train','test','clip',feature_type,deterministic=True)
        archive=__import__('numpy').load(path)
        assert archive['features'].shape==expected
        assert archive['sample_ids'].tolist()==['a','b']

def test_invalid_modes_and_adapter_layers_fail_fast():
    with pytest.raises(ValueError,match='train_mode'):
        CLIPDetector(backbone=TinyVisionBackbone(),train_mode='frozen_typo')
    with pytest.raises(ValueError,match='adapter_layers'):
        TinyVisionBackbone(adapter_layers=[12])
    with pytest.raises(ValueError,match='requires at least one'):
        CLIPDetector(backbone=TinyVisionBackbone(),train_mode='adapter')

def test_c1_through_c9_detector_contract_and_tuning_modes():
    backbone=TinyVisionBackbone(adapter_layers=[8,9,10,11])
    images=paddle.randn([2,3,2,2])
    from pathlib import Path
    from src.models.clip.factory import build_experiment
    names=['linear.yaml','mlp.yaml','layerwise.yaml','mean_fusion.yaml','rine.yaml',
           'rine_supcon.yaml','adapter.yaml','partial_finetune.yaml','full_finetune.yaml']
    root=Path(__file__).resolve().parents[1]/'configs'/'clip'
    for index, name in enumerate(names):
        model,optimizer,config=build_experiment(str(root/name),backbone=backbone)
        assert config['id']=='C{}'.format(index+1)
        assert optimizer is not None
        assert list(model(images).shape)==[2,2]
        if index < 6:
            assert all(p.stop_gradient for p in backbone.parameters())
        elif index == 6:
            assert any(not p.stop_gradient for p in backbone.adapters.parameters())
            assert all(p.stop_gradient for name,p in backbone.named_parameters() if 'adapters' not in name)
        elif index == 7:
            assert any(not p.stop_gradient for block in (backbone.blocks[10],backbone.blocks[11]) for p in block.parameters())
            assert all(p.stop_gradient for p in backbone.input_projection.parameters())
        else:
            assert all(not p.stop_gradient for p in backbone.parameters())
    adapter_model=CLIPDetector(backbone=backbone,train_mode='adapter')
    adapter_model.train()
    assert not backbone.training and backbone.adapters['layer_8'].training
    partial_model=CLIPDetector(backbone=backbone,train_mode='partial')
    partial_model.train()
    assert not backbone.blocks[0].training and backbone.blocks[10].training
    full_model=CLIPDetector(backbone=backbone,train_mode='full')
    full_model.train()
    assert backbone.training and backbone.blocks[0].training
