import paddle
from .metrics import classification_metrics, grouped_metrics
def evaluate(model, loader):
    model.eval(); labels=[]; logits=[]; generators=[]
    with paddle.no_grad():
        for batch in loader:
            out=model(batch['image']); labels.extend(batch['label'].numpy().tolist()); logits.extend(out.numpy().tolist())
            if 'generator_id' in batch: generators.extend(batch['generator_id'])
    result=classification_metrics(labels,logits)
    if generators: result['by_generator']=grouped_metrics(labels,logits,generators)
    return result
