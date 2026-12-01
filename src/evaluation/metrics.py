import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
def classification_metrics(labels, logits):
    y=np.asarray(labels); scores=np.asarray(logits); pred=scores.argmax(axis=1)
    result={'accuracy':float(accuracy_score(y,pred)),'f1':float(f1_score(y,pred,zero_division=0)),'count':int(len(y))}
    result['auroc']=float(roc_auc_score(y,scores[:,1])) if len(np.unique(y))==2 else None
    return result
def grouped_metrics(labels, logits, generator_ids):
    ids=np.asarray(generator_ids); return {str(k):classification_metrics(np.asarray(labels)[ids==k],np.asarray(logits)[ids==k]) for k in np.unique(ids)}

def parameter_count(model, trainable_only=False):
    """Count Paddle model parameters without creating tensors or running inference."""
    parameters = model.parameters()
    if trainable_only:
        parameters = [parameter for parameter in parameters if not parameter.stop_gradient]
    return int(sum(np.prod(parameter.shape) for parameter in parameters))
