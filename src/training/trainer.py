import random
import numpy as np
import paddle
from paddle import nn
def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); paddle.seed(seed)
class Trainer:
    def __init__(self, model, optimizer, supcon=None, ce_weight=1.0, supcon_weight=0.0):
        self.model,self.optimizer,self.supcon=model,optimizer,supcon; self.ce_weight,self.supcon_weight=ce_weight,supcon_weight
    def train_epoch(self, loader):
        self.model.train(); total=0.0; n=0
        for batch in loader:
            images,labels=batch['image'],batch['label']
            valid = labels >= 0
            if not bool(valid.astype('int32').sum()):
                continue
            images, labels = images[valid], labels[valid]
            logits,features=self.model(images,return_features=True)
            ce=nn.functional.cross_entropy(logits,labels); loss=self.ce_weight*ce
            if self.supcon is not None and self.supcon_weight: loss=loss+self.supcon_weight*self.supcon(features,labels)
            loss.backward(); self.optimizer.step(); self.optimizer.clear_grad(); total+=float(loss); n+=1
        return total/max(n,1)

    def fit(self, train_loader, validation_fn=None, epochs=1, on_epoch_end=None):
        """Run explicitly requested epochs. This method is never called on import."""
        history=[]
        for epoch in range(epochs):
            row={'epoch':epoch+1,'train_loss':self.train_epoch(train_loader)}
            if validation_fn is not None: row['validation']=validation_fn()
            history.append(row)
            if on_epoch_end is not None: on_epoch_end(row)
        return history
