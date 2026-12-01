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
            images,labels=batch['image'],batch['label']; logits,features=self.model(images,return_features=True)
            ce=nn.functional.cross_entropy(logits,labels); loss=self.ce_weight*ce
            if self.supcon is not None and self.supcon_weight: loss=loss+self.supcon_weight*self.supcon(features,labels)
            loss.backward(); self.optimizer.step(); self.optimizer.clear_grad(); total+=float(loss); n+=1
        return total/max(n,1)
