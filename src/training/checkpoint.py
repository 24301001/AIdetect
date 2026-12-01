import paddle
import os

def save_head(path, head):
    """Save a classifier/RINE head without the frozen backbone."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    paddle.save(head.state_dict(), path)

def load_head(path, head):
    """Load a head state dict and report incompatible keys via Paddle."""
    state = paddle.load(path)
    return head.set_state_dict(state)

def save_checkpoint(path, model, optimizer=None, epoch=None, metadata=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload={'model':model.state_dict(),'epoch':epoch,'metadata':metadata or {}}
    if optimizer is not None: payload['optimizer']=optimizer.state_dict()
    paddle.save(payload,path)
def load_checkpoint(path, model, optimizer=None):
    state=paddle.load(path); model.set_state_dict(state['model'])
    if optimizer is not None and 'optimizer' in state: optimizer.set_state_dict(state['optimizer'])
    return state
