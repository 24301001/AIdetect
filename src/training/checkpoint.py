import paddle
def save_checkpoint(path, model, optimizer=None, epoch=None, metadata=None):
    payload={'model':model.state_dict(),'epoch':epoch,'metadata':metadata or {}}
    if optimizer is not None: payload['optimizer']=optimizer.state_dict()
    paddle.save(payload,path)
def load_checkpoint(path, model, optimizer=None):
    state=paddle.load(path); model.set_state_dict(state['model'])
    if optimizer is not None and 'optimizer' in state: optimizer.set_state_dict(state['optimizer'])
    return state
