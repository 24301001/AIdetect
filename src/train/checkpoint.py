"""TinyJudge C 任务：checkpoint 保存与恢复。"""
import paddle


def save_checkpoint(model, optimizer, epoch, metrics, path):
    """保存模型、优化器、epoch 和指标到单个文件。"""
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "epoch": epoch,
        "metrics": metrics,
    }
    paddle.save(state, path)


def load_checkpoint(model, optimizer, path):
    """从 checkpoint 恢复，返回 (epoch, metrics)。"""
    state = paddle.load(path)
    model.set_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.set_state_dict(state["optimizer"])
    return state.get("epoch", 0), state.get("metrics", {})
