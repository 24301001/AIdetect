"""Train a configured TinyJudge CLIP detector with an injected project loader."""
import argparse
import importlib
from pathlib import Path
import sys
import yaml
import paddle

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.clip.factory import build_experiment
from src.losses import SupervisedContrastiveLoss
from src.training import Trainer, seed_everything, save_checkpoint
from src.evaluation import evaluate

def resolve_factory(spec):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-factory", required=True,
                        help="module:function returning (train_loader, validation_loader)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None,
                        help="Paddle device, for example gpu:0 or cpu")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = args.device or config.get("device", "gpu:0")
    paddle.set_device(device)
    if not config.get("pretrained_path"):
        raise ValueError("Set pretrained_path to an existing local Paddle CLIP checkpoint before training")
    seed_everything(int(config.get("seed", 42)))
    model, optimizer, _ = build_experiment(args.config)
    train_loader, validation_loader = resolve_factory(args.dataset_factory)(config)
    criterion = SupervisedContrastiveLoss(config.get("temperature", 0.07)) \
        if config.get("loss") == "ce_supcon" else None
    trainer = Trainer(model, optimizer, criterion,
                      config.get("ce_weight", 1.0), config.get("supcon_weight", 0.0))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    def log_epoch(row):
        if validation_loader is not None:
            row["validation"] = evaluate(model, validation_loader)
        save_checkpoint(str(output / "last.pdparams"), model, optimizer,
                        row["epoch"], {"config": config})
        print(yaml.safe_dump(row, sort_keys=True).strip())

    trainer.fit(train_loader, epochs=int(config.get("epochs", 1)), on_epoch_end=log_epoch)

if __name__ == "__main__":
    main()
