"""A shared, fixed-budget training implementation for F04 and F05."""
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time

os.environ.setdefault("FLAGS_cudnn_deterministic", "1")
os.environ.setdefault("FLAGS_cudnn_exhaustive_search", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import paddle
import PIL
import scipy
import sklearn
import yaml

from src.data.enhancement_data import ImageStore, audit_source, choose_rows, read_manifest
from src.data.paddle_adapter import PaddleManifestDataset
from src.eval.enhancement_metrics import classification_metrics
from src.experiment_io import file_hash, object_hash, write_csv, write_json
from src.models import build_model


def load_config(path):
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if config["train"]["early_stopping"]:
        raise ValueError("paired experiment requires equal fixed training budgets")
    if config["train"]["optimizer"] != "AdamW" or config["train"]["scheduler"] != "cosine":
        raise ValueError("this controlled recipe implements AdamW + cosine only")
    if config["experiments"]["F04"] is not None:
        raise ValueError("F04 must not contain JPEG/Blur augmentation")
    if config["train"]["epochs"] <= 0 or config["train"]["batch_size"] <= 0:
        raise ValueError("epochs and batch_size must be positive")
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    paddle.seed(seed)


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.numpy()
        digest.update(name.encode())
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def make_loader(dataset, batch_size, workers=0):
    return paddle.io.DataLoader(dataset, batch_size=batch_size, shuffle=False,
        drop_last=False, num_workers=workers, return_list=True,
        use_shared_memory=workers > 0)


@paddle.no_grad()
def collect_predictions(model, dataset, batch_size, workers=0):
    model.eval()
    labels, probabilities, ids = [], [], []
    for images, target, sample_ids in make_loader(dataset, batch_size, workers):
        logits = model(images)
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError("model must return [N, 2] logits")
        labels.extend(target.numpy().reshape(-1).tolist())
        probabilities.append(paddle.nn.functional.softmax(logits, axis=1).numpy())
        ids.extend(sample_ids)
    return ids, np.asarray(labels), np.concatenate(probabilities)


def environment():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": platform.python_version(), "paddle": paddle.__version__,
        "numpy": np.__version__, "pillow": PIL.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "platform": platform.platform(),
        "device": paddle.get_device(), "cuda_build": paddle.version.cuda(), "git_head": commit,
        "determinism": "fixed RNG streams + deterministic cuDNN; bitwise cross-hardware identity not guaranteed"}


def train(args):
    config = load_config(args.config)
    for key in ("epochs", "batch_size", "workers"):
        value = getattr(args, key, None)
        if value is not None:
            config["train"][key] = value
    if config["train"]["epochs"] <= 0 or config["train"]["batch_size"] <= 0:
        raise ValueError("epochs and batch_size must be positive")
    if args.device.startswith("gpu") and not paddle.is_compiled_with_cuda():
        raise RuntimeError("GPU requested but this Paddle build has no CUDA")
    paddle.set_device(args.device)
    seed_everything(config["seed"])
    rows = read_manifest(args.manifest)
    training = choose_rows(rows, "train", args.train_per_class, config["seed"])
    validation = choose_rows(rows, "val_select", args.val_per_class, config["seed"])
    output = Path(args.output) / args.run
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    status = {"run_id": args.run, "status": "initializing", "scope":
              "pilot" if args.train_per_class or args.val_per_class else "full"}
    write_json(output / "summary.json", status)
    store = ImageStore(root=args.root, archive=args.zip)
    started = time.perf_counter()
    try:
        audit_source(training + validation, store)
        model = build_model(config["model_id"], pretrained=str(config["pretrained"]))
        config["run_id"] = args.run
        config["augmentation"] = config["experiments"][args.run]
        config["train_per_class"], config["val_per_class"] = args.train_per_class, args.val_per_class
        config["manifest"] = str(Path(args.manifest).resolve())
        config["source"] = {"zip": str(Path(args.zip).resolve())} if args.zip else {"root": str(Path(args.root).resolve())}
        init_hash = state_hash(model)
        data_report_path = Path(args.manifest).parent / "dataset_report.json"
        data_report = json.loads(data_report_path.read_text(encoding="utf-8")) if data_report_path.exists() else {}
        if data_report and data_report["manifest_sha256"] != file_hash(args.manifest):
            raise ValueError("manifest no longer agrees with the data preparation report")
        controlled = {"seed": config["seed"], "model_id": config["model_id"],
            "split_authority": data_report.get("split_authority", "EXTERNAL_MANIFEST"),
            "data": config["data"], "train": config["train"],
            "pretrained_sha256": file_hash(config["pretrained"]),
            "manifest_sha256": file_hash(args.manifest), "initial_state_sha256": init_hash,
            "train_samples_sha256": object_hash([(r["sample_id"], r.get("sha256")) for r in training]),
            "val_samples_sha256": object_hash([(r["sample_id"], r.get("sha256")) for r in validation]),
            "source_identity": source_identity(args),
            "implementation_sha256": implementation_hash(), "device": args.device,
            "paddle_version": paddle.__version__, "numpy_version": np.__version__,
            "pillow_version": PIL.__version__, "scipy_version": scipy.__version__,
            "sklearn_version": sklearn.__version__}
        write_json(output / "config.json", config)
        write_json(output / "controlled_factors.json", controlled)
        write_json(output / "environment.json", environment())
        write_json(output / "pretrained_load.json", model.pretrained_report)
        parameter_count = sum(int(np.prod(p.shape)) for p in model.parameters())
        schedule = paddle.optimizer.lr.CosineAnnealingDecay(config["train"]["head_lr"],
                                                            T_max=config["train"]["epochs"])
        head, backbone = [], []
        for name, param in model.named_parameters():
            (head if name.startswith("fc.") else backbone).append(param)
        optimizer = paddle.optimizer.AdamW(learning_rate=schedule, parameters=[
            {"params": backbone, "learning_rate": config["train"]["backbone_lr_multiplier"]},
            {"params": head, "learning_rate": 1.0}], weight_decay=config["train"]["weight_decay"])
        criterion = paddle.nn.CrossEntropyLoss()
        use_amp = config["train"]["amp"] and args.device.startswith("gpu")
        scaler = paddle.amp.GradScaler(enable=use_amp)
        val_dataset = PaddleManifestDataset(validation, store, config["data"], seed=config["seed"])
        history, best_acc, best_epoch = [], -1.0, -1
        for epoch in range(config["train"]["epochs"]):
            tick = time.perf_counter()
            dataset = PaddleManifestDataset(training, store, config["data"], seed=config["seed"],
                epoch=epoch, augmentation=config["augmentation"], training=True)
            model.train()
            loss_sum, correct, count = 0.0, 0, 0
            lr = float(optimizer.get_lr())
            for step, (images, target, _) in enumerate(make_loader(dataset, config["train"]["batch_size"], config["train"]["workers"])):
                with paddle.amp.auto_cast(enable=use_amp):
                    logits = model(images)
                    loss = criterion(logits, target)
                if not bool(paddle.isfinite(loss).item()):
                    raise FloatingPointError("non-finite training loss")
                if use_amp:
                    scaled = scaler.scale(loss)
                    scaled.backward()
                    scaler.minimize(optimizer, scaled)
                else:
                    loss.backward()
                    optimizer.step()
                optimizer.clear_grad()
                n = int(target.shape[0])
                loss_sum += float(loss.item()) * n
                correct += int((logits.argmax(1) == target).sum().item())
                count += n
                if step % 50 == 0:
                    print(f"{args.run} epoch {epoch+1} step {step}: loss={loss_sum/count:.5f}", flush=True)
            _, y, prob = collect_predictions(model, val_dataset, config["train"]["batch_size"], config["train"]["workers"])
            metrics = classification_metrics(y, prob)
            if metrics["accuracy"] > best_acc:
                best_acc, best_epoch = metrics["accuracy"], epoch + 1
                paddle.save(model.state_dict(), str(output / "best.pdparams"))
                write_json(output / "best_val_metrics.json", metrics)
            row = {"epoch": epoch + 1, "train_loss": loss_sum/count, "train_acc": correct/count,
                "val_loss": metrics["nll"], "val_acc": metrics["accuracy"], "val_f1": metrics["macro_f1"],
                "head_lr": lr, "backbone_lr": lr * config["train"]["backbone_lr_multiplier"],
                "epoch_seconds": time.perf_counter()-tick, "runtime_sec": time.perf_counter()-started}
            history.append(row)
            write_csv(output / "history.csv", history)
            schedule.step()
            write_json(output / "summary.json", {**status, "status": "running", "epochs_completed": epoch+1,
                "best_val_acc": best_acc, "best_epoch": best_epoch})
            print(f"{args.run} epoch {epoch+1}/{config['train']['epochs']} val_acc={metrics['accuracy']:.4f} val_f1={metrics['macro_f1']:.4f} seconds={row['epoch_seconds']:.1f}", flush=True)
        paddle.save(model.state_dict(), str(output / "last.pdparams"))
        write_json(output / "summary.json", {**status, "status": "completed", "epochs_completed": len(history),
            "best_epoch": best_epoch, "best_val_acc": best_acc, "training_seconds": time.perf_counter()-started,
            "train_images": len(training), "val_images": len(validation), "parameter_count": parameter_count,
            "checkpoint": str((output / "best.pdparams").resolve()), "checkpoint_sha256": file_hash(output / "best.pdparams"),
            "config_hash": object_hash(config), "controlled_factors_hash": object_hash(controlled),
            "split_hash": controlled["manifest_sha256"], "initial_state_sha256": init_hash,
            "split_authority": controlled["split_authority"],
            "official_test_used": False})
    except BaseException as error:
        write_json(output / "summary.json", {**status, "status": "failed", "error": repr(error),
            "elapsed_seconds": time.perf_counter()-started})
        raise
    finally:
        store.close()


def source_identity(args):
    if args.zip:
        return {"zip_sha256": file_hash(args.zip)}
    # Directory runs should use a SHA-verified manifest and the audit command.
    return {"root": str(Path(args.root).resolve()), "manifest_sha256": file_hash(args.manifest)}


def implementation_hash():
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "src").rglob("*.py"))
    return object_hash({str(p.relative_to(root)): file_hash(p) for p in files})

