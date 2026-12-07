"""Evaluate a controlled F04/F05 pair; development defaults to Val-Select."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.experiment_io import file_hash, object_hash, write_csv, write_json


def verify_pair(runs_root):
    records = {}
    for run in ("F04", "F05"):
        root = Path(runs_root) / run
        records[run] = {name: json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
                        for name in ("summary", "config", "controlled_factors")}
        summary = records[run]["summary"]
        if summary["status"] != "completed":
            raise ValueError(f"{run} is not a completed experiment")
        if file_hash(root / "best.pdparams") != summary["checkpoint_sha256"]:
            raise ValueError(f"{run} checkpoint no longer matches the run record")
        if object_hash(records[run]["controlled_factors"]) != summary["controlled_factors_hash"]:
            raise ValueError(f"{run} controlled-factor record was changed")
        if object_hash(records[run]["config"]) != summary["config_hash"]:
            raise ValueError(f"{run} configuration was changed")
    a, b = (records[r]["controlled_factors"] for r in ("F04", "F05"))
    differences = {k: [a.get(k), b.get(k)] for k in set(a) | set(b) if a.get(k) != b.get(k)}
    if differences:
        raise ValueError(f"Uncontrolled factors differ; cannot label this an augmentation ablation: {differences}")
    if records["F04"]["config"]["augmentation"] is not None or not records["F05"]["config"]["augmentation"]:
        raise ValueError("expected F04 without augmentation and F05 with JPEG/Blur")
    return records


def conditions(recipe, selected_stages=None):
    result = [{"condition": "clean", "stage": "resized", "jpeg_quality": None, "blur_sigma": None}]
    stages = selected_stages or recipe["stages"]
    for stage in stages:
        if stage not in ("native", "resized"):
            raise ValueError("evaluation stage must be native or resized")
        for quality in recipe["jpeg_qualities"]:
            result.append({"condition": f"jpeg_q{quality}", "stage": stage, "jpeg_quality": quality, "blur_sigma": None})
        for sigma in recipe["blur_sigmas"]:
            result.append({"condition": f"blur_s{sigma:g}", "stage": stage, "jpeg_quality": None, "blur_sigma": sigma})
        combined = recipe.get("combined")
        if combined:
            result.append({"condition": "blur_jpeg", "stage": stage, **combined})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["val_select", "official_test"], default="val_select")
    parser.add_argument("--final", action="store_true", help="explicitly freeze models/settings before opening official test")
    parser.add_argument("--per-class", type=int)
    parser.add_argument("--stages", nargs="+", choices=["native", "resized"])
    parser.add_argument("--device", default="gpu:0")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    records = verify_pair(args.runs_root)
    first = records["F04"]["config"]
    if args.split == "official_test":
        if not args.final:
            parser.error("official_test requires --final after freezing all choices")
        if args.per_class or any(records[r]["summary"]["scope"] != "full" for r in records):
            parser.error("pilot/subsample results cannot be presented as the official full test")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("evaluation output already exists; refusing to overwrite evidence")
    output.mkdir(parents=True, exist_ok=True)
    # Import only after CLI and comparison guards, keeping --help usable without Paddle.
    import paddle
    from src.train.enhancement import collect_predictions, implementation_hash, source_identity
    from src.data.enhancement_data import ImageStore, audit_source, read_manifest, choose_rows
    from src.data.paddle_adapter import PaddleManifestDataset
    from src.eval.enhancement_metrics import classification_metrics
    from src.models import build_model
    paddle.set_device(args.device)
    if file_hash(first["manifest"]) != records["F04"]["controlled_factors"]["manifest_sha256"]:
        raise ValueError("manifest changed since training")
    if implementation_hash() != records["F04"]["controlled_factors"]["implementation_sha256"]:
        raise ValueError("source changed since training; preserve original code or rerun a new experiment")
    source_args = argparse.Namespace(zip=first["source"].get("zip"), root=first["source"].get("root"), manifest=first["manifest"])
    if source_identity(source_args) != records["F04"]["controlled_factors"]["source_identity"]:
        raise ValueError("image source changed since training")
    rows = choose_rows(read_manifest(first["manifest"]), args.split, args.per_class, first["seed"])
    spec = {"split": args.split, "scope": records["F04"]["summary"]["scope"],
        "sample_ids_sha256": object_hash([r["sample_id"] for r in rows]),
        "manifest_sha256": file_hash(first["manifest"]), "n": len(rows),
        "conditions": conditions(first["evaluation"], args.stages),
        "frozen_before_official_test": args.final,
        "checkpoints": {r: records[r]["summary"]["checkpoint_sha256"] for r in records},
        "controlled_factors_hash": records["F04"]["summary"]["controlled_factors_hash"],
        "device": args.device, "runs_root": str(Path(args.runs_root).resolve())}
    write_json(output / "evaluation_plan.json", spec)
    store = ImageStore(root=source_args.root, archive=source_args.zip)
    result, aligned_ids, aligned_labels = [], None, None
    started = time.perf_counter()
    try:
        audit_source(rows, store)
        for run in ("F04", "F05"):
            model = build_model(pretrained=False)
            model.set_state_dict(paddle.load(str(Path(args.runs_root) / run / "best.pdparams")))
            for condition in spec["conditions"]:
                dataset = PaddleManifestDataset(rows, store, first["data"], seed=first["seed"],
                    condition={k: condition[k] for k in ("jpeg_quality", "blur_sigma")}, stage=condition["stage"])
                ids, y, prob = collect_predictions(model, dataset, args.batch_size or first["train"]["batch_size"], first["train"]["workers"])
                if aligned_ids is None:
                    aligned_ids, aligned_labels = ids, y.tolist()
                if ids != aligned_ids or y.tolist() != aligned_labels:
                    raise ValueError("evaluation samples not aligned across runs/conditions")
                metrics = classification_metrics(y, prob)
                row = {"run_id": run, "scope": spec["scope"], "split": args.split,
                    **condition, **metrics, "checkpoint_sha256": spec["checkpoints"][run],
                    "manifest_sha256": spec["manifest_sha256"]}
                result.append(row)
                write_csv(output / "augmentation_ablation.csv", result)
                predictions = [{"sample_id": i, "label": int(t), "p_real": float(p[0]),
                    "p_fake": float(p[1]), "prediction": int(p.argmax()), "correct": int(p.argmax()) == int(t)}
                    for i, t, p in zip(ids, y, prob)]
                write_csv(output / "predictions" / f"{run}_{condition['stage']}_{condition['condition']}.csv", predictions)
                print(f"{run} {condition['stage']} {condition['condition']}: n={metrics['n']} acc={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f}", flush=True)
        write_json(output / "evaluation_summary.json", {"status": "completed", "rows": len(result),
            "elapsed_seconds": time.perf_counter()-started, "pair_controls_verified": True,
            "plan_sha256": file_hash(output / "evaluation_plan.json"), "csv_sha256": file_hash(output / "augmentation_ablation.csv")})
    except BaseException as error:
        write_json(output / "evaluation_summary.json", {"status": "failed", "error": repr(error),
            "elapsed_seconds": time.perf_counter()-started})
        raise
    finally:
        store.close()


if __name__ == "__main__":
    main()

