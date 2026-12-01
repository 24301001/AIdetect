"""Save features supplied by a deterministic frozen-backbone data loop."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import paddle

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

REQUIRED_METADATA = ("split", "model_version", "preprocess")

def save_feature_cache(output, features, labels, generator_ids, sample_ids, metadata):
    missing = [key for key in REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ValueError("Cache metadata missing keys: {}".format(", ".join(missing)))
    if not (len(features) == len(labels) == len(generator_ids) == len(sample_ids)):
        raise ValueError("features and sample metadata lengths must match")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, features=np.asarray(features), labels=np.asarray(labels),
                        generator_ids=np.asarray(generator_ids), sample_ids=np.asarray(sample_ids),
                        metadata=np.asarray(json.dumps(metadata, sort_keys=True)))

def extract_loader(model, loader, output, split, model_version, preprocess,
                   feature_type="projected", deterministic=False):
    """Cache backbone embeddings or all 12 CLS blocks for one deterministic split."""
    if any(not parameter.stop_gradient for parameter in model.backbone.parameters()):
        raise ValueError("Feature caching requires a fully frozen backbone")
    if not deterministic:
        raise ValueError("Feature caching requires deterministic preprocessing")
    if feature_type not in ("projected", "intermediate"):
        raise ValueError("feature_type must be 'projected' or 'intermediate'")
    model.eval()
    features, labels, generators, samples = [], [], [], []
    with paddle.no_grad():
        for batch in loader:
            if feature_type == "intermediate":
                _, batch_features = model.backbone(batch["image"], return_intermediate=True)
            else:
                batch_features = model.backbone(batch["image"])
            features.extend(batch_features.numpy())
            labels.extend(batch["label"].numpy().tolist())
            batch_generators = batch.get("generator_id", ["real"] * len(batch["label"]))
            if hasattr(batch_generators, "numpy"):
                batch_generators = batch_generators.numpy().tolist()
            generators.extend(batch_generators)
            batch_samples = batch.get("sample_id", [str(len(samples) + i) for i in range(len(batch["label"]))])
            if hasattr(batch_samples, "numpy"):
                batch_samples = batch_samples.numpy().tolist()
            samples.extend(batch_samples)
    save_feature_cache(output, features, labels, generators, samples,
                       {"split": split, "model_version": model_version,
                        "preprocess": preprocess, "feature_type": feature_type,
                        "deterministic": True})

def load_factory(spec, args):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)(args)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-factory", required=True, help="Python entry point module:function returning (model, loader, metadata)")
    parser.add_argument("--split", required=True)
    parser.add_argument("--feature-type", choices=("projected", "intermediate"), default="projected")
    args = parser.parse_args()
    model, loader, metadata = load_factory(args.dataset_factory, args)
    extract_loader(model, loader, args.output, args.split,
                   metadata["model_version"], metadata["preprocess"],
                   args.feature_type, metadata.get("deterministic", False))

if __name__ == "__main__":
    main()
