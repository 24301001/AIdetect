"""Save features supplied by a deterministic frozen-backbone data loop."""
import argparse
import importlib
import json
import numpy as np
import paddle

REQUIRED_METADATA = ("split", "model_version", "preprocess")

def save_feature_cache(output, features, labels, generator_ids, sample_ids, metadata):
    missing = [key for key in REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ValueError("Cache metadata missing keys: {}".format(", ".join(missing)))
    if not (len(features) == len(labels) == len(generator_ids) == len(sample_ids)):
        raise ValueError("features and sample metadata lengths must match")
    np.savez_compressed(output, features=np.asarray(features), labels=np.asarray(labels),
                        generator_ids=np.asarray(generator_ids), sample_ids=np.asarray(sample_ids),
                        metadata=np.asarray(json.dumps(metadata, sort_keys=True)))

def extract_loader(model, loader, output, split, model_version, preprocess):
    """Extract one deterministic split through a frozen CLIP detector."""
    if any(not parameter.stop_gradient for parameter in model.backbone.parameters()):
        raise ValueError("Feature caching requires a fully frozen backbone")
    model.eval()
    features, labels, generators, samples = [], [], [], []
    with paddle.no_grad():
        for batch in loader:
            _, batch_features = model(batch["image"], return_features=True)
            features.extend(batch_features.numpy())
            labels.extend(batch["label"].numpy().tolist())
            generators.extend(batch.get("generator_id", ["real"] * len(batch["label"])))
            samples.extend(batch.get("sample_id", [str(len(samples) + i) for i in range(len(batch["label"]))]))
    save_feature_cache(output, features, labels, generators, samples,
                       {"split": split, "model_version": model_version, "preprocess": preprocess})

def load_factory(spec, args):
    module_name, function_name = spec.split(":", 1)
    return getattr(importlib.import_module(module_name), function_name)(args)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset-factory", required=True, help="Python entry point module:function returning (model, loader, metadata)")
    parser.add_argument("--split", required=True)
    args = parser.parse_args()
    model, loader, metadata = load_factory(args.dataset_factory, args)
    extract_loader(model, loader, args.output, args.split,
                   metadata["model_version"], metadata["preprocess"])

if __name__ == "__main__":
    main()
