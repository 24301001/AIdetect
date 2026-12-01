"""Save features supplied by a deterministic frozen-backbone data loop."""
import argparse
import json
import numpy as np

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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.parse_args()
    parser.error("Connect the project DataLoader, frozen CLIP model, and deterministic transforms before extraction.")

if __name__ == "__main__":
    main()
