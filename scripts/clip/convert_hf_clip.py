"""Convert an OpenAI/Hugging Face CLIP ViT-B/16 checkpoint to Paddle format."""
import argparse
from pathlib import Path
import sys

import paddle
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.clip.backbone import CLIPBackbone


def convert(source_path, output_path):
    source = torch.load(source_path, map_location="cpu", weights_only=True)
    target_model = CLIPBackbone()
    target = target_model.state_dict()
    converted = {}

    def assign(target_key, source_key, transpose=False, reshape=None):
        value = source[source_key].detach().cpu()
        if transpose:
            value = value.transpose(0, 1)
        if reshape is not None:
            value = value.reshape(reshape)
        converted[target_key] = paddle.to_tensor(value.numpy())

    assign("conv1.weight", "vision_model.embeddings.patch_embedding.weight")
    assign("class_embedding", "vision_model.embeddings.class_embedding", reshape=[1, 1, 768])
    assign("positional_embedding", "vision_model.embeddings.position_embedding.weight", reshape=[1, 197, 768])
    assign("ln_pre.weight", "vision_model.pre_layrnorm.weight")
    assign("ln_pre.bias", "vision_model.pre_layrnorm.bias")
    assign("ln_post.weight", "vision_model.post_layernorm.weight")
    assign("ln_post.bias", "vision_model.post_layernorm.bias")
    assign("projection", "visual_projection.weight", transpose=True)

    for index in range(12):
        source_prefix = "vision_model.encoder.layers.{}".format(index)
        target_prefix = "blocks.{}".format(index)
        for target_name, source_name in (("ln_1", "layer_norm1"), ("ln_2", "layer_norm2")):
            for parameter in ("weight", "bias"):
                assign("{}.{}.{}".format(target_prefix, target_name, parameter),
                       "{}.{}.{}".format(source_prefix, source_name, parameter))
        for target_name, source_name in (("q_proj", "q_proj"), ("k_proj", "k_proj"),
                                         ("v_proj", "v_proj"), ("out_proj", "out_proj")):
            for parameter in ("weight", "bias"):
                assign("{}.attn.{}.{}".format(target_prefix, target_name, parameter),
                       "{}.self_attn.{}.{}".format(source_prefix, source_name, parameter),
                       transpose=parameter == "weight")
        for target_name, source_name in (("mlp.0", "mlp.fc1"), ("mlp.2", "mlp.fc2")):
            for parameter in ("weight", "bias"):
                assign("{}.{}.{}".format(target_prefix, target_name, parameter),
                       "{}.{}.{}".format(source_prefix, source_name, parameter),
                       transpose=parameter == "weight")

    expected = set(target)
    actual = set(converted)
    missing, unexpected = sorted(expected - actual), sorted(actual - expected)
    mismatches = {key: (list(converted[key].shape), list(target[key].shape))
                  for key in sorted(expected & actual)
                  if list(converted[key].shape) != list(target[key].shape)}
    if missing or unexpected or mismatches:
        raise ValueError("Checkpoint mapping mismatch: missing={}, unexpected={}, shapes={}".format(
            missing, unexpected, mismatches))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    paddle.save(converted, str(output_path))
    return len(converted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print("converted_tensors={}".format(convert(args.input, args.output)))


if __name__ == "__main__":
    main()
