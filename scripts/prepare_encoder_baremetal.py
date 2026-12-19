#!/usr/bin/env python3
"""Prepare a runtime encoder test from consecutively chained block fixtures."""

import argparse
import json
from pathlib import Path

import numpy as np

from deit_tiny_quantization import fixed_point_multiplier
from prepare_attention_baremetal import requantize_context
from prepare_query_projection_baremetal import write_array


def load_chain(paths):
    if not paths:
        raise ValueError("at least one block output is required")
    blocks = []
    identity = None
    for index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            block = {key: archive[key] for key in archive.files}
        metadata = json.loads(str(block["metadata_json"]))
        current_identity = tuple(metadata[key] for key in
                                 ("checkpoint", "checkpoint_revision", "sources",
                                  "preprocessing"))
        current_identity += (metadata.get("evaluation_source"),)
        if metadata["layer_index"] != index:
            raise ValueError(f"{path}: expected layer {index}")
        if identity is not None and current_identity != identity:
            raise ValueError(f"{path}: checkpoint, preprocessing, or inputs differ")
        identity = current_identity
        for key in ("input", "output"):
            if block[key].shape != (197, 192) or block[key].dtype != np.int8:
                raise ValueError(f"{path}: invalid {key} shape or dtype")
        if blocks:
            previous = blocks[-1]
            expected, _, _ = requantize_context(
                previous["output"], float(previous["output_scale"]),
                int(previous["output_zero_point"]), float(block["input_scale"]),
                int(block["input_zero_point"]))
            if not np.array_equal(expected, block["input"]):
                raise ValueError(f"{path}: input does not match previous block output")
        blocks.append(block)
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-output", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    blocks = load_chain(args.block_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="ascii") as out:
        out.write("#ifndef ENCODER_FIXTURE_H\n#define ENCODER_FIXTURE_H\n")
        out.write(f"#define ENCODER_LAYER_COUNT {len(blocks)}\n")
        for index in range(len(blocks)):
            out.write(f"void encoder_layer_{index}(const int8_t *, int8_t *);\n")
        write_array(out, "int8_t", "encoder_input", blocks[0]["input"], aligned=True)
        for index, block in enumerate(blocks):
            write_array(out, "int8_t", f"encoder_expected_{index}", block["output"])
        out.write("static const struct encoder_layer encoder_layers[] = {\n")
        for index, block in enumerate(blocks):
            if index:
                previous = blocks[index - 1]
                multiplier, shift = fixed_point_multiplier(
                    float(previous["output_scale"]) / float(block["input_scale"]))
                previous_zero = int(previous["output_zero_point"])
            else:
                multiplier, shift, previous_zero = 0, 0, 0
            out.write(f"    {{encoder_layer_{index}, encoder_expected_{index}, "
                      f"{multiplier}, {shift}, {previous_zero}, "
                      f"{int(block['input_zero_point'])}}},\n")
        out.write("};\n#endif\n")
    print(f"Prepared {len(blocks)} runtime encoder layers in {args.output}")


if __name__ == "__main__":
    main()
