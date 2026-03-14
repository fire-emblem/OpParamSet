from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import prod
from pathlib import Path


DTYPE_BYTES = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "int32": 4,
}

MODEL_DIMS = {
    13,
    50,
    64,
    77,
    80,
    92,
    100,
    256,
    300,
    320,
    384,
    400,
    448,
    577,
    640,
    768,
    960,
    1024,
    1280,
    1500,
    1536,
    1560,
    1828,
    2048,
    2496,
    3072,
    4096,
    5000,
    5120,
    7168,
    8192,
    11008,
    12288,
    14336,
    18944,
    197,
    28672,
    27648,
    30522,
    51866,
    128256,
    151936,
    152064,
}


def numel(shape: tuple[int, ...]) -> int:
    return prod(shape)


def format_shape(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(value) for value in shape) + ")"


def is_power_of_two(value: int) -> bool:
    return value >= 2 and value & (value - 1) == 0


def alignment_tags(values: tuple[int, ...]) -> set[str]:
    tags: set[str] = set()
    for value in values:
        if is_power_of_two(value):
            tags.add("pow2")
        if value >= 3 and value % 2 == 1:
            tags.add("odd")
        if value >= 100 and value % 100 == 0:
            tags.add("hundred_multiple")
        if value >= 1000 and value % 1000 == 0:
            tags.add("thousand_multiple")
        if value in MODEL_DIMS:
            tags.add("model_common")
    return tags


@dataclass(frozen=True)
class CaseRecord:
    scenario: str
    fields: tuple[tuple[str, object], ...]
    approx_bytes: int
    tags: tuple[str, ...]


class CaseCollector:
    def __init__(self, operator: str) -> None:
        self.operator = operator
        self.records: list[CaseRecord] = []
        self.seen: set[tuple[object, ...]] = set()

    def add_softmax(
        self,
        scenario: str,
        shape: tuple[int, ...],
        dim: int,
        dtype: str,
        tags: list[str],
    ) -> None:
        signature = (shape, dim, dtype)
        if signature in self.seen:
            return
        self.seen.add(signature)
        merged_tags = tuple(sorted(set(tags) | alignment_tags(shape) | {scenario}))
        self.records.append(
            CaseRecord(
                scenario=scenario,
                fields=(
                    ("input_shape", shape),
                    ("dim", dim),
                    ("dtype", dtype),
                ),
                approx_bytes=numel(shape) * DTYPE_BYTES[dtype],
                tags=merged_tags,
            )
        )

    def add_topk(
        self,
        scenario: str,
        shape: tuple[int, ...],
        k: int,
        dim: int,
        largest: bool,
        sorted_output: bool,
        dtype: str,
        tags: list[str],
    ) -> None:
        signature = (shape, k, dim, largest, sorted_output, dtype)
        if signature in self.seen:
            return
        self.seen.add(signature)
        merged_tags = tuple(sorted(set(tags) | alignment_tags(shape) | {scenario}))
        self.records.append(
            CaseRecord(
                scenario=scenario,
                fields=(
                    ("input_shape", shape),
                    ("k", k),
                    ("dim", dim),
                    ("largest", largest),
                    ("sorted", sorted_output),
                    ("dtype", dtype),
                ),
                approx_bytes=numel(shape) * DTYPE_BYTES[dtype],
                tags=merged_tags,
            )
        )

    def add_gemm(
        self,
        scenario: str,
        a_shape: tuple[int, int],
        b_shape: tuple[int, int],
        trans_a: bool,
        trans_b: bool,
        dtype: str,
        tags: list[str],
    ) -> None:
        signature = (a_shape, b_shape, trans_a, trans_b, dtype)
        if signature in self.seen:
            return
        self.seen.add(signature)
        m = a_shape[1] if trans_a else a_shape[0]
        k_left = a_shape[0] if trans_a else a_shape[1]
        k_right = b_shape[1] if trans_b else b_shape[0]
        n = b_shape[0] if trans_b else b_shape[1]
        if k_left != k_right:
            raise ValueError(f"Incompatible GEMM shapes: {a_shape}, {b_shape}, {trans_a}, {trans_b}")
        approx_bytes = (numel(a_shape) + numel(b_shape) + (m * n)) * DTYPE_BYTES[dtype]
        merged_tags = tuple(
            sorted(set(tags) | alignment_tags(a_shape + b_shape) | {scenario})
        )
        self.records.append(
            CaseRecord(
                scenario=scenario,
                fields=(
                    ("a_shape", a_shape),
                    ("b_shape", b_shape),
                    ("trans_a", trans_a),
                    ("trans_b", trans_b),
                    ("dtype", dtype),
                ),
                approx_bytes=approx_bytes,
                tags=merged_tags,
            )
        )

    def render(self) -> list[str]:
        lines: list[str] = []
        for index, record in enumerate(self.records, start=1):
            pieces = [f"case_id={self.operator}_{index:04d}", f"scenario={record.scenario}"]
            for key, value in record.fields:
                if isinstance(value, tuple):
                    rendered_value = format_shape(value)
                else:
                    rendered_value = str(value)
                pieces.append(f"{key}={rendered_value}")
            pieces.append(f"approx_bytes={record.approx_bytes}")
            pieces.append(f"tags={','.join(record.tags)}")
            lines.append("- " + " | ".join(pieces))
        return lines


def choose_dtype(index: int, *, allow_int32: bool = False, prefer_low_precision: bool = False) -> str:
    if allow_int32:
        pool = ("float16", "bfloat16", "float32", "int32")
    elif prefer_low_precision:
        pool = ("float16", "bfloat16")
    else:
        pool = ("float16", "bfloat16", "float32")
    return pool[index % len(pool)]


def build_softmax_cases() -> list[str]:
    collector = CaseCollector("softmax")
    counter = 0

    for batch in (1, 2, 4, 8):
        for heads in (8, 16, 32):
            for seq in (64, 128, 256, 512, 1024):
                dim = -2 if counter % 7 == 0 else -1
                collector.add_softmax(
                    "llm_infer",
                    (batch, heads, seq, seq),
                    dim,
                    choose_dtype(counter, prefer_low_precision=seq >= 512),
                    ["attention", "prefill"],
                )
                counter += 1

    for batch in (1, 2, 4):
        for seq in (128, 512, 2048, 4095, 8192):
            for vocab in (32000, 50257):
                collector.add_softmax(
                    "llm_train",
                    (batch, seq, vocab),
                    -1,
                    choose_dtype(counter, prefer_low_precision=vocab >= 32000),
                    ["logits", "training"],
                )
                counter += 1

    cnn_shapes = [
        (1, 64, 56, 56),
        (8, 128, 28, 28),
        (16, 256, 14, 14),
        (32, 512, 7, 7),
        (4, 96, 112, 112),
        (2, 1000, 7, 7),
        (8, 21, 512, 512),
        (16, 80, 300, 300),
        (3, 63, 63, 63),
        (5, 257, 31, 31),
        (7, 384, 14, 14),
        (9, 640, 20, 20),
        (12, 768, 28, 28),
        (6, 1536, 7, 7),
        (10, 1001, 17, 17),
    ]
    for shape in cnn_shapes:
        for dim in (1, 2, 3):
            collector.add_softmax(
                "cnn",
                shape,
                dim,
                choose_dtype(counter, prefer_low_precision=numel(shape) >= 16 * 1024 * 1024),
                ["vision", "heatmap"],
            )
            counter += 1

    video_shapes = [
        (1, 8, 196, 768),
        (2, 16, 256, 512),
        (4, 32, 128, 384),
        (1, 64, 64, 1024),
        (2, 24, 197, 768),
        (3, 12, 257, 513),
        (1, 48, 400, 320),
        (2, 60, 300, 640),
        (4, 90, 225, 128),
        (8, 120, 49, 1000),
    ]
    for shape in video_shapes:
        for dim in (1, 2):
            collector.add_softmax(
                "video",
                shape,
                dim,
                choose_dtype(counter, prefer_low_precision=True),
                ["video_token", "temporal"],
            )
            counter += 1

    audio_shapes = [
        (1, 128, 80),
        (4, 256, 128),
        (8, 512, 257),
        (16, 1024, 513),
        (32, 3000, 80),
        (2, 4095, 128),
        (6, 1537, 257),
        (8, 2048, 513),
        (12, 1023, 1025),
        (3, 7000, 64),
    ]
    for shape in audio_shapes:
        for dim in (1, 2):
            collector.add_softmax(
                "audio",
                shape,
                dim,
                choose_dtype(counter, prefer_low_precision=True),
                ["spectrogram", "sequence"],
            )
            counter += 1

    nlp_shapes = [
        (4, 128, 30522),
        (8, 256, 4096),
        (16, 512, 768),
        (32, 1000, 1000),
        (2, 2048, 1536),
        (6, 511, 127),
        (12, 1024, 320),
        (3, 3000, 257),
        (5, 4095, 63),
        (1, 8192, 128),
    ]
    for shape in nlp_shapes:
        for dim in (1, 2):
            collector.add_softmax(
                "nlp_non_llm",
                shape,
                dim,
                choose_dtype(counter, prefer_low_precision=True),
                ["token_classification", "sequence"],
            )
            counter += 1

    recsys_shapes = [
        (64, 8, 1000),
        (128, 4, 1200),
        (256, 16, 500),
        (512, 2, 4096),
        (1024, 1, 1001),
        (2048, 8, 300),
        (3000, 4, 700),
        (1200, 12, 255),
        (4096, 3, 63),
        (8192, 5, 127),
    ]
    for shape in recsys_shapes:
        collector.add_softmax(
            "recsys_ads",
            shape,
            -1,
            choose_dtype(counter, prefer_low_precision=True),
            ["ranking", "group_score"],
        )
        counter += 1

    boundary_cases = [
        ("llm_infer", (1, 1, 511), -1, "float16", ["boundary"]),
        ("llm_train", (2, 7, 513), -1, "bfloat16", ["boundary"]),
        ("cnn", (4, 15, 1023), 2, "float32", ["boundary"]),
        ("video", (8, 31, 1025), 2, "float16", ["boundary"]),
        ("audio", (1, 63, 1537), 2, "bfloat16", ["boundary"]),
        ("nlp_non_llm", (2, 65, 4095), -1, "float16", ["boundary"]),
        ("recsys_ads", (3, 127, 255), -1, "float32", ["boundary"]),
        ("llm_infer", (5, 257, 511), -1, "float16", ["boundary"]),
        ("llm_train", (7, 769, 63), -1, "bfloat16", ["boundary"]),
        ("cnn", (9, 1001, 127), 1, "float16", ["boundary"]),
        ("video", (1, 3, 31, 31), 3, "float32", ["boundary"]),
        ("audio", (2, 5, 17, 513), 3, "float16", ["boundary"]),
        ("nlp_non_llm", (4, 7, 9, 511), 3, "bfloat16", ["boundary"]),
        ("recsys_ads", (6, 9, 1001), -1, "float16", ["boundary"]),
        ("llm_infer", (1, 13, 63, 63), -2, "float16", ["boundary", "attention"]),
        ("llm_train", (2, 17, 257), -1, "float32", ["boundary"]),
        ("cnn", (3, 19, 37, 37), 1, "bfloat16", ["boundary"]),
        ("video", (5, 21, 49, 257), 2, "float16", ["boundary"]),
        ("audio", (7, 23, 257), 1, "float32", ["boundary"]),
        ("nlp_non_llm", (9, 25, 1001), 2, "float16", ["boundary"]),
    ]
    for scenario, shape, dim, dtype, tags in boundary_cases:
        collector.add_softmax(scenario, shape, dim, dtype, tags)

    extreme_cases = [
        ("llm_infer", (4, 64, 8), -1, "float16", ["tiny"]),
        ("llm_train", (2, 32, 32), -1, "float32", ["tiny"]),
        ("cnn", (1, 64, 16, 16), 1, "float16", ["tiny"]),
        ("video", (1, 4, 16, 64), 2, "bfloat16", ["tiny"]),
        ("audio", (8, 16, 16), 1, "float16", ["tiny"]),
        ("llm_infer", (1, 8, 2048, 2048), -1, "float16", ["xlarge"]),
        ("llm_train", (2, 16, 2048, 2048), -1, "float16", ["xlarge"]),
        ("cnn", (8, 21, 1024, 1024), 1, "float16", ["xlarge"]),
        ("video", (2, 128, 512, 512), 1, "float16", ["xlarge"]),
        ("audio", (32, 8192, 1025), 2, "float16", ["xlarge"]),
        ("nlp_non_llm", (4, 4096, 32000), -1, "float16", ["xlarge"]),
        ("recsys_ads", (8192, 16, 4096), -1, "float16", ["xlarge"]),
        ("llm_infer", (1, 4, 4096, 4096), -1, "float16", ["xlarge"]),
        ("llm_train", (1, 2048, 64000), -1, "bfloat16", ["xlarge"]),
        ("cnn", (2, 1000, 512, 512), 1, "float16", ["xlarge"]),
    ]
    for scenario, shape, dim, dtype, tags in extreme_cases:
        collector.add_softmax(scenario, shape, dim, dtype, tags)

    canonical_cases = [
        ("llm_infer", (1, 32, 2048, 2048), -1, "bfloat16", ["canonical", "mistral_7b", "attention"]),
        ("llm_infer", (1, 64, 4096, 4096), -1, "float16", ["canonical", "llama2_70b", "attention", "gqa"]),
        ("llm_infer", (1, 32, 8192, 8192), -1, "bfloat16", ["canonical", "llama3_8b", "attention", "gqa", "long_context"]),
        ("llm_train", (1, 2048, 152064), -1, "bfloat16", ["canonical", "qwen2_5_7b", "deepseek_r1_distill", "logits"]),
        ("llm_infer", (1, 8192, 128256), -1, "bfloat16", ["canonical", "llama3_8b", "logits", "long_context"]),
        ("llm_infer", (1, 2048, 151936), -1, "bfloat16", ["canonical", "qwen3_30b_a3b", "logits"]),
        ("nlp_non_llm", (1, 12, 512, 512), -1, "float32", ["canonical", "bert_base", "attention"]),
        ("recsys_ads", (8192, 2, 8), -1, "float32", ["canonical", "mmoe_default", "expert_gate"]),
        ("recsys_ads", (10000, 2, 39, 39), -1, "float32", ["canonical", "autoint_default", "self_attention", "criteo_39_fields"]),
        ("recsys_ads", (128, 5), -1, "float32", ["canonical", "dien_test", "tiny_seq", "attention_softmax"]),
        ("recsys_ads", (128, 4, 6, 6), -1, "float32", ["canonical", "bst_test", "tiny_seq", "self_attention"]),
        ("nlp_non_llm", (1, 12, 64, 64), -1, "float32", ["canonical", "siglip_base_patch16_224_text", "attention"]),
        ("nlp_non_llm", (1, 8, 77, 77), -1, "float32", ["canonical", "clip_vit_b32_text", "attention"]),
        ("cnn", (1, 12, 196, 196), -1, "float32", ["canonical", "siglip_base_patch16_224_vision", "attention"]),
        ("cnn", (1, 12, 197, 197), -1, "float32", ["canonical", "vit_base_patch16_224", "attention"]),
        ("cnn", (1, 12, 50, 50), -1, "float32", ["canonical", "clip_vit_b32_vision", "attention"]),
        ("cnn", (1, 8, 100, 100), -1, "float32", ["canonical", "detr_resnet_50", "mask2former_swin_base", "query_attention"]),
        ("cnn", (1, 8, 300, 300), -1, "float32", ["canonical", "rtdetr_v2_r50vd", "decoder_attention"]),
        ("cnn", (1, 8, 900, 900), -1, "float32", ["canonical", "grounding_dino_base", "query_attention"]),
        ("cnn", (1, 8, 150, 150), -1, "float32", ["canonical", "oneformer_ade20k_swin_tiny", "query_attention"]),
        ("cnn", (1, 6, 1828, 1828), -1, "float32", ["canonical", "yolos_small", "full_sequence_attention"]),
        ("cnn", (1, 16, 577, 577), -1, "float32", ["canonical", "clip_vit_l14_336", "attention"]),
        ("cnn", (1, 16, 4096, 4096), -1, "float16", ["canonical", "sam_vit_huge", "attention"]),
        ("cnn", (1, 24, 4096, 4096), -1, "float16", ["canonical", "stable_diffusion_3_medium", "latent_attention"]),
        ("cnn", (1, 24, 4096, 77), -1, "float16", ["canonical", "stable_diffusion_3_medium", "clip_cross_attention"]),
        ("cnn", (1, 24, 4096, 256), -1, "float16", ["canonical", "stable_diffusion_3_medium", "t5_cross_attention"]),
        ("cnn", (2, 40, 4096, 77), -1, "float16", ["canonical", "stable_diffusion_v1_5", "cross_attention"]),
        ("cnn", (2, 64, 1024, 77), -1, "float16", ["canonical", "sdxl_base", "cross_attention"]),
        ("cnn", (1, 12, 256, 256), -1, "float32", ["canonical", "siglip2_base_patch16_224", "vision_attention"]),
        ("video", (8, 12, 196, 196), -1, "float16", ["canonical", "timesformer_base", "spatial_attention"]),
        ("video", (1, 12, 1568, 1568), -1, "float32", ["canonical", "videomae_base_kinetics400", "spatiotemporal_attention"]),
        ("audio", (4, 448, 51866), -1, "float16", ["canonical", "whisper_large_v3", "decoder_logits"]),
        ("llm_infer", (4096, 8), -1, "float32", ["canonical", "mixtral_8x7b", "router"]),
        ("llm_infer", (4096, 128), -1, "bfloat16", ["canonical", "qwen3_30b_a3b", "router"]),
    ]
    for scenario, shape, dim, dtype, tags in canonical_cases:
        collector.add_softmax(scenario, shape, dim, dtype, tags)

    return collector.render()


def add_topk_variants(
    collector: CaseCollector,
    scenario: str,
    shapes: list[tuple[int, ...]],
    k_values: tuple[int, ...],
    base_tags: list[str],
    *,
    allow_int32: bool = False,
    prefer_low_precision: bool = False,
    dim: int = -1,
) -> None:
    counter = len(collector.records)
    toggles = ((True, True), (True, False), (False, True), (False, False))
    for shape in shapes:
        for local_index, requested_k in enumerate(k_values):
            largest, sorted_output = toggles[(counter + local_index) % len(toggles)]
            collector.add_topk(
                scenario,
                shape,
                requested_k,
                dim,
                largest,
                sorted_output,
                choose_dtype(counter + local_index, allow_int32=allow_int32, prefer_low_precision=prefer_low_precision),
                base_tags,
            )
        counter += len(k_values)


def build_topk_cases() -> list[str]:
    collector = CaseCollector("topk")

    recsys_shapes = [
        (64, 1000),
        (128, 1200),
        (256, 2000),
        (512, 4000),
        (1024, 10000),
        (2048, 16000),
        (4096, 1001),
        (8192, 5000),
        (256, 12001),
        (1024, 16384),
        (3000, 3000),
        (1200, 7000),
    ]
    add_topk_variants(
        collector,
        "recsys_ads",
        recsys_shapes,
        (1, 10, 20, 50, 100),
        ["ranking", "candidate_selection"],
        allow_int32=True,
    )

    llm_infer_shapes = [
        (1, 128, 32000),
        (1, 512, 50257),
        (1, 1024, 65024),
        (1, 2048, 50000),
        (2, 512, 32768),
        (2, 1024, 32000),
        (4, 256, 50000),
        (1, 4095, 50257),
        (2, 256, 64000),
        (1, 3000, 32000),
    ]
    add_topk_variants(
        collector,
        "llm_infer",
        llm_infer_shapes,
        (1, 4, 10, 50),
        ["decode", "vocab_select"],
        prefer_low_precision=True,
    )

    llm_train_shapes = [
        (2, 1024, 32000),
        (1, 2048, 50000),
        (1, 4096, 32000),
        (2, 512, 65024),
        (4, 256, 50257),
    ]
    add_topk_variants(
        collector,
        "llm_train",
        llm_train_shapes,
        (1, 8, 20, 100),
        ["training", "logits_filter"],
        prefer_low_precision=True,
    )

    cnn_shapes = [
        (1, 3136, 1000),
        (8, 784, 1000),
        (16, 196, 80),
        (4, 3600, 21),
        (2, 4096, 1001),
        (8, 1024, 257),
        (12, 1600, 300),
        (6, 2500, 500),
        (10, 625, 1200),
        (3, 4095, 63),
    ]
    add_topk_variants(
        collector,
        "cnn",
        cnn_shapes,
        (1, 5, 20),
        ["proposal", "vision"],
    )

    video_shapes = [
        (1, 32, 4000),
        (2, 64, 2000),
        (4, 128, 1000),
        (8, 16, 8192),
        (2, 120, 3000),
        (3, 90, 4097),
        (1, 240, 1200),
        (6, 48, 5000),
        (4, 60, 1025),
        (8, 24, 16000),
    ]
    add_topk_variants(
        collector,
        "video",
        video_shapes,
        (1, 10),
        ["clip_score", "temporal"],
        prefer_low_precision=True,
    )

    audio_shapes = [
        (1, 1024, 1025),
        (4, 2048, 257),
        (8, 512, 513),
        (16, 3000, 80),
        (2, 4095, 128),
        (6, 1537, 257),
        (12, 1023, 63),
        (3, 7000, 1000),
        (5, 511, 4096),
        (10, 256, 1200),
    ]
    add_topk_variants(
        collector,
        "audio",
        audio_shapes,
        (1, 8),
        ["beam_search", "audio"],
    )

    nlp_shapes = [
        (4, 128, 30522),
        (8, 256, 4096),
        (16, 512, 768),
        (32, 1000, 1000),
        (2, 2048, 1536),
        (6, 511, 127),
        (12, 1024, 320),
        (3, 3000, 257),
        (5, 4095, 63),
        (1, 8192, 128),
    ]
    add_topk_variants(
        collector,
        "nlp_non_llm",
        nlp_shapes,
        (1, 10),
        ["retrieval", "sequence"],
    )

    boundary_shapes = [
        ("llm_infer", (16, 64), (1, 8)),
        ("llm_train", (32, 127), (1, 16)),
        ("cnn", (64, 255), (1, 32)),
        ("video", (8, 511), (1, 64)),
        ("audio", (4, 1023), (1, 128)),
        ("nlp_non_llm", (2, 1025), (1, 200)),
        ("recsys_ads", (1, 2049), (1, 50)),
        ("llm_infer", (3, 4097), (1, 100)),
        ("llm_train", (2, 1001), (1, 20)),
        ("cnn", (1, 12001), (1, 200)),
        ("video", (1, 32000), (1, 128)),
        ("audio", (2, 50000), (1, 64)),
        ("nlp_non_llm", (1, 512, 1001), (1, 20)),
        ("recsys_ads", (4, 63, 511), (1, 16)),
        ("llm_infer", (1, 2048, 50000), (1, 100)),
    ]
    for index, (scenario, shape, k_values) in enumerate(boundary_shapes):
        for requested_k in k_values:
            largest = index % 2 == 0
            sorted_output = index % 3 != 0
            collector.add_topk(
                scenario,
                shape,
                requested_k,
                -1,
                largest,
                sorted_output,
                choose_dtype(index + requested_k, allow_int32=True, prefer_low_precision=numel(shape) > 10_000_000),
                ["boundary"],
            )

    canonical_cases = [
        ("llm_infer", (4096, 8), 2, -1, True, True, "float32", ["canonical", "mixtral_8x7b", "router"]),
        ("llm_infer", (4096, 128), 8, -1, True, True, "bfloat16", ["canonical", "qwen3_30b_a3b", "router"]),
        ("llm_infer", (1, 2048, 152064), 10, -1, True, True, "bfloat16", ["canonical", "qwen2_5_7b", "deepseek_r1_distill", "decode"]),
        ("llm_infer", (1, 8192, 128256), 10, -1, True, True, "bfloat16", ["canonical", "llama3_8b", "decode", "long_context"]),
        ("llm_infer", (1, 2048, 151936), 10, -1, True, True, "bfloat16", ["canonical", "qwen3_30b_a3b", "decode"]),
        ("audio", (4, 448, 51866), 10, -1, True, True, "float16", ["canonical", "whisper_large_v3", "decode"]),
        ("nlp_non_llm", (1, 512, 30522), 10, -1, True, True, "float32", ["canonical", "bert_base", "mlm"]),
        ("cnn", (256, 1000), 5, -1, True, True, "float32", ["canonical", "resnet50_imagenet1k", "classification"]),
        ("video", (1, 400), 5, -1, True, True, "float32", ["canonical", "videomae_base_kinetics400", "classification"]),
        ("cnn", (1, 100, 92), 5, -1, True, True, "float32", ["canonical", "detr_resnet_50", "yolos_small", "class_logits"]),
        ("cnn", (1, 300, 80), 5, -1, True, True, "float32", ["canonical", "rtdetr_v2_r50vd", "class_logits"]),
        ("cnn", (1, 150, 151), 5, -1, True, True, "float32", ["canonical", "oneformer_ade20k_swin_tiny", "class_logits"]),
    ]
    for scenario, shape, k_value, dim, largest, sorted_output, dtype, tags in canonical_cases:
        collector.add_topk(
            scenario,
            shape,
            k_value,
            dim,
            largest,
            sorted_output,
            dtype,
            tags,
        )

    return collector.render()


def gemm_shapes(m: int, k: int, n: int, trans_a: bool, trans_b: bool) -> tuple[tuple[int, int], tuple[int, int]]:
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    return a_shape, b_shape


def build_gemm_cases() -> list[str]:
    collector = CaseCollector("gemm")
    counter = 0

    models = [
        (4096, 11008),
        (5120, 13824),
        (7168, 18432),
        (8192, 24576),
    ]
    for tokens in (1, 16, 64, 128, 512):
        for hidden, ffn in models:
            for role, n, tags in (
                ("attn_proj", hidden, ["attention", "projection"]),
                ("fused_qkv", hidden * 3, ["attention", "fused_qkv"]),
                ("ffn_up", ffn, ["ffn", "up_proj"]),
            ):
                a_shape, b_shape = gemm_shapes(tokens, hidden, n, False, False)
                collector.add_gemm(
                    "llm_infer",
                    a_shape,
                    b_shape,
                    False,
                    False,
                    choose_dtype(counter, prefer_low_precision=tokens >= 64 or role != "attn_proj"),
                    tags,
                )
                counter += 1

    for tokens in (256, 512, 1024, 1537, 2048):
        for hidden, ffn in models:
            for role, k_value, n_value, tags in (
                ("attn_out", hidden, hidden, ["attention", "train_proj"]),
                ("ffn_down", ffn, hidden, ["ffn", "down_proj"]),
            ):
                a_shape, b_shape = gemm_shapes(tokens, k_value, n_value, False, False)
                collector.add_gemm(
                    "llm_train",
                    a_shape,
                    b_shape,
                    False,
                    False,
                    choose_dtype(counter, prefer_low_precision=True),
                    tags,
                )
                counter += 1

    cnn_bases = [
        (12544, 147, 64),
        (25088, 64, 64),
        (6272, 576, 128),
        (1568, 1152, 256),
        (392, 2304, 512),
        (3136, 576, 128),
        (784, 4608, 256),
        (196, 9216, 512),
        (1024, 640, 1000),
        (4096, 1536, 80),
    ]
    for m, k, n in cnn_bases:
        for variant in range(4):
            trans_b = variant == 3
            adj_m = m + (1 if variant == 2 else 0)
            adj_k = k + (1 if variant == 2 else 0)
            adj_n = n + (64 if variant == 1 else 0)
            a_shape, b_shape = gemm_shapes(adj_m, adj_k, adj_n, False, trans_b)
            collector.add_gemm(
                "cnn",
                a_shape,
                b_shape,
                False,
                trans_b,
                choose_dtype(counter + variant, prefer_low_precision=adj_m * adj_n > 8_000_000),
                ["im2col", "vision"],
            )
        counter += 4

    video_bases = [
        (6272, 768, 768),
        (12544, 768, 1024),
        (4096, 1024, 768),
        (2048, 1536, 512),
        (8192, 640, 320),
    ]
    for m, k, n in video_bases:
        variants = [
            (m, k, n, False, False),
            (m, k, n + 1, False, False),
            (m + 1, k + 1, n + 1, False, False),
            (m, k, n, False, True),
            (m // 2, k, n * 2, False, False),
        ]
        for variant_index, (adj_m, adj_k, adj_n, trans_a, trans_b) in enumerate(variants):
            a_shape, b_shape = gemm_shapes(adj_m, adj_k, adj_n, trans_a, trans_b)
            collector.add_gemm(
                "video",
                a_shape,
                b_shape,
                trans_a,
                trans_b,
                choose_dtype(counter + variant_index, prefer_low_precision=True),
                ["projection", "temporal"],
            )
        counter += len(variants)

    audio_bases = [
        (1024, 80, 256),
        (2048, 128, 512),
        (4096, 257, 768),
        (3000, 513, 1024),
        (1537, 1025, 320),
    ]
    for m, k, n in audio_bases:
        variants = [
            (m, k, n, False, False),
            (m, k, n + 1, False, False),
            (m + 1, k + 1, n, False, False),
            (m, k, n, False, True),
            (max(1, m // 2), k * 2, n, False, False),
        ]
        for variant_index, (adj_m, adj_k, adj_n, trans_a, trans_b) in enumerate(variants):
            a_shape, b_shape = gemm_shapes(adj_m, adj_k, adj_n, trans_a, trans_b)
            collector.add_gemm(
                "audio",
                a_shape,
                b_shape,
                trans_a,
                trans_b,
                choose_dtype(counter + variant_index),
                ["encoder", "spectrogram"],
            )
        counter += len(variants)

    nlp_bases = [
        (128, 768, 3072),
        (512, 1024, 4096),
        (1024, 1536, 4096),
        (3000, 320, 1000),
        (4095, 257, 1537),
    ]
    for m, k, n in nlp_bases:
        variants = [
            (m, k, n, False, False),
            (m, k + 1, n, False, False),
            (m + 1, k, n + 1, False, False),
            (m, k, n, False, True),
        ]
        for variant_index, (adj_m, adj_k, adj_n, trans_a, trans_b) in enumerate(variants):
            a_shape, b_shape = gemm_shapes(adj_m, adj_k, adj_n, trans_a, trans_b)
            collector.add_gemm(
                "nlp_non_llm",
                a_shape,
                b_shape,
                trans_a,
                trans_b,
                choose_dtype(counter + variant_index),
                ["mlp", "sequence"],
            )
        counter += len(variants)

    recsys_bases = [
        (4096, 128, 1024),
        (8192, 256, 2048),
        (12000, 320, 1000),
        (3000, 768, 4096),
        (1000, 1536, 12000),
    ]
    for m, k, n in recsys_bases:
        variants = [
            (m, k, n, False, False),
            (m, k, n + 1, False, False),
            (m + 1, k + 1, n, False, False),
            (m, k, n, False, True),
        ]
        for variant_index, (adj_m, adj_k, adj_n, trans_a, trans_b) in enumerate(variants):
            a_shape, b_shape = gemm_shapes(adj_m, adj_k, adj_n, trans_a, trans_b)
            collector.add_gemm(
                "recsys_ads",
                a_shape,
                b_shape,
                trans_a,
                trans_b,
                choose_dtype(counter + variant_index, prefer_low_precision=adj_n >= 4096),
                ["ranking_mlp", "wide_projection"],
            )
        counter += len(variants)

    boundary_cases = [
        ("llm_infer", 8, 64, 64, False, False, "float16", ["tiny"]),
        ("llm_train", 16, 127, 255, False, False, "float32", ["boundary"]),
        ("cnn", 31, 63, 127, False, False, "bfloat16", ["boundary"]),
        ("video", 65, 129, 257, False, True, "float16", ["boundary"]),
        ("audio", 127, 255, 511, True, False, "float32", ["boundary"]),
        ("nlp_non_llm", 255, 511, 1023, False, False, "float16", ["boundary"]),
        ("recsys_ads", 1000, 1001, 12000, False, False, "bfloat16", ["boundary"]),
        ("llm_infer", 2048, 4096, 11008, False, False, "float16", ["xlarge"]),
        ("llm_train", 1024, 8192, 24576, False, False, "float16", ["xlarge"]),
        ("cnn", 4096, 3072, 1000, False, False, "float16", ["xlarge"]),
    ]
    for scenario, m, k, n, trans_a, trans_b, dtype, tags in boundary_cases:
        a_shape, b_shape = gemm_shapes(m, k, n, trans_a, trans_b)
        collector.add_gemm(scenario, a_shape, b_shape, trans_a, trans_b, dtype, tags)

    canonical_cases = [
        ("llm_infer", 2048, 4096, 14336, False, False, "bfloat16", ["canonical", "mistral_7b", "ffn", "up_proj"]),
        ("llm_infer", 8192, 4096, 14336, False, False, "bfloat16", ["canonical", "llama3_8b", "ffn", "up_proj", "long_context"]),
        ("llm_train", 4096, 8192, 28672, False, False, "float16", ["canonical", "llama2_70b", "ffn", "up_proj", "gqa"]),
        ("llm_infer", 8192, 4096, 1024, False, False, "bfloat16", ["canonical", "llama3_8b", "kv_proj", "gqa", "long_context"]),
        ("llm_train", 4096, 8192, 1024, False, False, "float16", ["canonical", "llama2_70b", "kv_proj", "gqa"]),
        ("llm_infer", 2048, 3584, 18944, False, False, "bfloat16", ["canonical", "qwen2_5_7b", "ffn", "up_proj"]),
        ("llm_infer", 2048, 2048, 6144, False, False, "bfloat16", ["canonical", "qwen3_30b_a3b", "shared_mlp"]),
        ("llm_train", 1024, 5120, 27648, False, False, "bfloat16", ["canonical", "deepseek_r1_distill_qwen_32b", "ffn", "up_proj"]),
        ("cnn", 100, 256, 2048, False, False, "float32", ["canonical", "detr_resnet_50", "mask2former_swin_base", "query_ffn"]),
        ("cnn", 300, 256, 1024, False, False, "float32", ["canonical", "rtdetr_v2_r50vd", "decoder_ffn"]),
        ("cnn", 900, 256, 2048, False, False, "float32", ["canonical", "grounding_dino_base", "query_ffn"]),
        ("cnn", 150, 256, 2048, False, False, "float32", ["canonical", "oneformer_ade20k_swin_tiny", "query_ffn"]),
        ("nlp_non_llm", 64, 768, 3072, False, False, "float32", ["canonical", "siglip_base_patch16_224_text", "mlp"]),
        ("nlp_non_llm", 77, 512, 2048, False, False, "float32", ["canonical", "clip_vit_b32_text", "mlp"]),
        ("cnn", 50, 768, 3072, False, False, "float32", ["canonical", "clip_vit_b32_vision", "mlp"]),
        ("cnn", 196, 768, 3072, False, False, "float32", ["canonical", "siglip_base_patch16_224_vision", "mlp"]),
        ("cnn", 197, 768, 3072, False, False, "float32", ["canonical", "vit_base_patch16_224", "mlp"]),
        ("cnn", 1828, 384, 1536, False, False, "float32", ["canonical", "yolos_small", "mlp"]),
        ("cnn", 577, 1024, 4096, False, False, "float32", ["canonical", "clip_vit_l14_336", "mlp"]),
        ("cnn", 4096, 1280, 5120, False, False, "float16", ["canonical", "sam_vit_huge", "mlp"]),
        ("cnn", 256, 768, 3072, False, False, "float32", ["canonical", "siglip2_base_patch16_224", "mlp"]),
        ("cnn", 256, 4096, 1536, False, False, "float16", ["canonical", "stable_diffusion_3_medium", "caption_projection"]),
        ("cnn", 512, 4096, 3072, False, False, "float16", ["canonical", "flux_1_dev", "text_projection"]),
        ("cnn", 77, 768, 320, False, False, "float16", ["canonical", "stable_diffusion_v1_5", "kv_proj"]),
        ("cnn", 4096, 320, 320, False, False, "float16", ["canonical", "stable_diffusion_v1_5", "q_proj"]),
        ("cnn", 77, 2048, 640, False, False, "float16", ["canonical", "sdxl_base", "kv_proj"]),
        ("cnn", 1024, 640, 640, False, False, "float16", ["canonical", "sdxl_base", "q_proj"]),
        ("video", 1568, 768, 3072, False, False, "float32", ["canonical", "videomae_base_kinetics400", "mlp"]),
        ("audio", 1500, 1280, 5120, False, False, "float16", ["canonical", "whisper_large_v3", "encoder_ffn"]),
        ("audio", 5000, 1024, 4096, False, False, "float16", ["canonical", "wav2vec2_bert_2", "ffn"]),
        ("recsys_ads", 2048, 13, 512, False, False, "float32", ["canonical", "dlrm", "bottom_mlp"]),
        ("recsys_ads", 10000, 1560, 400, False, False, "float32", ["canonical", "autoint_default", "dnn", "criteo_39_fields"]),
        ("recsys_ads", 640, 4, 4, False, False, "float32", ["canonical", "dien_test", "tiny_seq", "bilinear_attention"]),
        ("recsys_ads", 768, 8, 8, False, False, "float32", ["canonical", "bst_test", "tiny_seq", "transformer_ffn"]),
        ("recsys_ads", 390000, 40, 40, False, False, "float32", ["canonical", "autoint_default", "qkv_projection", "criteo_39_fields"]),
        ("recsys_ads", 8192, 1560, 300, False, False, "float32", ["canonical", "deepfm_default", "criteo_39_fields_inferred"]),
        ("recsys_ads", 8192, 1560, 500, False, False, "float32", ["canonical", "xdeepfm_default", "criteo_39_fields_inferred"]),
        ("recsys_ads", 8192, 1248, 1024, False, False, "float32", ["canonical", "dcn_default", "criteo_39_fields_inferred"]),
        ("recsys_ads", 128, 2496, 512, False, False, "float32", ["canonical", "ple_default", "expert_input", "criteo_39_fields_inferred"]),
        ("recsys_ads", 128, 128, 64, False, False, "float32", ["canonical", "ple_default", "gate_or_tower"]),
        ("recsys_ads", 8192, 512, 256, False, False, "float32", ["canonical", "mmoe_default", "expert_hidden"]),
        ("recsys_ads", 8192, 256, 128, False, False, "float32", ["canonical", "mmoe_default", "expert_hidden"]),
        ("recsys_ads", 8192, 128, 64, False, False, "float32", ["canonical", "mmoe_default", "gate_or_tower"]),
        ("recsys_ads", 2048, 512, 256, False, False, "float32", ["canonical", "dlrm", "bottom_mlp"]),
        ("recsys_ads", 2048, 256, 64, False, False, "float32", ["canonical", "dlrm", "bottom_mlp"]),
    ]
    for scenario, m, k, n, trans_a, trans_b, dtype, tags in canonical_cases:
        a_shape, b_shape = gemm_shapes(m, k, n, trans_a, trans_b)
        collector.add_gemm(scenario, a_shape, b_shape, trans_a, trans_b, dtype, tags)

    return collector.render()


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_all(root: Path) -> None:
    outputs = {
        root / "softmax" / "softmax_cases.md": build_softmax_cases(),
        root / "topk" / "topk_cases.md": build_topk_cases(),
        root / "gemm" / "gemm_cases.md": build_gemm_cases(),
    }
    for path, lines in outputs.items():
        write_lines(path, lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown benchmark case corpora.")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Output root directory.")
    args = parser.parse_args()
    generate_all(args.output_dir.resolve())


if __name__ == "__main__":
    main()
