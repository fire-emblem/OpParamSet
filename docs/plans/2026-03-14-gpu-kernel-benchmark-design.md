# GPU Kernel Benchmark Dataset Design

## Goal

Build a reproducible benchmark corpus for `softmax`, `topk`, and `gemm` using PyTorch-style parameters. Each operator lives in its own directory and markdown file, with one test case per line and at least 200 cases per operator.

## Output Layout

- `softmax/softmax_cases.md`
- `topk/topk_cases.md`
- `gemm/gemm_cases.md`

## Dataset Strategy

Use a layered hybrid approach:

1. Start from real workload templates from:
   - large-model inference
   - large-model training
   - CNN / classic vision
   - video
   - audio
   - non-LLM NLP
   - ads / recommendation / ranking
2. Expand each template with systematic size variants:
   - powers of two
   - multiples of one hundred
   - multiples of one thousand
   - odd and misaligned sizes
   - model-common hidden sizes
3. Control approximate data volume so each operator spans from a few KB to a few hundred MB.

## Line Format

Each markdown file contains only bullet lines. Every line is a single benchmark item in a parseable `key=value` form.

### Softmax

```md
- case_id=softmax_0001 | scenario=llm_infer | input_shape=(8, 2048, 4096) | dim=-1 | dtype=float16 | approx_bytes=134217728 | tags=pow2,transformer,large_hidden
```

### TopK

```md
- case_id=topk_0001 | scenario=recsys_ads | input_shape=(4096, 1001) | k=10 | dim=-1 | largest=True | sorted=True | dtype=float32 | approx_bytes=16400384 | tags=ranking,odd,thousand_multiple
```

### GEMM

```md
- case_id=gemm_0001 | scenario=llm_train | a_shape=(8192, 4096) | b_shape=(4096, 11008) | trans_a=False | trans_b=False | dtype=float16 | approx_bytes=337641472 | tags=llm,ffn,non_pow2_k
```

## Coverage Rules

- Each operator must contain at least 200 cases. The implementation target is 240 cases per operator.
- Each file must cover all scenario families:
  - `llm_infer`
  - `llm_train`
  - `cnn`
  - `video`
  - `audio`
  - `nlp_non_llm`
  - `recsys_ads`
- Each file must contain:
  - power-of-two dimensions
  - multiples of 100
  - multiples of 1000
  - odd / misaligned dimensions
- Each file must contain both:
  - small cases in the KB range
  - large cases in the 100 MB+ range

## Operator-Specific Rules

### Softmax

- Emphasize `dim=-1`, but include `dim=0/1/2/3` where meaningful.
- Cover 2D, 3D, and 4D shapes.
- Focus on attention scores, logits, image tensors, video tensors, spectrogram-like tensors, and ranking groups.

### TopK

- Emphasize `dim=-1`, but include alternate dimensions for 3D tensors.
- Cover a range of `k` values such as `1, 2, 4, 8, 10, 16, 20, 32, 50, 64, 100, 128, 200`.
- Vary `largest` and `sorted`.
- Include `float16`, `bfloat16`, `float32`, and `int32`.

### GEMM

- Focus on realistic `M/N/K` patterns from attention projections, FFN projections, CNN `im2col`, video projection, audio encoders, NLP MLPs, and recommendation models.
- Include mainly `trans_a=False` and `trans_b=False`, with a smaller set of transposed boundary cases.
- Include `float16`, `bfloat16`, and `float32`.

## Validation Rules

- Files must exist in the requested directories.
- `case_id` values must be contiguous per operator.
- No strict duplicate parameter combinations are allowed within an operator.
- Lines must remain easy to parse with simple string splitting.

## Known Constraint

The workspace is not a git repository, so this design doc can be written locally but cannot be committed as requested by the brainstorming workflow.
