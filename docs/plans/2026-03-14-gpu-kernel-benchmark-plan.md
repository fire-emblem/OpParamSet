# GPU Kernel Benchmark Dataset Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Generate reproducible markdown benchmark datasets for `softmax`, `topk`, and `gemm`, each with at least 200 PyTorch-style cases covering real workloads, edge cases, and data sizes from KB to hundreds of MB.

**Architecture:** Add a deterministic Python generator that writes the three markdown files from curated scenario templates and variant pools. Guard it with a stdlib `unittest` suite that validates file creation, line counts, parameter uniqueness, scenario coverage, dtype coverage, and size-range coverage.

**Tech Stack:** Python 3, `unittest`, markdown text files

---

### Task 1: Write the Failing Generation Test

**Files:**
- Create: `tests/test_benchmark_generation.py`
- Test: `tests/test_benchmark_generation.py`

**Step 1: Write the failing test**

```python
from scripts.generate_benchmark_cases import generate_all
```

Create tests that expect:
- `softmax/softmax_cases.md`
- `topk/topk_cases.md`
- `gemm/gemm_cases.md`

Each test should assert:
- file exists
- at least 200 lines
- contiguous `case_id`
- required scenarios and dtypes are present
- no duplicate parameter signatures
- at least one small case and one 100 MB+ case

**Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests.test_benchmark_generation -v`
Expected: FAIL with `ModuleNotFoundError` or import failure because the generator does not exist yet.

**Step 3: Write minimal implementation**

Create `scripts/generate_benchmark_cases.py` with:
- deterministic scenario templates
- per-operator generation functions
- deduplication
- markdown writer
- CLI entry point

**Step 4: Run test to verify it passes**

Run: `python3 -m unittest tests.test_benchmark_generation -v`
Expected: PASS

**Step 5: Commit**

Not possible here because `/home/cjxu/shape` is not a git repository.

### Task 2: Generate the Markdown Benchmark Files

**Files:**
- Modify: `scripts/generate_benchmark_cases.py`
- Create: `softmax/softmax_cases.md`
- Create: `topk/topk_cases.md`
- Create: `gemm/gemm_cases.md`

**Step 1: Run the generator**

Run: `python3 scripts/generate_benchmark_cases.py --output-dir /home/cjxu/shape`

**Step 2: Verify files are populated**

Run:
- `wc -l /home/cjxu/shape/softmax/softmax_cases.md`
- `wc -l /home/cjxu/shape/topk/topk_cases.md`
- `wc -l /home/cjxu/shape/gemm/gemm_cases.md`

Expected: each file has at least 200 lines.

**Step 3: Verify content shape**

Run: `python3 -m unittest tests.test_benchmark_generation -v`
Expected: PASS

**Step 4: Refine only if verification fails**

Adjust scenario templates or variant pools to restore:
- count floor
- coverage
- uniqueness
- size-span requirements

**Step 5: Commit**

Not possible here because `/home/cjxu/shape` is not a git repository.

### Task 3: Final Verification

**Files:**
- Test: `tests/test_benchmark_generation.py`

**Step 1: Run final verification**

Run: `python3 -m unittest tests.test_benchmark_generation -v`
Expected: PASS

**Step 2: Inspect final counts**

Run:
- `wc -l /home/cjxu/shape/softmax/softmax_cases.md`
- `wc -l /home/cjxu/shape/topk/topk_cases.md`
- `wc -l /home/cjxu/shape/gemm/gemm_cases.md`

Expected: each file remains at or above 200 lines after all refinements.

**Step 3: Report any residual constraints**

Document that the workspace is not under git, so the plan and outputs are local only.
