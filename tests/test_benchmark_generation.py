import tempfile
import unittest
from pathlib import Path

from scripts.generate_benchmark_cases import generate_all


REQUIRED_SCENARIOS = {
    "llm_infer",
    "llm_train",
    "cnn",
    "video",
    "audio",
    "nlp_non_llm",
    "recsys_ads",
}

EXPECTED_DTYPES = {
    "softmax": {"float16", "bfloat16", "float32"},
    "topk": {"float16", "bfloat16", "float32", "int32"},
    "gemm": {"float16", "bfloat16", "float32"},
}

SIGNATURE_FIELDS = {
    "softmax": ("input_shape", "dim", "dtype"),
    "topk": ("input_shape", "k", "dim", "largest", "sorted", "dtype"),
    "gemm": ("a_shape", "b_shape", "trans_a", "trans_b", "dtype"),
}

CANONICAL_CASES = {
    "softmax": (
        {
            "scenario": "llm_infer",
            "input_shape": "(1, 32, 2048, 2048)",
            "dim": "-1",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(1, 64, 4096, 4096)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(1, 32, 8192, 8192)",
            "dim": "-1",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_train",
            "input_shape": "(1, 2048, 152064)",
            "dim": "-1",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(1, 8192, 128256)",
            "dim": "-1",
            "dtype": "bfloat16",
        },
        {
            "scenario": "nlp_non_llm",
            "input_shape": "(1, 12, 512, 512)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 12, 197, 197)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "video",
            "input_shape": "(8, 12, 196, 196)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "video",
            "input_shape": "(1, 12, 1568, 1568)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "audio",
            "input_shape": "(4, 448, 51866)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(4096, 8)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(4096, 128)",
            "dim": "-1",
            "dtype": "bfloat16",
        },
        {
            "scenario": "recsys_ads",
            "input_shape": "(8192, 2, 8)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "input_shape": "(10000, 2, 39, 39)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "input_shape": "(128, 5)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "input_shape": "(128, 4, 6, 6)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "nlp_non_llm",
            "input_shape": "(1, 12, 64, 64)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 12, 196, 196)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 16, 577, 577)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "nlp_non_llm",
            "input_shape": "(1, 8, 77, 77)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 12, 50, 50)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 8, 100, 100)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 8, 300, 300)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 8, 900, 900)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 8, 150, 150)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 6, 1828, 1828)",
            "dim": "-1",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 16, 4096, 4096)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "input_shape": "(2, 40, 4096, 77)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "input_shape": "(2, 64, 1024, 77)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 24, 4096, 4096)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 24, 4096, 77)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 24, 4096, 256)",
            "dim": "-1",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 12, 256, 256)",
            "dim": "-1",
            "dtype": "float32",
        },
    ),
    "topk": (
        {
            "scenario": "llm_infer",
            "input_shape": "(4096, 8)",
            "k": "2",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(4096, 128)",
            "k": "8",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(1, 2048, 152064)",
            "k": "10",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "bfloat16",
        },
        {
            "scenario": "audio",
            "input_shape": "(4, 448, 51866)",
            "k": "10",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float16",
        },
        {
            "scenario": "llm_infer",
            "input_shape": "(1, 8192, 128256)",
            "k": "10",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "bfloat16",
        },
        {
            "scenario": "nlp_non_llm",
            "input_shape": "(1, 512, 30522)",
            "k": "10",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(256, 1000)",
            "k": "5",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
        {
            "scenario": "video",
            "input_shape": "(1, 400)",
            "k": "5",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 100, 92)",
            "k": "5",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 300, 80)",
            "k": "5",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "input_shape": "(1, 150, 151)",
            "k": "5",
            "dim": "-1",
            "largest": "True",
            "sorted": "True",
            "dtype": "float32",
        },
    ),
    "gemm": (
        {
            "scenario": "llm_infer",
            "a_shape": "(2048, 4096)",
            "b_shape": "(4096, 14336)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_infer",
            "a_shape": "(8192, 4096)",
            "b_shape": "(4096, 14336)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_train",
            "a_shape": "(4096, 8192)",
            "b_shape": "(8192, 28672)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "llm_infer",
            "a_shape": "(8192, 4096)",
            "b_shape": "(4096, 1024)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_train",
            "a_shape": "(4096, 8192)",
            "b_shape": "(8192, 1024)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "llm_infer",
            "a_shape": "(2048, 3584)",
            "b_shape": "(3584, 18944)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "bfloat16",
        },
        {
            "scenario": "llm_train",
            "a_shape": "(1024, 5120)",
            "b_shape": "(5120, 27648)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "bfloat16",
        },
        {
            "scenario": "cnn",
            "a_shape": "(100, 256)",
            "b_shape": "(256, 2048)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(300, 256)",
            "b_shape": "(256, 1024)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(900, 256)",
            "b_shape": "(256, 2048)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(150, 256)",
            "b_shape": "(256, 2048)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(197, 768)",
            "b_shape": "(768, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "audio",
            "a_shape": "(1500, 1280)",
            "b_shape": "(1280, 5120)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "video",
            "a_shape": "(1568, 768)",
            "b_shape": "(768, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(256, 768)",
            "b_shape": "(768, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(256, 4096)",
            "b_shape": "(4096, 1536)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "a_shape": "(512, 4096)",
            "b_shape": "(4096, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "audio",
            "a_shape": "(5000, 1024)",
            "b_shape": "(1024, 4096)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(2048, 13)",
            "b_shape": "(13, 512)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(8192, 1560)",
            "b_shape": "(1560, 300)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(10000, 1560)",
            "b_shape": "(1560, 400)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(640, 4)",
            "b_shape": "(4, 4)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(768, 8)",
            "b_shape": "(8, 8)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(390000, 40)",
            "b_shape": "(40, 40)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(8192, 1560)",
            "b_shape": "(1560, 500)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(8192, 1248)",
            "b_shape": "(1248, 1024)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(128, 2496)",
            "b_shape": "(2496, 512)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(128, 128)",
            "b_shape": "(128, 64)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(8192, 512)",
            "b_shape": "(512, 256)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(8192, 256)",
            "b_shape": "(256, 128)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(8192, 128)",
            "b_shape": "(128, 64)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(2048, 512)",
            "b_shape": "(512, 256)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "recsys_ads",
            "a_shape": "(2048, 256)",
            "b_shape": "(256, 64)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "nlp_non_llm",
            "a_shape": "(77, 512)",
            "b_shape": "(512, 2048)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "nlp_non_llm",
            "a_shape": "(64, 768)",
            "b_shape": "(768, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(50, 768)",
            "b_shape": "(768, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(196, 768)",
            "b_shape": "(768, 3072)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(577, 1024)",
            "b_shape": "(1024, 4096)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(1828, 384)",
            "b_shape": "(384, 1536)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float32",
        },
        {
            "scenario": "cnn",
            "a_shape": "(4096, 1280)",
            "b_shape": "(1280, 5120)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "a_shape": "(77, 768)",
            "b_shape": "(768, 320)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "a_shape": "(4096, 320)",
            "b_shape": "(320, 320)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "a_shape": "(77, 2048)",
            "b_shape": "(2048, 640)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
        {
            "scenario": "cnn",
            "a_shape": "(1024, 640)",
            "b_shape": "(640, 640)",
            "trans_a": "False",
            "trans_b": "False",
            "dtype": "float16",
        },
    ),
}


def parse_case_line(line: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in line[2:].split(" | "):
        key, value = part.split("=", 1)
        result[key] = value
    return result


def contains_entry(entries: list[dict[str, str]], expected: dict[str, str]) -> bool:
    for entry in entries:
        if all(entry.get(key) == value for key, value in expected.items()):
            return True
    return False


class BenchmarkGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        generate_all(self.root)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _read_operator_lines(self, operator: str) -> list[str]:
        path = self.root / operator / f"{operator}_cases.md"
        self.assertTrue(path.exists(), path)
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 200)
        return lines

    def test_generate_all_writes_expected_files(self) -> None:
        for operator in ("softmax", "topk", "gemm"):
            self._read_operator_lines(operator)

    def test_generated_files_cover_required_scenarios_and_dtypes(self) -> None:
        for operator in ("softmax", "topk", "gemm"):
            entries = [parse_case_line(line) for line in self._read_operator_lines(operator)]
            scenarios = {entry["scenario"] for entry in entries}
            dtypes = {entry["dtype"] for entry in entries}
            self.assertTrue(REQUIRED_SCENARIOS.issubset(scenarios), operator)
            self.assertTrue(EXPECTED_DTYPES[operator].issubset(dtypes), operator)

    def test_generated_files_have_unique_signatures_and_contiguous_ids(self) -> None:
        for operator in ("softmax", "topk", "gemm"):
            entries = [parse_case_line(line) for line in self._read_operator_lines(operator)]
            ids = [int(entry["case_id"].split("_")[-1]) for entry in entries]
            self.assertEqual(list(range(1, len(entries) + 1)), ids, operator)
            signatures = {
                tuple(entry[field] for field in SIGNATURE_FIELDS[operator])
                for entry in entries
            }
            self.assertEqual(len(entries), len(signatures), operator)

    def test_generated_files_span_size_and_alignment_categories(self) -> None:
        for operator in ("softmax", "topk", "gemm"):
            entries = [parse_case_line(line) for line in self._read_operator_lines(operator)]
            sizes = [int(entry["approx_bytes"]) for entry in entries]
            tags = {tag for entry in entries for tag in entry["tags"].split(",")}
            self.assertTrue(any(size <= 64 * 1024 for size in sizes), operator)
            self.assertTrue(any(size >= 100 * 1024 * 1024 for size in sizes), operator)
            self.assertIn("pow2", tags, operator)
            self.assertIn("odd", tags, operator)
            self.assertTrue("hundred_multiple" in tags or "thousand_multiple" in tags, operator)

    def test_generated_files_include_source_backed_canonical_cases(self) -> None:
        for operator in ("softmax", "topk", "gemm"):
            entries = [parse_case_line(line) for line in self._read_operator_lines(operator)]
            for expected in CANONICAL_CASES[operator]:
                self.assertTrue(contains_entry(entries, expected), (operator, expected))


if __name__ == "__main__":
    unittest.main()
