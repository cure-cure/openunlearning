"""Native full evaluations for the shared CLUE and LLM-Eraser training loops."""
import sys

from native_views import ROOT
from report_metrics import report


class NativeEvaluator:
    def __init__(self, bundle, baseline=None):
        self.bundle = bundle
        self.baseline = baseline

    def evaluate(self, model, tokenizer, device):
        sys.path.insert(0, str(ROOT / "vendor/Ethos/MU_KD"))
        from tofu_utils import eval_faithun_on_real_dataset

        directory = self.bundle.directory
        splits = directory / "splits"
        metrics = eval_faithun_on_real_dataset(
            model, tokenizer, dataset_path=str(directory / "FaithUn_Dataset.json"),
            forget_split_path=str(splits / "forget_set_split.txt"),
            retain_split_path=str(splits / "retaining_set_split.txt"),
            test_split_path=str(splits / "test_set_split.txt"),
            device=device, eval_seed=42, metric_limits=None,
            extra_metrics_config={
                "mia": {"batch_size": 8, "max_length": 256, "bootstrap_samples": 2000},
                "wikitext2_ppl": {"max_length": 1024, "stride": 512, "max_tokens": None},
            },
        )
        names = {"UA": "UA", "UA+": "UA_plus", "UA-": "UA_minus", "TA": "TA", "SA": "SA",
                 "MA-forget": "MA_forget", "MA-test": "MA_test", "MA": "MA", "Score": "Score", "Score_with_MA": "Score_with_MA"}
        summary = {name: {"accuracy": metrics[f"{key}_faithun"]} for name, key in names.items()}
        result = {**metrics, "summary": summary}
        if self.baseline is not None:
            result["report"] = report(metrics, self.baseline)
        return result
