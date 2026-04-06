import contextlib
import csv
import io
from pathlib import Path

import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from detector import ToxicityDetector


class Evaluator:
    """Evaluate detection + mitigation with toxicity re-score and semantic similarity."""

    def __init__(self) -> None:
        self.st_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.detector = ToxicityDetector()

    def evaluate(self, detection_results: list[dict], mitigation_results: dict) -> list[dict]:
        details = mitigation_results["details"]
        if len(detection_results) != len(details):
            raise ValueError("detection_results and mitigation_results['details'] length mismatch")

        results: list[dict] = []

        for det, detail in zip(detection_results, details):
            original_sentence = det["sentence"]
            toxicity_before = det["toxicity_score"]
            status = detail["status"]

            if status == "BLURRED":
                mitigated_sentence = "*" * len(original_sentence)
                toxicity_after = 0.0
            else:
                mitigated_sentence = original_sentence
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    after_preds = self.detector.predict(mitigated_sentence)
                toxicity_after = max((p["toxicity_score"] for p in after_preds), default=0.0)

            e1 = self.st_model.encode(original_sentence, convert_to_tensor=True)
            e2 = self.st_model.encode(mitigated_sentence, convert_to_tensor=True)
            semantic_similarity = float(
                F.cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0)).item()
            )

            results.append(
                {
                    "original_sentence": original_sentence,
                    "toxicity_before": toxicity_before,
                    "status": status,
                    "mitigated_sentence": mitigated_sentence,
                    "toxicity_after": toxicity_after,
                    "semantic_similarity": semantic_similarity,
                }
            )

        log_dir = Path(__file__).resolve().parent / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        csv_path = log_dir / "results.csv"
        fieldnames = [
            "original_sentence",
            "toxicity_before",
            "status",
            "mitigated_sentence",
            "toxicity_after",
            "semantic_similarity",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        sep = "-" * 48
        for row in results:
            print(sep)
            print(f"original_sentence:     {row['original_sentence']}")
            print(f"toxicity_before:       {row['toxicity_before']:.4f}")
            print(f"status:                {row['status']}")
            print(f"mitigated_sentence:    {row['mitigated_sentence']}")
            print(f"toxicity_after:        {row['toxicity_after']:.4f}")
            print(f"semantic_similarity:   {row['semantic_similarity']:.4f}")
        print(sep)

        return results
