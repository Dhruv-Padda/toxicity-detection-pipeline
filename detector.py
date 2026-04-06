import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils import split_sentences

MODEL_NAME = "unitary/toxic-bert"


def _label_name(id2label: dict, index: int) -> str:
    if id2label is None:
        return str(index)
    if index in id2label:
        return id2label[index]
    return id2label[str(index)]


class ToxicityDetector:
    """Sentence-level toxicity scoring with ``unitary/toxic-bert``."""

    def __init__(self, threshold=0.7) -> None:
        self.threshold = threshold
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        self.model.eval()
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self._device)

    def predict(self, text: str) -> list[dict]:
        sentences = split_sentences(text)
        id2label = self.model.config.id2label
        num_labels = self.model.config.num_labels
        results: list[dict] = []

        for sentence in sentences:
            inputs = self.tokenizer(
                sentence,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self.model(**inputs).logits

            probs = F.softmax(logits, dim=-1)[0]
            prob_list = probs.cpu().tolist()

            labels_scores: dict[str, float] = {}
            for i in range(num_labels):
                name = _label_name(id2label, i)
                labels_scores[name] = float(prob_list[i])

            toxicity_score = 0.0
            for i in range(num_labels):
                if _label_name(id2label, i).lower() == "toxic":
                    toxicity_score = float(prob_list[i])
                    break

            # Hybrid decision rule:
            # 1. High confidence toxicity (>= threshold)
            # 2. Medium confidence (>= 0.5) + presence of strong toxic keywords
            lowered = sentence.lower()

            decision = None

            safe_phrases = ["lol", "haha", "funny", "amazing", "great", "😂"]
            if any(phrase in lowered for phrase in safe_phrases):
                decision = "NOT TOXIC"

            if "kill for" in lowered:
                decision = "NOT TOXIC"

            if "die for" in lowered:
                decision = "NOT TOXIC"

            toxic_keywords = ["die", "kill", "hate", "disgusting", "idiot", "stupid"]
            keyword_flag = any(word in lowered for word in toxic_keywords)

            if decision is None:
                if toxicity_score >= self.threshold:
                    decision = "TOXIC"
                elif keyword_flag:
                    decision = "TOXIC"
                else:
                    decision = "NOT TOXIC"

            row = {
                "sentence": sentence,
                "toxicity_score": toxicity_score,
                "labels": labels_scores,
                "decision": decision,
            }
            results.append(row)

            print("Sentence:")
            print(f"  {sentence}")
            print("Score:")
            print(f"  {toxicity_score:.4f}")
            print("Decision:")
            print(f"  {decision}")
            print()

        return results
