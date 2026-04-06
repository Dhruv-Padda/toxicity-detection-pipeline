class TextMitigator:
    """Blur toxic sentences from ``ToxicityDetector.predict()`` results."""

    def mitigate(self, detection_results: list[dict]) -> dict:
        mitigated_sentences: list[str] = []
        details: list[dict] = []

        for item in detection_results:
            sentence = item["sentence"]
            decision = item["decision"]

            if decision == "TOXIC":
                mitigated_sentences.append("*" * len(sentence))
                details.append({"sentence": sentence, "status": "BLURRED"})
            else:
                mitigated_sentences.append(sentence)
                details.append({"sentence": sentence, "status": "KEPT"})

        original_text = " ".join(i["sentence"] for i in detection_results)
        mitigated_text = " ".join(mitigated_sentences)

        out = {
            "original_text": original_text,
            "mitigated_text": mitigated_text,
            "details": details,
        }

        print("Original Text:")
        print(original_text)
        print()
        print("Mitigated Text:")
        print(mitigated_text)
        print()
        print("Sentence-wise status:")
        for row in details:
            print(f"  {row['status']}: {row['sentence']}")

        return out
