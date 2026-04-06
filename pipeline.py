import contextlib
import io

from detector import ToxicityDetector
from evaluator import Evaluator
from mitigator import TextMitigator

BANNER = "========================"


def run_pipeline(text):
    detector = ToxicityDetector()
    mitigator = TextMitigator()
    evaluator = Evaluator()

    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        detection_results = detector.predict(text)
    with contextlib.redirect_stdout(sink):
        mitigation_results = mitigator.mitigate(detection_results)
    with contextlib.redirect_stdout(sink):
        evaluation_results = evaluator.evaluate(detection_results, mitigation_results)

    total_sentences = len(detection_results)
    toxic_sentences = sum(1 for r in detection_results if r["decision"] == "TOXIC")
    blurred_sentences = sum(
        1 for d in mitigation_results["details"] if d["status"] == "BLURRED"
    )

    print(BANNER)
    print("PIPELINE SUMMARY")
    print(BANNER)
    print()
    print("Original Text:")
    print(text)
    print()
    print("Mitigated Text:")
    print(mitigation_results["mitigated_text"])
    print()
    print(f"Total Sentences:   {total_sentences}")
    print(f"Toxic Sentences:   {toxic_sentences}")
    print(f"Blurred Sentences: {blurred_sentences}")
    print()

    return {
        "detection": detection_results,
        "mitigation": mitigation_results,
        "evaluation": evaluation_results,
    }
