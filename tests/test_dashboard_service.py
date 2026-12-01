import json

from app.doctor_dashboard.service import summarize_diagnosis


class CapturingProvider:
    def __init__(self):
        self.prompt = ""
        self.system_prompt = ""

    def generate(self, prompt, *, system_prompt=None):
        self.prompt = prompt
        self.system_prompt = system_prompt or ""
        return "Tóm tắt hỗ trợ"


def test_groq_summary_receives_only_permitted_diagnosis_facts():
    provider = CapturingProvider()

    summary = summarize_diagnosis(
        provider,
        {
            "anomaly_score": 0.91,
            "predicted_label": "anomaly",
            "record_id": "record-1",
            "doctor_note": "private note",
        },
        {"method": "summary", "segments": [{"segment_index": 2}]},
        {"known_conditions": ["example"]},
    )

    supplied_facts = json.loads(provider.prompt.split("\n\n", maxsplit=1)[1])
    assert summary == "Tóm tắt hỗ trợ"
    assert set(supplied_facts) == {
        "anomaly_score",
        "predicted_label",
        "explanation",
        "clinical_context",
    }
    assert supplied_facts["anomaly_score"] == 0.91
    assert "private note" not in provider.prompt
    assert ".atr" not in provider.prompt
