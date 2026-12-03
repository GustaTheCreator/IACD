"""
Smoke checks que não precisam de serviços a correr: python src/test_pipeline.py
"""

import sys
from pathlib import Path
from unittest import mock

import requests

SRC = Path(__file__).parent
sys.path[:0] = [str(SRC), str(SRC / "kafka"), str(SRC / "spark")]

import analytics_consumer
import producer

from machine_learning.predict import HeartDiseasePredictor

# Valores categóricos tal como aparecem no dataset UCI usado no treino
DOMAIN = {"sex": {0, 1}, "cp": {1, 2, 3, 4}, "fbs": {0, 1}, "restecg": {0, 1, 2},
          "exang": {0, 1}, "slope": {1, 2, 3}, "ca": {0, 1, 2, 3}, "thal": {3, 6, 7}}


def main():
    patients = producer.SAMPLE_PATIENTS + [producer.generate_random_patient() for _ in range(1000)]
    for patient in patients:
        for name, allowed in DOMAIN.items():
            assert patient[name] in allowed, (patient["patient_id"], name, patient[name])

    predictor = HeartDiseasePredictor()
    hits = sum(
        predictor.predict(p)["prediction"] == p["patient_id"].endswith("DISEASE")
        for p in producer.SAMPLE_PATIENTS
    )
    print(f"Amostras UCI classificadas corretamente: {hits}/{len(producer.SAMPLE_PATIENTS)}")
    assert hits >= 6

    with mock.patch("requests.post", side_effect=requests.exceptions.ConnectionError):
        assert analytics_consumer.call_prediction_api(producer.SAMPLE_PATIENTS[0]) is None

    print("OK")


if __name__ == "__main__":
    main()
