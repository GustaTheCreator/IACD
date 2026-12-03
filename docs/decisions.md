# Decisions

2026-12-03 — Patient records use the UCI coding (cp 1-4, slope 1-3, thal 3/6/7) — the saved model was trained on it, 0-based values gave meaningless input.
2026-12-03 — train.py fails when the UCI download fails — the old synthetic fallback could silently replace the real model.
2026-12-03 — Pin scikit-learn 1.7.2 and kafka-python below 3 — the pickles were saved with 1.7.2 and kafka-python 3 removed NoBrokersAvailable.
2026-12-03 — README is the only document; technical reports and per-folder READMEs removed — they contradicted the code.
