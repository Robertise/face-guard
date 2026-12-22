# Lighting methods scored with P1 (development run)

Accuracy in percent on 1,000 LFW pairs (500 same person) after the face was made darker or brighter; the match threshold is fixed on the clean pairs. "gate fired" is how often the dark/bright gate acted. The `zerodce` column is a **development network** trained for 2,000 CPU steps on other LFW identities; the final network is trained on the GPU (Phase 3 notebook) and this table is then redone with R1/R2. Shipped choice by the fixed rule: **none** (no method beats doing nothing by 1 point on average).

| condition | gain | gate fired | none | gamma | clahe | gamma_clahe | zerodce |
|---|---|---|---|---|---|---|---|
| clean | 1 | 1% | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 |
| dark_mild | 0.3 | 12% | 99.1 | 99.1 | 99.1 | 99.1 | 98.3 |
| dark_strong | 0.12 | 84% | 98.7 | 98.3 | 98.3 | 98.6 | 94.7 |
| dark_extreme | 0.05 | 100% | 97.6 | 95.8 | 97.1 | 96.2 | 88.1 |
| bright_mild | 3 | 70% | 99.0 | 99.0 | 99.0 | 99.1 | 98.9 |
| bright_strong | 8 | 98% | 96.0 | 96.7 | 96.2 | 97.2 | 95.5 |
