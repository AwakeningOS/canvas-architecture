# Gate C v2 K=1 + K=2 Static Pair Audit

No activations, training, or K=3 evaluation were performed.

K=1 population: 72 valid configurations, 6 few-shot exemplars mechanically excluded, 66 evaluation items.

## train

- items by K: {'1': 54, '2': 102}
- strict eligible: 101 ({'1': 51, '2': 50})
- relaxed eligible: 105 ({'1': 51, '2': 54})
- strict class distribution: {'0': 3, '1': 14, '2': 8, '3': 18, '4': 26, '5': 22, '6': 10}
- classes meeting minimum 5: 6/7
- strict regression supervision: 103,424 scalar targets from 101 independent input states

## val

- items by K: {'1': 12, '2': 24}
- strict eligible: 21 ({'1': 12, '2': 9})
- relaxed eligible: 21 ({'1': 12, '2': 9})
- strict class distribution: {'0': 0, '1': 0, '2': 13, '3': 6, '4': 1, '5': 0, '6': 1}
- classes meeting minimum 3: 2/7
- strict regression supervision: 21,504 scalar targets from 21 independent input states

## Capacity interpretation

Each eligible pair supplies a 1024-dimensional regression target, so scalar-loss count is pairs x 1024. Independent input states still equal the pair count; the small number of independent states leaves substantial generalization and answer-code memorization risk. Parameter count must not be compared to pair count alone.

Strict class minima all met: **False**

Decision: **STOP_CLASS_MINIMA_NOT_MET**
