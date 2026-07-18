# Gate C v2 Static Pair Audit (no model, no forwards)

K=2 structures: 22 (val 4); split seed 20260721.

## train: 102 items
- answers agree: 54
- eligible strict (both correct + agree): 50
- eligible relaxed (agree only): 54
- strict per class: {'0': 0, '1': 4, '2': 3, '3': 12, '4': 14, '5': 12, '6': 5} (minimum 5/class)
- classes meeting minimum: 4/7

## val: 24 items
- answers agree: 9
- eligible strict (both correct + agree): 9
- eligible relaxed (agree only): 9
- strict per class: {'0': 0, '1': 0, '2': 7, '3': 0, '4': 1, '5': 0, '6': 1} (minimum 3/class)
- classes meeting minimum: 1/7

## Low-rank parameter counts

- rank 1: 2,048 (+LN: 4,096)
- rank 2: 4,096 (+LN: 6,144)
- rank 4: 8,192 (+LN: 10,240)
- rank 8: 16,384 (+LN: 18,432)
- rank 16: 32,768 (+LN: 34,816)

Class minima all met (strict): **False**

Frozen ID hashes: {'train': 'e0edbdfce723fa64', 'val': '64a1686267dc5677', 'k3_test': 'f3cf5885271e9f9a'}
