# Locator benchmark (GT = 확정된 점 전체 3048개)

GT: manual_points.json의 confirmed 점 전부(직접 옮긴 1080 + MolmoPoint 그대로 확정 1968). 기준은 scripts/tests/locator_benchmark.py score() 참고. crop hit = GT가 예측점 중심 0.3 창 안, box hit = 예측점이 GT 중심 0.2 박스 안, strict = 실제(이미지 안으로 밀린) 창 가장자리에서 0.05(11px) 이상 안쪽, inner = 창 안쪽 절반.

| model | box hit % | crop hit % | median err (px) | none % | s / target | peak VRAM (GB) |
|---|---|---|---|---|---|---|
| MolmoPoint-8B (current) | 79.7 | 81.5 | 0.0 | 0.2 | 0.40 | 17.6 |
| Grounding DINO-B | 51.4 | 56.1 | 16.6 | 0.0 | 0.06 | 1.7 |
| OWLv2-B/16 ensemble | 50.2 | 55.3 | 22.5 | 0.0 | 0.11 | 1.8 |
| Florence-2-large | 50.4 | 51.1 | 21.1 | 0.0 | 0.07 | 1.8 |
| Qwen2.5-VL-7B | 52.8 | 57.6 | 21.3 | 0.0 | 0.59 | 15.5 |
| Qwen3-VL-8B | 84.3 | 90.0 | 7.8 | 0.7 | 0.67 | 16.4 |

**stricter criteria** (see score())

| model | crop (edge-aware) % | strict crop % | inner half % | <=10px % | <=5px % | p90 err (px) |
|---|---|---|---|---|---|---|
| MolmoPoint-8B (current) | 81.7 | 79.8 | 79.1 | 74.5 | 66.5 | 95.0 |
| Grounding DINO-B | 56.1 | 51.4 | 50.4 | 40.5 | 31.4 | 166.4 |
| OWLv2-B/16 ensemble | 55.3 | 50.2 | 49.3 | 38.9 | 29.9 | 143.8 |
| Florence-2-large | 51.1 | 50.4 | 49.8 | 37.3 | 29.6 | 167.0 |
| Qwen2.5-VL-7B | 58.1 | 53.0 | 47.5 | 26.5 | 8.9 | 146.9 |
| Qwen3-VL-8B | 90.1 | 84.6 | 78.4 | 57.9 | 42.1 | 36.5 |

**crop hit % by target type**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| fixture / part | 1340 | 63.1 | 16.1 | 21.0 | 8.1 | 40.4 | 79.7 |
| object | 1529 | 97.8 | 96.1 | 87.2 | 91.4 | 72.6 | 99.8 |
| relative area | 87 | 74.7 | 27.6 | 14.9 | 0.0 | 59.8 | 81.6 |
| unparsed clause | 92 | 85.9 | 0.0 | 60.9 | 56.5 | 56.5 | 84.8 |

**strict crop % by target type**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| fixture / part | 1340 | 62.8 | 7.3 | 11.8 | 7.0 | 35.4 | 70.6 |
| object | 1529 | 96.3 | 96.0 | 86.9 | 91.4 | 68.7 | 99.8 |
| relative area | 87 | 58.6 | 0.0 | 0.0 | 0.0 | 47.1 | 71.3 |
| unparsed clause | 92 | 72.8 | 0.0 | 47.8 | 47.8 | 55.4 | 47.8 |

**crop hit % by suite**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| libero_90 | 1646 | 67.4 | 26.1 | 25.9 | 30.6 | 50.5 | 83.9 |
| libero_10 | 88 | 93.2 | 93.2 | 52.3 | 50.0 | 97.7 | 98.9 |
| libero_goal | 428 | 95.1 | 73.1 | 76.4 | 29.4 | 69.6 | 90.9 |
| libero_object | 454 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| libero_spatial | 432 | 100.0 | 99.5 | 100.0 | 99.5 | 19.9 | 100.0 |

**strict crop % by suite**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| libero_90 | 1646 | 65.1 | 25.6 | 23.2 | 30.1 | 47.4 | 79.2 |
| libero_10 | 88 | 89.8 | 92.0 | 52.3 | 50.0 | 89.8 | 98.9 |
| libero_goal | 428 | 92.3 | 42.1 | 50.7 | 26.2 | 56.1 | 70.3 |
| libero_object | 454 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| libero_spatial | 432 | 100.0 | 99.5 | 100.0 | 99.5 | 14.6 | 100.0 |

**crop hit % by ground-truth source**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| accepted MolmoPoint | 1968 | 100.0 | 82.4 | 79.6 | 72.8 | 71.2 | 96.8 |
| moved: MolmoPoint had none | 5 | 0.0 | 20.0 | 0.0 | 0.0 | 80.0 | 80.0 |
| moved: large fix (MolmoPoint crop missed) | 558 | 0.0 | 9.3 | 13.8 | 14.9 | 17.7 | 63.1 |
| moved: small fix (MolmoPoint crop had it) | 517 | 100.0 | 6.6 | 7.9 | 8.1 | 48.7 | 93.0 |

**strict crop % by ground-truth source**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| accepted MolmoPoint | 1968 | 100.0 | 76.9 | 73.1 | 71.9 | 65.9 | 91.4 |
| moved: MolmoPoint had none | 5 | 0.0 | 20.0 | 0.0 | 0.0 | 60.0 | 80.0 |
| moved: large fix (MolmoPoint crop missed) | 558 | 0.0 | 5.0 | 10.9 | 14.7 | 15.1 | 57.0 |
| moved: small fix (MolmoPoint crop had it) | 517 | 89.7 | 4.6 | 6.0 | 7.4 | 44.9 | 88.6 |

## 직접 옮긴 점만 (1080개)

| model | box hit % | crop hit % | median err (px) | none % | s / target | peak VRAM (GB) |
|---|---|---|---|---|---|---|
| MolmoPoint-8B (current) | 42.8 | 47.9 | 41.9 | 0.5 | 0.47 | 17.6 |
| Grounding DINO-B | 4.9 | 8.1 | 112.0 | 0.0 | 0.06 | 1.7 |
| OWLv2-B/16 ensemble | 8.5 | 10.9 | 93.4 | 0.0 | 0.11 | 1.8 |
| Florence-2-large | 11.1 | 11.6 | 107.2 | 0.0 | 0.08 | 1.8 |
| Qwen2.5-VL-7B | 29.4 | 32.9 | 82.1 | 0.0 | 0.56 | 15.5 |
| Qwen3-VL-8B | 71.4 | 77.5 | 13.6 | 0.6 | 0.69 | 16.4 |

**stricter criteria** (see score())

| model | crop (edge-aware) % | strict crop % | inner half % | <=10px % | <=5px % | p90 err (px) |
|---|---|---|---|---|---|---|
| MolmoPoint-8B (current) | 48.2 | 43.0 | 41.0 | 28.1 | 5.4 | 168.4 |
| Grounding DINO-B | 8.1 | 4.9 | 3.7 | 1.9 | 1.0 | 179.1 |
| OWLv2-B/16 ensemble | 10.9 | 8.5 | 7.0 | 4.9 | 3.0 | 145.4 |
| Florence-2-large | 11.6 | 11.1 | 10.2 | 6.6 | 2.9 | 176.0 |
| Qwen2.5-VL-7B | 33.0 | 29.5 | 24.4 | 13.1 | 5.6 | 165.7 |
| Qwen3-VL-8B | 77.5 | 72.2 | 56.7 | 35.2 | 13.5 | 112.2 |

**crop hit % by target type**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| fixture / part | 923 | 46.5 | 1.7 | 5.1 | 5.9 | 28.2 | 75.9 |
| object | 58 | 41.4 | 81.0 | 84.5 | 98.3 | 87.9 | 98.3 |
| relative area | 73 | 69.9 | 32.9 | 9.6 | 0.0 | 53.4 | 84.9 |
| unparsed clause | 26 | 50.0 | 0.0 | 57.7 | 53.8 | 19.2 | 65.4 |

**strict crop % by target type**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| fixture / part | 923 | 45.9 | 0.8 | 3.6 | 5.9 | 25.5 | 72.3 |
| object | 58 | 3.4 | 79.3 | 84.5 | 98.3 | 87.9 | 98.3 |
| relative area | 73 | 50.7 | 0.0 | 0.0 | 0.0 | 38.4 | 75.3 |
| unparsed clause | 26 | 3.8 | 0.0 | 38.5 | 34.6 | 19.2 | 3.8 |

**crop hit % by suite**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| libero_90 | 1032 | 48.1 | 5.4 | 10.4 | 11.5 | 32.3 | 76.6 |
| libero_10 | 10 | 40.0 | 60.0 | 70.0 | 50.0 | 80.0 | 90.0 |
| libero_goal | 37 | 43.2 | 64.9 | 8.1 | 0.0 | 35.1 | 97.3 |
| libero_object | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

**strict crop % by suite**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| libero_90 | 1032 | 44.4 | 4.6 | 7.8 | 11.0 | 29.7 | 71.1 |
| libero_10 | 10 | 10.0 | 50.0 | 70.0 | 50.0 | 50.0 | 90.0 |
| libero_goal | 37 | 10.8 | 0.0 | 8.1 | 0.0 | 16.2 | 97.3 |
| libero_object | 1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

**crop hit % by ground-truth source**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| moved: MolmoPoint had none | 5 | 0.0 | 20.0 | 0.0 | 0.0 | 80.0 | 80.0 |
| moved: large fix (MolmoPoint crop missed) | 558 | 0.0 | 9.3 | 13.8 | 14.9 | 17.7 | 63.1 |
| moved: small fix (MolmoPoint crop had it) | 517 | 100.0 | 6.6 | 7.9 | 8.1 | 48.7 | 93.0 |

**strict crop % by ground-truth source**

| | n | MolmoPoint-8B (current) | Grounding DINO-B | OWLv2-B/16 ensemble | Florence-2-large | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|---|---|---|---|---|
| moved: MolmoPoint had none | 5 | 0.0 | 20.0 | 0.0 | 0.0 | 60.0 | 80.0 |
| moved: large fix (MolmoPoint crop missed) | 558 | 0.0 | 5.0 | 10.9 | 14.7 | 15.1 | 57.0 |
| moved: small fix (MolmoPoint crop had it) | 517 | 89.7 | 4.6 | 6.0 | 7.4 | 44.9 | 88.6 |
