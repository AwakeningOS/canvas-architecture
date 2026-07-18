# D2 Legend

System: 通信中継Beta

## Evidence
- E1: 外部回線の遅延は正常だった。
- E2: 内部キュー長が通常の8倍だった。
- E3: 暗号モジュールだけCPU使用率が95%だった。
- E4: パケット損失は境界装置前では発生していない。
- E5: 昨日、証明書検査ルールが追加された。
- E6: 冷却ファン回転数は正常だった。

## Causes
- C1: 外部回線障害
- C2: 証明書検査過負荷
- C3: 冷却不良

## Actions
- A1: 回線業者へ連絡
- A2: 検査ルールを段階無効化
- A3: ファン交換

Question: choose one cause ID and one action ID.
