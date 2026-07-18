# TACM Stage 1.6 CPU短時間偵察実験（REL-only）

実験ID: `tacm_stage1_6_cpu_scout_rel_v1_balanced_fix1`  
実施日: 2026-07-18  
判定: **判定不能**

## 目的

Stage 1.5で位置回答（POS）ではM4 TACM-miniがM1 1Dスロットに負けたため、REL質問だけに絞り、空間関係推論でM4に生存反応があるかをCPU短時間で確認した。

## 実装上の注記

- 既存のStage 1.5コードを最大限再利用した。
- `P=3` は既存実装を維持し、大規模な作り直しを避けた。
- M1/M4の状態更新は既存 `mgs_models.py` を使用した。
- REL判定は、既存pointer readerの読み出し分布から期待座標を作り、小さな二値関係ヘッドで判定した。
- v0ではQONLYが約0.59まで上がり、質問テンプレート対照が失敗した。v1ではREL種別ごとにYES/NOを50:50へ修正した。

## 結果

| 条件 | step | ID | TRANSLATE | M4 shuffle ID | params | elapsed sec |
|---|---:|---:|---:|---:|---:|---:|
| QONLY | 500 | 0.534 | 0.538 | - | 833 | 7.1 |
| QONLY | 1000 | 0.535 | 0.531 | - | 833 | 14.0 |
| QONLY | 2000 | 0.536 | 0.541 | - | 833 | 27.9 |
| M1 | 500 | 0.543 | 0.544 | - | 8212 | 10.9 |
| M1 | 1000 | 0.526 | 0.531 | - | 8212 | 22.6 |
| M1 | 2000 | 0.531 | 0.544 | - | 8212 | 46.1 |
| M4 | 500 | 0.541 | 0.538 | 0.530 | 11746 | 13.1 |
| M4 | 1000 | 0.526 | 0.531 | 0.544 | 11746 | 26.2 |
| M4 | 2000 | 0.531 | 0.544 | 0.535 | 11746 | 52.8 |

成果物:

- `results/tacm_stage1_6_cpu_scout_rel_v1_balanced_fix1/manifest.json`
- `results/tacm_stage1_6_cpu_scout_rel_v1_balanced_fix1/amendments.md`
- `results/tacm_stage1_6_cpu_scout_rel_v1_balanced_fix1/results.csv`
- `results/tacm_stage1_6_cpu_scout_rel_v1_balanced_fix1/summary.md`
- checkpoint files under the same result directory

## 判定

事前規則により **判定不能**。

理由: 2000ステップでM1/M4ともID精度80%未満だった。M1とM4はID/TRANSLATEでほぼ同一、かつQONLY対照とほぼ同水準であり、この短時間設定では両モデルがREL推論を実質的に学習した証拠はない。

## 解釈

この実験は「M4がRELでM1に勝つ/負ける」を判定できる段階まで到達しなかった。したがって、現行TACM-miniへのRED判定を追加する結果ではない。一方で、最小REL設定でも既存の期待座標ヘッドでは2000step以内に学習が立ち上がらず、CPU短時間偵察としての生存反応は観測されなかった。

注意: QONLYはv1でも0.54前後で、完全な偶然水準50%ではない。REL種別ごとのYES/NO均衡後も残る小さな偏りまたは有限サンプル揺らぎがあるため、次に厳密化するなら固定評価セットの完全均衡と質問対照の再確認が必要。
