# Gate C v1 / v2.4 Step Prompt Difference Audit

この監査は文字列、生成コード、tokenizer設定、保存済み結果だけを比較した。モデル実行は行っていない。

## 結論

最も大きな差はchat templateではなく、**完成済みfew-shotと回答欄prefixの有無**である。v1は6本の完成Traceを示した後、評価問題を`Trace: start …, after move 1:`で終え、モデルが同じ文法を続ける状態を作っていた。v2.4は完成例を一つも入力せず、一般的な命令文で終わるため、モデル自身が出力形式を開始しなければならない。

これは文字列差分から得た原因仮説であり、まだモデル比較で因果確認した結論ではない。

## 比較

| 項目 | Gate C v1 decomposed | Gate C v2.4 step |
|---|---|---|
| 代表prompt長 | 861文字 / 381 tokens | 118文字 / 35 tokens |
| few-shot | 完成Trace 6本を入力 | 予約例はあるが入力0本 |
| 末尾 | `Trace: start …, after move 1:` | `…write Final answer as one digit from 0 to 6.` |
| 回答開始位置 | 構造化Traceの途中まで事前入力 | 出力欄なし。応答全体をモデルが開始 |
| chat template | 不使用 | 不使用 |
| role指定 | なし | なし |
| 明示EOS | なし | なし |
| 生成 | greedy、K=2で最大26 tokens | greedy、最終監査で最大192 tokens |
| parser | 生成1行目のTrace | `Final answer:`を必須抽出 |

## 文字単位の差

代表promptのSequenceMatcher一致率は`0.0490`。完全な行差分は`representative_prompt_char_diff.txt`に保存した。v1は13行（6例＋評価問題）、v2.4は3行である。

## 原因候補

1. v1には出力文法を実演する6本の完成例があるが、v2.4にはない。
2. v1は回答欄の途中で終わるため、次tokenの役割がほぼ一意である。v2.4は命令文で終わり、応答開始方法が拘束されていない。
3. v1は一行のTrace継続を要求する構造になっている。v2.4は複数行の計算と最終欄をゼロから生成させる。
4. v2.4の`step_target`は採点用データにのみ存在し、入力側には`Final answer:`欄も途中計算欄もない。

chat template、role指定、明示EOS、samplingは両者で同じため、今回の主要差分ではない。

## 境界

この監査では調整用14問を発行せず、候補A/B/Cも実装・実行していない。モデルロード、forward、活性取得、Translator実装・訓練も行っていない。次段階には別承認が必要である。
