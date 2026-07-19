# J-lens / Canvas 独立実験 事前登録 v1

Status: **DESIGN ONLY — NOT APPROVED TO RUN**  
Date frozen: 2026-07-19  
Series: `j_lens_canvas_preregistration_v1`  

## 1. 独立性と中心仮説

本系列は Gate C Translator 実験と別の事前登録・データ・実行ディレクトリ・承認チェーンを持つ。結果を混ぜず、Translator の成否で本系列の閾値を変えない。

> 内部状態全体を移すより、将来の言葉や答えに影響する J-lens 成分だけを移す方が、少ない情報量で誤答を修正し、元から正しい回答を壊さず、再帰時の劣化を抑えられるか。

これは「意識」の試験ではない。J-space を完全な意味空間とも見なさない。単一 token に対応する言語化可能成分を近似的に選別するフィルタとして検証する。

## 2. 原法と縮小版の差

Anthropic の Jacobian lens は、中間 residual stream `h_l` から後の層と今後の token 位置への平均線形化効果を

`J_l = E[∂h_final,t' / ∂h_l,t]`

として推定し、`W_U norm(J_l h_l)` で語彙上の読出しを得る。原論文は1000本×128 token、全体を25等分した層を主に使う。J-space 成分は、J-lens vectors の非負・疎な結合（通常 `k ≤ 25`）で activation を近似したものとする。

個人GPU版では以下を事前に固定する。

- 対象は Gate 0 を通過し、また別承認で Gate A/B/C の必要成果が凍結された最小のモデル1個とする。
- 完全版の前に `10 prompts × 128 tokens` の fitting feasibility のみ行う。
- 本命は `100 prompts × 128 tokens`。原法1000本は個人GPU実験の必須条件としない。
- 全層ではなく、Gate A/B/C で事前凍結された読出し層・注入層と、その前後各1層の最大5層だけを fitting する。結果を見て層を追加しない。
- 原実装の current-and-future target、prompt内平均、prompt間平均を使う。原論文の小比較で優勢だった penultimate target を本命とする。
- 疎分解は非負 gradient pursuit、`k=25`。事前の情報量比較には `k=4, 8, 16, 25` を使うが、主判定は `k=25`。
- 10-prompt lens はパイプライン確認だけに使い、効果量の主張に使わない。

この縮小版は Anthropic 実験の再現ではない。「限定された数値課題で、近似 J-space が生状態より良い移植表現か」のパイロットである。

## 3. 実験の開始条件

次のすべてが凍結されるまで開始しない。

1. GPU、モデルID、revision、dtype、tokenizer、chat template
2. Gate 0 PASS、Gate A 読出し位置、Gate B 注入位置
3. Gate C の学習済み Translator checkpoint（条件3のみに使用）
4. donor/recipient ペア、正解・誤答・無関係ペアの固定マニフェスト
5. 層、token位置、注入強度 `α` 候補、再帰回数
6. 実行時間・VRAM・保存量の上限
7. 各段階の明示GO

J-lens fitting corpus は評価問題、Translator Train/Validation/Test、few-shot、calibration と重複しない pretraining-like text を固定seedで選ぶ。答え0〜6の数値課題を fitting corpus に含めない。

## 4. 比較条件

同じ recipient prompt、donor prompt、層、位置、注入回数を使う。主比較ではノルムと保存スカラ数を合わせる。

1. **No intervention**: recipient をそのまま実行。
2. **Raw state**: donor の residual state 全体を既定 Gate B 方式で移植。
3. **Translator**: 凍結済み Translator の出力を移植。本系列で再学習しない。
4. **J component**: donor state を疎な J-lens vectors で近似した成分だけを移植。
5. **Non-J residual**: `raw − J component` だけを移植。
6. **Random matched**: J component と同じスカラ数、層、位置、L2 norm を持つ事前固定乱数成分。
7. **J-Canvas**: `(concept token ID, coefficient, layer fraction, source position, recursion step)` のみを Canvas へ保存し、同一モデル・同一lensでベクトルに復元して再注入。

Raw/Translator は元のベクトル次元を全て保存する。J/Random/J-Canvas の情報量は、保存した token ID、係数、位置メタデータのスカラ数と実byte数の両方で記録する。ランダム対照は各問題に5 seed、平均で評価する。

## 5. 介入強度とモデル選択

- `α` は評価結果を見る前に `{0.25, 0.5, 1.0}` と凍結する。
- 強度選択専用の development split を用い、主評価splitは最後に1回だけ開封する。
- 方式別に異なる `α` を選ぶ場合も、選択規則を先に凍結する。
- J-lens の `k` や層は主評価を見て選ばない。

## 6. 評価ペア

問題数とペア数はGPU復帰後の別事前登録で固定するが、以下の層別集計を必須とする。

- recipient誤答・donor正答：誤答修正を測る。
- recipient正答・donor異答：正答破壊とdonor移行を測る。
- recipient正答・donor同答・異構造：同一答えの一致だけで成功に見えるのを防ぐ。
- 無関係donor：対象計算と無関係なテキスト成分の不変性を測る。
- 誤ったJ concept：事前に固定した別答トークンへの方向特異的な移行を測る。

答え0〜6のクラスを完全均衡にし、各クラスを別集計する。

## 7. 指標

全条件で次を記録する。

- **Correction rate**: 元の誤答が正解へ変化した割合。
- **Destruction rate**: 元の正解が誤答へ変化した割合。
- **Donor-transfer rate**: 出力がdonor回答へ変化した割合。正解率と分ける。
- **Irrelevant effect**: 無関係donorによる回答変化率とlogit分布の変化。
- **Directional specificity**: 誤ったJ conceptの指定先への移行と、その他の変化の差。
- **Information amount**: 保存scalar数、byte数、raw stateに対する比率。
- **Compute**: fitting、疎分解、注入、後続forwardごとのwall time、GPU time、peak VRAM。
- **Recursion degradation**: 1, 2, 4, 8回後の正答率、破壊率、cosine drift、norm drift。

信頼区間は問題IDをclusterとするbootstrapで報告し、生の件数も併記する。多重比較でp値だけを成功判定に使わない。

## 8. 成功条件

主張「J-lens選別成分は生状態より壊さず再利用できる」は、凍結済み主評価で以下がすべて成立した場合に限る。

1. J component の correction rate が no-intervention より高い。
2. J component の destruction rate が raw state より低い。
3. J component が random-matched と non-J residual の両方を、事前固定した複合指標 `correction − destruction` で上回る。
4. 無関係donorの回答変化が、関連donorの変化より小さい。
5. 誤J concept注入は、無方向な破壊ではなく指定先回答をrandom-matchedより増やす。
6. J component の保存byte数が raw state より少ない。
7. 8回再帰後の正答保持率が raw state 以上である。

Canvas の追加主張は、J-Canvas が J component 直接注入に対して主指標の非劣性を満たし、且つ保存・再帰のいずれかで事前固定した利点を示した場合だけ行う。Canvas が勝たなくても J component の検証とは分けて報告する。

## 9. 失敗・格下げ条件

- fitting がメモリまたは時間上限内に完了しない：`STOP_JLENS_INFEASIBLE_ON_AVAILABLE_GPU`。
- 10-prompt lens の凍結済み sanity task で logit lens に勝てない：100-prompt fitting へ進まない。
- 100-prompt lens の fitting holdout で品質が安定しない：パッチ実験へ進まない。
- J component がrandom-matchedに勝てない：J-lens固有の情報選別と主張しない。
- J component がnon-J residualに勝てない：言語化可能成分の特権性と主張しない。
- donor回答への移行だけで正答破壊も増える：「回答コードsteering」まで格下げする。
- 答えtokenだけでなく計算構造へ汎化した証拠がない：「意味成分」ではなく「数字出力成分」と呼ぶ。
- Canvas が直接J注入に勝てない：Canvas追加効果は否定。

陰性結果でも問題、層、`k`、`α`、閾値を変更せず保存する。

## 10. 計算量と保存量

### 10.1 事前に計算できる量

hidden sizeを `d`、fitting層数を `L_fit ≤ 5`、lens保存dtypeを `b` bytesとすると、dense lensの保存量は

`L_fit × d² × b`

である。例えばfp16/bf16の5層なら、`d=2048: 40 MiB`、`d=2560: 62.5 MiB`、`d=4096: 160 MiB`。安定な加算のためfitting accumulatorをfp32にする場合、この2倍を一時領域の下限とする。checkpoint、optimizer類、モデル本体、activation、framework overheadは別である。

J-Canvas 1状態の最小記録は `k` 個の `(token_id:int32, coefficient:fp16)` と層・位置・時刻の小さなmetadataであり、`k=25`でpayloadは150 bytes加metadata程度。ただし復元に必要な共有lens本体の保存量は別に報告し、状態ごとの圧縮率に隠さない。

### 10.2 GPU復帰後にのみ固定できる量

Jacobian fitting時間とpeak VRAMはモデル実装、序列長、attention kernel、checkpointingに強く依存するため、文書作成時に時間数を作らない。明示GO後、次の順で機械的に決める。

1. 1 prompt、1層、128 tokensで時間・peak VRAM・checkpoint量を測る。
2. 10 prompts、5層への推定時間を、実測の線形外挿×1.5安全係数で表示する。
3. VRAM上限を85%、1回の fitting jobを2時間、10-prompt全体を8時間の上限候補とし、正式GOで凍結する。
4. 10-prompt実測から100-prompt時間と保存量を再推定し、別GOを求める。
5. 各prompt/層のpartial sumを原子保存し、resumeで再加算しない。

メモリを下げる順序は「バッチ1→gradient checkpointing→層ごとの別job→CPUへstreaming accumulation」とする。sequence length、fitting prompt数、対象層をOOM後に都合よく変えない。

## 11. 承認Gate

- **J0 静的設計**: 本文書。計算なし。
- **J1 feasibility**: 1-prompt benchmark。明示GO必須。
- **J2 lens pilot**: 10 prompts fittingと凍結済みsanity。明示GO必須。
- **J3 lens fit**: 100 prompts fitting。明示GO必須。
- **J4 single intervention**: 再帰なしの7条件比較。明示GO必須。
- **J5 Canvas/recursion**: Canvasと1/2/4/8回再帰。明示GO必須。

各Gateは結果を報告して停止する。自動進行は禁止。

## 12. 禁止事項（現在）

- J-lens計算、Jacobian/backward、forward
- モデルまたはlensのdownload/load
- activation取得・patch
- Translator実装・再学習
- Canvas実装・再帰実験
- 0.8Bモデルの追加実験
- Gate Cのデータや結果の変更

## 13. 主要な根拠と限界

1. Anthropic, *Verbalizable Representations Form a Global Workspace in Language Models* (2026): J-lens定義、1000×128-token fitting、`k ≤ 25`の疎な非負分解、読出しとlens-coordinate intervention。  
   https://transformer-circuits.pub/2026/workspace/index.html
2. Anthropic `anthropics/jacobian-lens`: open-weight decoder用の参照実装。約100 promptsがusable、fittingはmodel backwardが支配的とする。  
   https://github.com/anthropics/jacobian-lens
3. Anthropic research summary: J-spaceは数十concept程度、全activationの10%未満の成分で、多段推論に因果的役割を示す一方、単一tokenで表せるconceptに偏る不完全な方法である。  
   https://www.anthropic.com/research/global-workspace

本実験の数値回答は単一tokenであるためJ-lensに有利な設定である。その成功を空間構造、長い概念、言葉になる前の処理へ外挿しない。
