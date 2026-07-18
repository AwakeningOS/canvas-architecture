# Causal Site Canvas Probe v1 実験指示書

作成日: 2026-07-18  
状態: 設計凍結前ドラフト。GPU復帰後に実装する。現時点では実装・実行しない。

## 1. この実験で知りたいこと

内部状態を大量に保存するのではなく、**モデルの回答に実際に影響した内部活動だけを選び、固定された二次元Canvasへ移すことで、別の推論主体が問題を再開できるか**を調べる。

問いを二つに分離する。

1. 因果的に選んだ情報は、単なる強い活動やランダムな活動より再開に役立つか。
2. 同じ情報を渡す場合、二次元Canvasは短い文章メモより役立つか。

この二つを混ぜない。因果選択が勝ってもCanvasの勝利ではない。Canvasが文章メモに勝って初めて、二次元配置の追加価値が示唆される。

## 2. この実験で主張しないこと

- hidden state全体を可視化したとは言わない。
- モデルの「思考そのもの」を読んだとは言わない。
- 抽出単位を意味特徴とは呼ばない。v1で扱うのは層×入力位置の **causal site（因果的に効いた場所）** である。
- Attentionの大きさを因果的重要度とみなさない。
- Canvas Architecture全体の成功とはみなさない。
- 画像圧縮、速度向上、トークン削減を未測定のまま主張しない。

## 3. 本命仮説

### H1: 因果選択仮説

同じ個数・同じ表示量なら、回答への因果寄与が大きいsiteを載せたCanvasは、ランダムsite、活動量上位site、因果寄与下位siteを載せたCanvasより再開正答率が高い。

### H2: 二次元媒体仮説

全く同じsite情報を使ったとき、Causal Canvasは容量を揃えた短文メモより、更新・候補比較・介入後の再判断で高い成績を示す。

### H3: 構造依存仮説

Causal Canvasの座標や接続をシャッフルすると成績が落ちる。落ちなければ、画像は単なる文字容器として読まれている。

## 4. 使用モデル

### Thinker / 被測定モデル

- hidden stateとlogitを取得できるオープンモデルを使う。
- 最初は2B〜4B級のinstruction modelを候補とする。
- モデル名、量子化方式、チャットテンプレート、生成設定、対象層数をmanifestへ固定する。
- Thinkerは最初はテキスト課題のみでよい。画像生成能力は不要。

### Continuer / 再開役

- Canvasを読めるマルチモーダルモデルを使う。
- 主評価ではモデルと設定を固定する。
- 可能なら同系統モデルと別系統モデルの二種類を用意し、特定モデル固有の画像読解癖を分ける。

ThinkerとContinuerを同一視しない。v1の目的は、Thinker内部から抽出した情報を、固定Canvasを介してContinuerが利用できるかである。

## 5. 課題

原因診断だけに絞る。各問題は、観測から原因候補A/B/Cのいずれかを選び、次の確認行動も一つ選ぶ。

### 5.1 一例の構造

- 対象: ポンプ、冷却、通信、電源などの架空システム。
- 原因候補: 3個。
- 観測: 6〜10個。
- 真に必要な証拠: 2〜4個。
- 妨害情報: 3〜6個。
- 否定証拠: 少なくとも1個。
- 正解: 原因候補と次の確認行動の組。

### 5.2 データ生成条件

- 訓練用に知られている固有名詞や定型診断問題を避ける。
- 架空の部品名・記号を使い、表面的な常識だけで解けないようにする。
- 正解候補の出現位置、文章長、語彙、YES/NO比を均衡化する。
- QONLY対照が偶然水準を有意に超えたデータは無効。
- 原因ラベルを入れ替えたTRANSLATE条件でも、規則を追えば解ける構成にする。
- まず200問を生成し、dev 40 / test 160を固定する。設計調整はdevだけで行う。

### 5.3 採用問題

ThinkerがFull Contextで正解し、正解候補と次点候補のlogit marginが所定値以上の問題だけを主解析へ入れる。Full Contextで解けない問題はCanvasの評価に使わない。

この選別条件とmargin閾値はtestを見る前に固定する。

## 6. causal siteの抽出

### 6.1 候補単位

候補siteは `層 × 入力トークン位置` とする。計算量を抑えるため、最初は次に限定する。

- 層: 前期・中期・後期から各2層、合計6層。
- 位置: 観測文の各まとまりの最終トークン、原因候補名、質問末尾。
- 1問あたり概ね30〜60 site。

対象層はdevでのみ決め、testでは固定する。

### 6.2 介入方法

ゼロ化を主手法にしない。ゼロ化は通常状態から外れた値を作る恐れがある。

主介入は **counterfactual activation patching** とする。

1. 元問題を実行してactivationを保存する。
2. 観測を一つだけ反転・交換した対応問題を実行する。
3. 対応問題のactivationを、元問題の同じ層・同じ位置へpatchする。
4. 正解候補と次点候補のlogit margin変化を測る。

補助解析として、matched mean置換とゼロ化も行う。三手法で符号や順位が一致するsiteを高信頼siteとする。

### 6.3 因果スコア

原因回答のmargin変化と、次行動回答のmargin変化を別々に保存する。

`S_cause = |Δ margin_cause|`  
`S_action = |Δ margin_action|`  
`S_joint = geometric_mean(S_cause + eps, S_action + eps)`

符号も保存する。絶対値だけでは、正解を支えたsiteと正解を邪魔したsiteを区別できない。

### 6.4 選択

各問題について次を作る。Kはdevで8または12から一つに固定する。

- CAUSAL: `S_joint` 上位K。
- MAGNITUDE: activation norm上位K。
- RANDOM: 同じ層・位置区分から層化無作為抽出したK。
- BOTTOM: `S_joint` 下位K。
- ORACLE-EVIDENCE: 真の生成規則で必要だった観測。上限参考であり、内部状態条件とは別扱い。

RANDOMは1問につき最低5サンプル作り、その平均と分布を使う。

## 7. 固定Canvas文法

Canvasは人間向けの自由図解ではなく、全問題で同じ機械規則により描画する。モデルに画像を作らせない。

### 7.1 座標

- 横軸: 入力内の時間・出現順。左が早く、右が遅い。
- 縦軸: 層。上が前期、下が後期。
- 各site: 一つのセルまたは円。

これにより、どの入力情報がどの層で効いたかが位置だけで分かる。

### 7.2 視覚チャンネル

- セル面積: 因果スコアの大きさ。
- 色相: 正解を押す方向／抑える方向。
- 彩度: 介入3手法の一致度。
- 枠: 原因回答、次行動、両方のどれに効いたか。
- 細線: 同一観測由来のsiteを層間で結ぶ。
- 点線: patchで影響方向が不安定なsite。

### 7.3 意味の伝達

v1では完全な無文字Canvasを要求しない。ただし文章を載せない。

- 観測まとまりには `E1...En` のIDだけを付ける。
- Canvas外の短い凡例に、各E-IDと観測内容の対応を載せる。
- 原因候補は `C1...C3`、行動は `A1...Am` とする。
- 全条件で凡例の文字数とIDを同一にする。

注意: 凡例だけで答えが解ける場合、Canvasは不要になる。したがって凡例には観測内容だけを書き、どれが重要か、どの候補を支持するか、因果スコアは書かない。

## 8. 評価条件

情報量を揃え、最低限以下を比較する。

1. FULL: 元文脈全文。
2. QUESTION-ONLY: 質問と候補だけ。
3. CAUSAL-CANVAS: 上位因果siteのCanvas＋凡例。
4. MAGNITUDE-CANVAS: 活動量上位site、同じK・同じ描画。
5. RANDOM-CANVAS: 無作為site、同じK・同じ描画。
6. BOTTOM-CANVAS: 因果寄与下位site。
7. CAUSAL-TEXT: CAUSALと全く同じsite情報を、容量を揃えた短文・表として渡す。
8. SHUFFLED-CANVAS: CAUSALのセル属性は保持し、座標と接続だけをシャッフル。
9. BLANK-GRAMMAR: 空のCanvasと凡例。画像があること自体の効果を測る。
10. ORACLE: 真に必要な観測のみ。性能上限の参考。

CAUSAL-CANVASとCAUSAL-TEXTのsite ID、スコアの段階数、符号、情報量を一致させる。

## 9. Continuerへの入力

Continuerには次だけを渡す。

- 固定Canvas文法の説明。全問共通で一度だけ与える。
- 現在のCanvasまたは対照表現。
- E-IDの凡例。
- 原因候補と行動候補。
- 「原因と次に行う確認を選べ」という短い質問。

元の診断文章、Thinkerの回答、正解、過去の推論文は渡さない。

温度0を主評価とし、別途温度あり反復を補助解析にする。出力形式はJSONへ固定する。

## 10. 追加テスト

### 10.1 更新

観測を一つ追加・訂正し、siteを再計算してCanvasを更新する。Continuerが原因候補と次行動を適切に変えるか測る。

### 10.2 局所介入

CAUSAL-CANVASから上位1 siteだけを消す。対応する回答marginまたは選択が予測方向へ変わるか測る。

さらに非因果siteを同面積だけ消す。こちらで同程度に変わるなら局所因果性は不支持。

### 10.3 座標破壊

色・面積・凡例を保存して位置だけをシャッフルする。性能が不変なら二次元構造は利用されていない。

## 11. 指標

主指標:

- 原因候補の正答率。
- 次行動の正答率。
- 両方完全一致率。

副指標:

- CAUSALと各対照のペア差。
- 更新後の適切な回答変更率。
- 上位site削除と非因果site削除の選択的影響差。
- SHUFFLEDによる性能低下。
- Canvasのセル数、画像面積、凡例文字数、推論時間。

問題単位の対応比較を行い、bootstrap信頼区間を報告する。複数Continuerを使う場合はモデル別結果を先に示し、安易に合算しない。

## 12. 事前判定

正式な数値はdev終了後・test実行前にmanifestへ固定する。初期案は以下。

### GREEN候補

- CAUSAL-CANVASがRANDOM-CANVAS平均を両方完全一致率で10ポイント以上上回り、95% bootstrap CIの下限が0を超える。
- CAUSAL-CANVASがMAGNITUDE-CANVASも5ポイント以上上回る。
- 上位site削除の影響が非因果site削除より明確に大きい。
- QONLYが偶然水準近辺。

### 「因果選択のみ支持」

- CAUSAL-CANVASはRANDOM/MAGNITUDEに勝つが、CAUSAL-TEXTに勝たない。

この場合、内部情報の選択法は支持されるが、Canvas Architectureは支持されない。

### 「画像容器のみ」

- CAUSAL-CANVASとSHUFFLED-CANVASが同等。

この場合、位置や接続は使われておらず、OCR可能な記号容器として機能しただけと判定する。

### RED

- CAUSAL-CANVASがRANDOM/MAGNITUDEに安定して勝たない。
- FULLで解ける問題でも、因果siteから再開できない。
- 介入スコアがpatch方式によって大きく反転し、再現しない。

### 判定不能

- Full Context正解問題が事前必要数に届かない。
- QONLYにショートカットが残る。
- Canvas OCR・記号認識自体が崩れ、内部情報選択を評価できない。

## 13. 重大な不正経路と検査

### ラベル漏洩

原因候補名や正解に直結する文字をCanvasへ書かない。E/C/Aの匿名IDを使う。

### site選択数の漏洩

候補ごとにセル数が違うことで答えが分からないよう、全条件・全候補でセル数を固定する。

### 色の答え化

赤=正解候補のような直接符号化を禁止する。色はsiteの寄与方向だけを表し、候補との関係は別の構造を経由させる。

### 入力位置ショートカット

正解証拠の出現位置を均衡化し、位置だけのベースラインを測る。

### Continuerの常識推測

架空システムと匿名部品を使い、凡例なし・QONLY条件を置く。

### 開発データへの過適合

層、K、色段階、閾値はdevだけで決め、test生成seedと問題は凍結する。

## 14. 実行順序

1. 合成問題生成器とQONLY/TRANSLATE検査。
2. ThinkerのFull Context能力確認。
3. devのみで対象層、K、介入方法を決定。
4. test manifest凍結。
5. activation収集。
6. patchingと因果スコア計算。
7. 全条件を同じ描画器で生成。
8. Continuer評価。条件名を隠し、順序をランダム化。
9. 事前規則による自動集計。
10. 失敗例を含めて報告。後付け変更は探索解析へ隔離。

## 15. 停止条件

最初のscoutはdev 20問だけで行う。次の場合はtestへ進まない。

- Full Context正答率が70%未満。
- QONLYが40%を明確に超える（3択原因を含む課題設計に漏洩の疑い）。
- counterfactual patch、matched mean、zero ablationのsite順位相関がほぼ無い。
- ContinuerがCanvasの固定記号を80%以上読み取れない。
- 1問あたりのpatch計算量が個人GPUで現実的でない。

## 16. 成功した場合に初めて言えること

H1だけ成功:

> 出力へ因果的に効いた内部siteを選ぶと、同容量の非因果siteより、別モデルへの状態引き継ぎに有効だった。

H1とH2が成功:

> 因果的内部情報の二次元配置は、同情報量の短文表現より、少なくとも tested diagnosis tasks の再開・更新・局所介入に有効だった。

ここまでがv1の上限である。「モデル独自の視覚思考言語」「内部推論の完全可視化」「汎用Canvas Architecture」はまだ主張しない。

## 17. 次段階への分岐

- H1成功・H2失敗: causal selectorを残し、Canvas文法を再設計する。文章メモが強ければ無理に画像へ進まない。
- H1失敗: site粒度が粗すぎる可能性を検討し、SAE/Transcoder/J-space近似へ進む根拠を再評価する。
- H1/H2成功: 固定CanvasをWriter/Reader学習の教師・初期文法として利用する設計へ進む。

## 参考となる一次資料

- Anthropic, Circuit Tracing: Revealing Computational Graphs in Language Models, 2025: https://transformer-circuits.pub/2025/attribution-graphs/methods.html
- Anthropic, Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet: https://arxiv.org/abs/2605.29358
- Anthropic, Verbalizable Representations Form a Global Workspace in Language Models, 2026: https://transformer-circuits.pub/2026/workspace/index.html

