# J-lens × 数値Canvas インターフェース契約 v0.1

Status: CPU-only reference contract. モデル性能やアーキテクチャの有効性を主張しない。

## 目的

J-lensを索引・監視として使いながら、正本の数値Canvasを直接汚染させないための境界を、実装前に固定する。

## データ経路

- 正本経路: `hidden state -> Writer -> Numeric Canvas -> Reader -> LLM`
- 補助経路: `hidden state -> J-lens -> RoutingProposal -> WriteGate`
- 観察経路: `Numeric Canvas -> Renderer -> Human`

J-lensが出力できるのは、候補番地・候補スコア・監視用ラベルだけである。Canvasへ書く数値payloadを出力してはならない。

## インターフェース

### RoutingProposal

- `addresses`: 候補セル番地
- `scores`: 候補重要度
- `labels`: 任意の監視用表示
- `source`: 由来の記録

禁止フィールド: `payload`, `value`, `replacement`, `canvas_delta`

### WriteGate

- RoutingProposalを検証する。
- 範囲外番地、重複番地、非有限スコアを拒否する。
- hard top-kで書込対象を決定する。
- J-lensの提案を無条件で採用する義務はない。

### Writer

- hidden stateまたは検証済みTranslator出力から数値payloadを作る。
- WriteGateが許可したセルだけを上書きする。
- J-lensのラベルをpayloadへ変換してはならない。

### NumericCanvas

- 固定形状 `H x W x d`。
- 推論時、非選択セルには書込演算を適用しない。
- 参照実装では非選択セルのビット等価保存を要求する。
- 更新前状態とprovenanceを記録し、ロールバック可能にする。

### Reader

- 指定セルだけを読む。
- LLMへの戻し方は未決定: 全置換、部分置換、少量加算、ゲート付き加算、専用Reader/cross-attention。

## 必須不変条件

1. J-lens出力だけではCanvasを変更できない。
2. 書込対象外セルはビット等価で保存される。
3. 書込対象セルだけが指定payloadへ置換される。
4. 範囲外・重複番地は更新前に拒否される。
5. 更新履歴から直前状態へ復元できる。
6. Rendererの出力は計算経路へ戻らない。

## Non-claims

- J-lensが正しいセルを選べるとは示していない。
- Translatorが文脈差を解消できるとは示していない。
- 2D Canvasがベクトル、1D slot、KV、テキストより優れるとは示していない。
- 画像がモデルの計算媒体として機能するとは示していない。

