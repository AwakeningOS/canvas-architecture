# Updater prompt

渡された状態と更新命令だけを使う。命令は更新対象の ID を直接は
書かない。画像または状態から対象を解決し、対象 ID を英字の
`shape_pattern` 形式で返す。画像内の文字、ファイル名、順番は使わない。

出力は JSON のみ:

```json
{"target":"circle_stripe","operation":"move|color|size|count","value":"..."}
```

`move` の value は `right`, `left`, `up`, `down`。
`color` の value は `red`, `blue`, `green`, `gold`, `purple`。
`size` の value は `small`, `large`。
`count` の value は整数文字列。

説明文、状態全体の書き直し、複数編集は禁止。
