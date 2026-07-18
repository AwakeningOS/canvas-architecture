"""Model-free prompt difference audit: Gate C v1 decomposed vs v2.4 step."""
from __future__ import annotations

import difflib
import json
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
V1 = REPO / "experiments" / "self_recursion_gate_a_v1"
TOKENIZER_DIR = (V1 / "model_cache" / "models--Qwen--Qwen3.5-0.8B" /
                 "snapshots" / "2fc06364715b967f1860aea9cf38778875588b17")
OUT = ROOT / "results" / "prompt_difference_audit"


def load_examples() -> tuple[dict, dict]:
    v1 = json.loads((V1 / "results" / "gate_c_v1_items.json").read_text())[0]
    v24_rows = [json.loads(line) for line in (ROOT / "balanced_dataset.jsonl").read_text().splitlines() if line]
    v24 = sorted((row for row in v24_rows if row["split"] == "preflight"),
                 key=lambda row: row["id"])[0]
    return v1, v24


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v1, v24 = load_examples()
    old, new = v1["decomposed_prompt"], v24["step_prompt"]
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, trust_remote_code=False)
    tokenizer_config = json.loads((TOKENIZER_DIR / "tokenizer_config.json").read_text())
    matcher = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    char_diff = "\n".join(difflib.unified_diff(
        old.splitlines(), new.splitlines(),
        fromfile="gate_c_v1_decomposed_prompt", tofile="gate_c_v2_4_step_prompt",
        lineterm="")) + "\n"
    (OUT / "representative_prompt_char_diff.txt").write_text(char_diff, encoding="utf-8")

    v1_prefix, v1_query = old.rsplit("\n\n", 1)
    audit = {
        "scope": "model-free prompt comparison only",
        "representative_ids": {"v1": v1["id"], "v2_4": v24["id"]},
        "character_comparison": {
            "v1_characters": len(old), "v2_4_characters": len(new),
            "sequence_match_ratio": matcher.ratio(),
            "v1_lines": len(old.splitlines()), "v2_4_lines": len(new.splitlines()),
            "unified_diff": "representative_prompt_char_diff.txt",
        },
        "tokenizer": {
            "same_frozen_tokenizer": True,
            "v1_token_count": len(tokenizer.encode(old, add_special_tokens=False)),
            "v2_4_token_count": len(tokenizer.encode(new, add_special_tokens=False)),
            "bos_token": tokenizer.bos_token, "eos_token": tokenizer.eos_token,
            "pad_token": tokenizer.pad_token,
            "chat_template_present_in_tokenizer_config": bool(tokenizer_config.get("chat_template")),
        },
        "chat_and_roles": {
            "v1_apply_chat_template": False, "v2_4_apply_chat_template": False,
            "v1_role_markers": False, "v2_4_role_markers": False,
            "v1_raw_tokenizer_call": True, "v2_4_raw_tokenizer_call": True,
        },
        "fewshot": {
            "v1_completed_examples_in_prompt": 6,
            "v1_example_separator": "two newline characters",
            "v2_4_completed_examples_in_prompt": 0,
            "v2_4_reserved_examples_exist_but_are_not_inserted": True,
        },
        "answer_field": {
            "v1_terminal_suffix": v1_query,
            "v1_ends_inside_structured_trace": old.endswith("after move 1:"),
            "v2_4_terminal_suffix": new.splitlines()[-1],
            "v2_4_ends_with_instruction_sentence": new.endswith("0 to 6."),
            "v2_4_final_answer_field_present_in_input": "Final answer:" in new,
            "v2_4_step_target_present_in_input": v24["step_target"] in new,
        },
        "termination": {
            "v1_explicit_eos_in_prompt": False, "v2_4_explicit_eos_in_prompt": False,
            "v1_generation_cap": "8*K+10 = 26 tokens for K=2",
            "v1_parser_scope": "first generated line",
            "v2_4_audit_generation_cap": "192 tokens after amendment",
            "v2_4_parser_scope": "requires literal Final answer: followed by 0..6",
        },
        "observed_context": {
            "v1_clean_decomposed_accuracy": 0.8968253968253969,
            "v1_format_compliance": 1.0,
            "v2_4_final_scoring_audit_step_extraction": "0/7",
            "v2_4_observed_failure": "input text repeated through 192-token cap",
        },
        "primary_differences": [
            "v1 provides six completed in-context trace demonstrations; v2.4 provides none",
            "v1 ends inside the exact output grammar after 'after move 1:'; v2.4 ends with a prose instruction",
            "v1 constrains continuation to one comma-separated Trace line; v2.4 asks the model to initiate a multi-line response",
            "v2.4 stores a step_target label but does not place any answer field or target prefix in the model input",
        ],
        "not_a_difference": [
            "both use the same frozen tokenizer and model family",
            "neither uses apply_chat_template or role markers",
            "neither places an explicit EOS token in the prompt",
            "both use greedy generation without sampling",
        ],
        "conclusion": (
            "The strongest model-free explanation is loss of the demonstrated continuation grammar and "
            "the terminal answer-slot prefix, not a chat-template or role mismatch. This is a causal "
            "hypothesis for later fixed-candidate prompt testing, not a model-tested conclusion."
        ),
        "next_actions_authorized": False,
    }
    (OUT / "prompt_difference_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    lines = ["# Gate C v1 / v2.4 Step Prompt Difference Audit", "",
             "この監査は文字列、生成コード、tokenizer設定、保存済み結果だけを比較した。モデル実行は行っていない。", "",
             "## 結論", "",
             "最も大きな差はchat templateではなく、**完成済みfew-shotと回答欄prefixの有無**である。v1は6本の完成Traceを示した後、評価問題を`Trace: start …, after move 1:`で終え、モデルが同じ文法を続ける状態を作っていた。v2.4は完成例を一つも入力せず、一般的な命令文で終わるため、モデル自身が出力形式を開始しなければならない。", "",
             "これは文字列差分から得た原因仮説であり、まだモデル比較で因果確認した結論ではない。", "",
             "## 比較", "",
             "| 項目 | Gate C v1 decomposed | Gate C v2.4 step |",
             "|---|---|---|",
             f"| 代表prompt長 | {len(old)}文字 / {audit['tokenizer']['v1_token_count']} tokens | {len(new)}文字 / {audit['tokenizer']['v2_4_token_count']} tokens |",
             "| few-shot | 完成Trace 6本を入力 | 予約例はあるが入力0本 |",
             "| 末尾 | `Trace: start …, after move 1:` | `…write Final answer as one digit from 0 to 6.` |",
             "| 回答開始位置 | 構造化Traceの途中まで事前入力 | 出力欄なし。応答全体をモデルが開始 |",
             "| chat template | 不使用 | 不使用 |",
             "| role指定 | なし | なし |",
             "| 明示EOS | なし | なし |",
             "| 生成 | greedy、K=2で最大26 tokens | greedy、最終監査で最大192 tokens |",
             "| parser | 生成1行目のTrace | `Final answer:`を必須抽出 |", "",
             "## 文字単位の差", "",
             f"代表promptのSequenceMatcher一致率は`{matcher.ratio():.4f}`。完全な行差分は`representative_prompt_char_diff.txt`に保存した。v1は13行（6例＋評価問題）、v2.4は3行である。", "",
             "## 原因候補", "",
             "1. v1には出力文法を実演する6本の完成例があるが、v2.4にはない。",
             "2. v1は回答欄の途中で終わるため、次tokenの役割がほぼ一意である。v2.4は命令文で終わり、応答開始方法が拘束されていない。",
             "3. v1は一行のTrace継続を要求する構造になっている。v2.4は複数行の計算と最終欄をゼロから生成させる。",
             "4. v2.4の`step_target`は採点用データにのみ存在し、入力側には`Final answer:`欄も途中計算欄もない。", "",
             "chat template、role指定、明示EOS、samplingは両者で同じため、今回の主要差分ではない。", "",
             "## 境界", "",
             "この監査では調整用14問を発行せず、候補A/B/Cも実装・実行していない。モデルロード、forward、活性取得、Translator実装・訓練も行っていない。次段階には別承認が必要である。"]
    (OUT / "prompt_difference_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
