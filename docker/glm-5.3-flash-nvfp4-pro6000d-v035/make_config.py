#!/usr/bin/env python3
"""为 v0.35.0 生成补丁版 config.json（vllm-project/vllm#72940 的已验证绕过方案）。

检查点的 quantization_config.ignore 把遗忘门写成 `...self_attn.forget_gate.f_a_proj`，
而 vLLM 和检查点的张量名是 `...self_attn.f_a_proj`。v0.35.0 因此把融合投影
in_proj_qkvbfg_a 的 f_a 分片当成已量化，启动时报 "different quantization schemes"。
这里为每个 forget_gate 条目补上去掉 `forget_gate.` 的扁平写法，原有条目保持不变。
"""

import json
import sys
from pathlib import Path

NESTED = ".self_attn.forget_gate."
FLAT = ".self_attn."


def patch_ignore(quant_config: dict) -> int:
    ignore = quant_config.get("ignore")
    if not isinstance(ignore, list):
        return 0
    existing = set(ignore)
    added = []
    for name in ignore:
        if isinstance(name, str) and NESTED in name:
            flat = name.replace(NESTED, FLAT)
            if flat not in existing:
                existing.add(flat)
                added.append(flat)
    ignore.extend(added)
    return len(added)


def main() -> int:
    model_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/models/GLM-5.3-Flash-NVFP4")
    output = Path(sys.argv[2] if len(sys.argv) > 2 else "config.json")
    source = model_dir / "config.json"

    config = json.loads(source.read_text())
    added = 0
    for holder in (config, config.get("text_config") or {}):
        quant_config = holder.get("quantization_config")
        if isinstance(quant_config, dict):
            added += patch_ignore(quant_config)

    if added == 0:
        print(f"{source}: 没有需要补充的 forget_gate 条目，未生成文件。", file=sys.stderr)
        return 1

    output.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    print(f"已向 ignore 补充 {added} 项，写入 {output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
