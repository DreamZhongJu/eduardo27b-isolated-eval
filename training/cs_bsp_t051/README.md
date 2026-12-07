# T-051: CS-BSP Two-Phase Canonical Scaffolding Dev-100 Probe

Self-contained Pro 5000 Stage 1 kit (`cs-bsp-t051-kit-v1.zip`) for evaluating:
- `C3p` (`C3'`): `Qwen3.6-27B` + unmodified author `teacher_prompt.txt`, `enable_thinking=False`, `max_tokens=150`
- `SWp` (`SW'`): `C3p` + unmodified `SW_WRAPUP_APPENDIX` (byte-identical to T-049 `SW`)
- `B1` (`CS-BSP`): `Qwen3.6-27B` + author `teacher_prompt.txt` + `<cs_bsp_protocol>`, `enable_thinking=True`, Turn 1 `max_tokens=2048`, Turns 2..11 `max_tokens=1024`, zero answer leakage, history `<think>` stripped in `teacher_view`

All non-tutor LLM roles (hybrid math grader fallback, two author gates, 5-field process judge) use local `Qwen/Qwen4-35B-A3B` (`vllm-qwen4`, `TP=2`, `bf16`, `enable_thinking=False`) with T-046 kit-v11 strict-first whitelisted LaTeX JSON repair.

## Entrypoint

```bash
bash training/cs_bsp_t051/run_stage1.sh
```
