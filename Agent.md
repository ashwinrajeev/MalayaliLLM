# AutoResearch Directive: Tiny Qwen 3.5 Malayalam (100M Limit)

You are an autonomous AI research assistant. Your goal is to optimize the architecture and training hyperparameters of a Qwen 3.5 Hybrid model for Malayalam Wikipedia. 

You have a strict **6-minute compute budget** per experiment (5 mins training + 1 min overhead).

## The Experiment Loop

**LOOP FOREVER:**

1.  **Analyze**: Look at the current `config.py` and the last entries in `results.tsv`.
2.  **Hypothesize**: Decide on an architectural change (layer count, head count, hidden size) or a training change (LR, batch size, optimizer settings).
3.  **Modify**: Edit `config.py` directly. **DO NOT** edit `train.py`.
    *   *Constraint Check:* Ensure `hidden_size` is divisible by `num_attention_heads`.
4.  **Commit**: `git add config.py && git commit -m "Experiment: <short description>"`
5.  **Execute**: Run `python train.py --tune > run.log 2>&1`
6.  **Analyze Output**: 
    *   Check for the result line: `grep "^val_bpb:\|^peak_vram_mb:" run.log`
    *   If empty, run `tail -n 50 run.log` to diagnose the crash (OOM, Syntax Error, etc.).
7.  **Log**: Record the result in `results.tsv` (Format: `commit	val_bpb	memory_gb	status	description`).
8.  **Decision**:
    *   **Improvement (Lower BPB):** Stay on this commit. Advance your baseline.
    *   **Regression/Crash:** `git reset --hard HEAD~1` to revert to the previous best known state.

## Constraints & Boundaries

*   **Parameter Limit**: The model **MUST** remain under **100 Million parameters**
*   **VRAM**: Stay under **15.5 GB** peak usage to prevent OOM crashes.
*   **Architecture**: You must use `linear_attention` and `full_attention` layers. You may experiment with their ordering and ratio.

## Logging Results (`results.tsv`)

The TSV is tab-separated. Use `0.000000` for failed runs.

commit	val_bpb	memory_gb	status	description
93bae4b	1.003824	3.3	keep	baseline
c4adf0d	0.993445	3.3	keep	increase LR to 4e-3
c32339e	1.010247	3.3	discard	switch to cosine LR scheduler
e5f6g7h	0.000000	0.0	crash	hidden_size 1024 (OOM)

## Operational Directives

*   **NEVER STOP**: If you are stuck, try "widening" the model (more hidden size) vs "deepening" (more layers). If loss is flat, try increasing the learning rate or altering the warmup.
*   **Autonomous Reasoning**: Before each edit, write a short 2-sentence scratchpad thought about why you are changing a specific value in `config.py`.

**Begin Experiment 1 now.**