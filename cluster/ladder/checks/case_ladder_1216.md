# Value case: one-epoch ladder at start 0.25 (520m resume, 1.2B new). Owner 2026-12-20: 「补齐」.
Question: does the start-0.25 gain persist, grow or shrink with size on the published one-epoch ladder?
Prediction: start 0.25 beats the published start-1.0 run at both sizes by 0.001-0.002 Dev AgenticBPB (130m +0.0022, 2 seeds); confidence 0.65 at 520m, 0.6 at 1.2B.
Decision: parallel lines (same compute multiple) -> the blog claims a fixed compute multiple across 130m-1.2B; shrinking -> the claim is stated at small scale only; a loss at 1.2B -> the recipe keeps start 1.0 above 520m.
Cheaper: none. The question is about the large sizes; short runs at these widths do not answer the one-epoch question. 520m resumes from its step-8100 checkpoint.
Cost: 520m about 34 h x 8 GPUs (274 GPU-h); 1.2B about 59 h x 8 GPUs (475 GPU-h).
