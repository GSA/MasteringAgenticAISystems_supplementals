# About `ledger.json`

**Synthetic and illustrative.** No number here was measured on any GPU or any
TensorRT-LLM release. The models and GPU profiles are fictional.

**Fields.** `precision` is the weight format and `kv_cache_dtype` the cache
format. `tp` is the number of GPUs per replica. `paged_kv`, `batching`,
`max_batch_size` and `max_seq_len` are serving settings. `calib_set` is the data
used to calibrate a quantized build. `p50_itl_ms` and `p95_itl_ms` are
inter-token latency. `tok_s_total` and `tok_s_per_gpu` are output tokens per
second. `acc_drop_*_pp` is the accuracy lost against FP16, in percentage points,
on a production-like and on a generic test set. Failed runs carry a `status` and
no metrics.

**Performance model, in words.** Each decode step reads the weights and the
cached context of the sequences in the batch, so latency grows with the bytes
read and shrinks with memory bandwidth. Some formats are less efficient,
splitting across GPUs adds communication time, and static batching wastes
throughput. A seeded noise of at most 3% is added. Accuracy drops are fixed per
format and calibration set.

**Labels, not option names.** The format names are ledger labels. Current
TensorRT-LLM documentation (checked 2026-12-07) describes FP8 and W4A16 AWQ
weights and an FP8 KV cache. It does not describe `int8_sq` weights or an INT8
KV cache, which belong to the removed TensorRT backend. It describes only the
paged (block-based) KV cache, so the one `paged_kv: false`, static-batching row
(E02) is a teaching comparison. The chapter's "INT8 slower than FP16" failure is
not modelled.
