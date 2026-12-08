# Qwen3-ASR RSI evaluation

Model: `/aistor/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base/runs/qwen3_rsi4_full_gt_24dcu_v1/checkpoints` (world size 32)
Base: `/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B`; Dev cache: `/aistor/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base/runs/qwen3_base_dev74617_8dcu_20261130`; extra predictions: `/aistor/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base/runs/qwen3_full_dev_test_gt_8dcu_20261201/eval/base_extra`.
Official OpenASR normalization and parent scoring. See [comparison.json](comparison.json) for digests.

Training overlap (matching rows): `{"status": "skipped"}`

| Split | Items | Domains | Base micro WER | Trained micro WER | Δ pp | Base macro WER | Trained macro WER | Δ pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 完整 Dev | 74,617 | 9 | 3.8854% | 3.9210% | +0.0355 | 4.5123% | 6.0368% | +1.5246 |
| 完整 Test | 75,443 | 9 | 4.0900% | 4.1293% | +0.0393 | 4.9459% | 6.4689% | +1.5230 |
| Test 中不属于 Dev 的部分 | 826 | 7 | 62.7632% | 63.8942% | +1.1310 | 50.9197% | 49.7144% | -1.2053 |

## 完整 Test

| Domain | Base WER | Trained WER | Δ pp |
|---|---:|---:|---:|
| ami_cleaned | 8.3317% | 12.8212% | +4.4895 |
| earnings22_cleaned_aa_chunked | 5.9951% | 8.0540% | +2.0590 |
| gigaspeech_cleaned | 7.2143% | 8.2650% | +1.0508 |
| librispeech_test_clean | 1.2396% | 1.4226% | +0.1830 |
| librispeech_test_other | 2.9636% | 3.3251% | +0.3615 |
| monsoon_en_in | 3.4746% | 5.1423% | +1.6677 |
| spgispeech | 2.5788% | 1.5946% | -0.9842 |
| urgent2024 | 9.6953% | 13.1464% | +3.4511 |
| voxpopuli_cleaned_aa | 3.0201% | 4.4486% | +1.4285 |

## 完整 Dev

| Domain | Base WER | Trained WER | Δ pp |
|---|---:|---:|---:|
| ami_cleaned | 7.3918% | 11.8552% | +4.4634 |
| earnings22_cleaned_aa_chunked | 5.9951% | 8.0540% | +2.0590 |
| gigaspeech_cleaned | 6.7243% | 7.7913% | +1.0670 |
| librispeech_test_clean | 1.2324% | 1.4079% | +0.1755 |
| librispeech_test_other | 2.8921% | 3.2730% | +0.3809 |
| monsoon_en_in | 3.4688% | 5.1388% | +1.6699 |
| spgispeech | 2.5782% | 1.5943% | -0.9838 |
| urgent2024 | 7.3076% | 10.7683% | +3.4606 |
| voxpopuli_cleaned_aa | 3.0201% | 4.4486% | +1.4285 |
