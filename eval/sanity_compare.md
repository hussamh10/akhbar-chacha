# ASR Stack Comparison

## Throughput

| video | duration | stack | RTF | compute_s | segments |
|---|---:|---|---:|---:|---:|
| EscYwRlq_As | 83.8s | fw-v3-base | 0.0172 | 1.44 | 4 |
| EscYwRlq_As | 83.8s | fw-v3-prompt | 0.0124 | 1.04 | 4 |

## Quality proxies (avg_logprob, no_speech_prob, compression_ratio)

| video | stack | mean_logprob | min_logprob | mean_no_speech | max_cr | #low_lp | #high_cr | chars |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| EscYwRlq_As | fw-v3-base | -0.050 | -0.073 | 0.344 | 2.27 | 0 | 0 | 1326 |
| EscYwRlq_As | fw-v3-prompt | -0.405 | -1.015 | 0.044 | 2.02 | 1 | 0 | 736 |

## First-segment sample (eyeball check)


### EscYwRlq_As

- **fw-v3-base** (84s, RTF 0.0172): سندھ کے سینئر وزیر شرجیل میمن کا کہنا تھا کہ کچھ سیاسی جماعتیں اپنی مردہ سیاست کو زندہ کرنے کی کوشش کر رہی ہیں ایم کی ایم کے مطالبے پر جیوڈیشنل کمیشن بنانے کا اعلان نہیں کیا ایم کی ایم کو ایک بار پھر کہتے ہیں وزارتیں چھوڑ دیں
- **fw-v3-prompt** (84s, RTF 0.0124): سندھ کے سینئر وزیر شرجیل میمن کا کہنا تھا کہ کچھ سیاسی جماعتیں اپنی مردہ سیاست کو زندہ کرنے کی کوشش کر رہی ہیں۔ ایم کی ایم کے مطالبے پر judicial کمیشن بنانے کا اعلان نہیں کیا۔ ایم کی ایم کو ایک بار پھر کہتے ہیں وزارتیں چھوڑ دیں۔