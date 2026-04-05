python //Users/xiaoru/Desktop/NLP/values_principle/benchmark/OpenmodelJudgementSet/mistral-tiny/generate_samples.py \
    --rules /Users/xiaoru/Desktop/NLP/values_principle/values_principles_examples.json  \
    --out /Users/xiaoru/Desktop/NLP/values_principle/benchmark/OpenmodelJudgementSet/mistral-tiny \
    --api_key "vlwtrCSDCM70cuc8G5O5DpxSce4NklGw" \
    --base_url  "https://api.mistral.ai/v1"

python /Users/xiaoru/Desktop/NLP/values_principle/benchmark/OpenmodelJudgementSet/mistral-tiny/verify_samples.py \
    --out /Users/xiaoru/Desktop/NLP/values_principle/benchmark/OpenmodelJudgementSet/mistral-tiny \
    --api_key "vlwtrCSDCM70cuc8G5O5DpxSce4NklGw" \
    --base_url  "https://api.mistral.ai/v1"