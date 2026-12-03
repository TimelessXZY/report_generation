# for creativity evaluation

METHOD_NAMES=("cw_regenerate" "cw_self_refine" "cw_som" "cw_mad" "cw_mad_heto_persona" "cw_mad_cognitive")
DATASETS=("LiveIdea" "ArgumentAnnotatedEssays" "MacGyver" "ArenaHard")
MODEL_NAME="Llama-3.2-3B-Instruct" # Meta-Llama-3.1-8B-Instruct Qwen3-8B Qwen3-4B Mistral-7B-Instruct-v0.3 Gemma-3-12B-It Llama-3.2-3B-Instruct
MODEL_TEMPERATURE=1.0
MODEL_MAX_TOKENS=2048
NUM_TESTS_SAMPLES=300

# Set to "true" to append per-dataset word count constraints to queries
# NB-Curated/NB-WildChat: ~200 words | LiveIdea: ~300 words | ArgumentAnnotatedEssays/MacGyver: ~400 words
USE_WORD_LIMIT="true"

WORD_LIMIT_FLAG=""
if [ "$USE_WORD_LIMIT" = "true" ]; then
  WORD_LIMIT_FLAG="--word_limit"
fi

for METHOD in "${METHOD_NAMES[@]}"; do
  for DATASET in "${DATASETS[@]}"; do
    echo "Running $METHOD on $DATASET ..."
    python inference.py --method_name "$METHOD"  --num_test_samples "$NUM_TESTS_SAMPLES" --test_dataset_name "$DATASET" --model_name "$MODEL_NAME" --model_temperature "$MODEL_TEMPERATURE" --model_max_tokens "$MODEL_MAX_TOKENS" $WORD_LIMIT_FLAG
  done
done

echo "All inference jobs finished."