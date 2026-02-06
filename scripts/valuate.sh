#!/bin/bash
# Evaluate model performance

echo "Evaluating model performance..."

# Set up environment
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Display all model metrics
echo "Model Performance Summary:"
echo "=========================="

for model in mpnet_lgb deberta effnet fusion meta_lgb; do
    if [ -f "outputs/oof_preds/${model}_metrics.json" ]; then
        echo -n "${model}: "
        python -c "
import json
with open('outputs/oof_preds/${model}_metrics.json', 'r') as f:
    metrics = json.load(f)
    print(f\"SMAPE = {metrics['overall']['smape']:.4f} (std: {metrics.get('std_smape', 0):.4f})\")"
    fi
done

# Check submission files
echo -e "\nSubmission files:"
ls -la outputs/submission/test_out*.csv 2>/dev/null || echo "No submission files found"

echo -e "\nEvaluation complete!"
