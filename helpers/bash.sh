#!/bin/bash

# Create evaluation directory
mkdir -p ../evaluation

# List of metric files
metrics=("precision" "recall" "f1" "map" "r_precision" "rr" "dcg" "ndcg" "utils")

# Create each metric file with a placeholder
for metric in "${metrics[@]}"; do
    touch "../evaluation/${metric}.py"
    echo "# TODO: Implement ${metric} metric functions" > "../evaluation/${metric}.py"
done

# Create __init__.py with the specified imports
cat <<EOL > ../evaluation/__init__.py
from .precision import precision_at_k
from .recall import recall_at_k
from .f1 import f1_score
from .map import mean_average_precision
from .r_precision import r_precision
from .rr import reciprocal_rank
from .dcg import dcg_at_k
from .ndcg import ndcg_at_k
from .utils import interpolated_precision, interpolated_map
EOL

echo "Evaluation folder and files created successfully!"
