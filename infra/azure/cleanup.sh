#!/usr/bin/env bash
# ------------------------------------------------------------------
# Deletes EVERYTHING setup.sh created. All resources live in one resource group,
# so deleting the group removes the registry, storage, logs, container app,
# managed identity and all role assignments inside it.
# Run it in Azure Cloud Shell after the demo:
#   bash infra/azure/cleanup.sh
# Afterwards delete the GitHub Actions variables (then the deploy workflow is skipped).
# ------------------------------------------------------------------
set -euo pipefail

RG="rg-retail-sales-mlops"

echo "Deleting resource group $RG and everything in it (takes a few minutes)..."
az group delete --name "$RG" --yes
echo
echo "Left over resources tagged project=retail-sales-mlops (should be empty):"
az resource list --tag project=retail-sales-mlops --query "[].id" -o tsv
echo "Done. Remember to delete the GitHub Actions variables as well."
