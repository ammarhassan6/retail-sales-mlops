#!/usr/bin/env bash
# ------------------------------------------------------------------
# One-time Azure setup for the retail sales API (instructor-approved replacement for AWS).
# Run it in Azure Cloud Shell, Bash (already logged in, no keys needed):
#   git clone -b feature/azure https://github.com/ammarhassan6/retail-sales-mlops.git
#   cd retail-sales-mlops && bash infra/azure/setup.sh
#
# Everything goes into ONE resource group (tag project=retail-sales-mlops):
#   Container Registry (Basic)  - stores the API Docker image                     (AWS: ECR)
#   Storage account             - private, versioned: raw data copy + deployed models  (AWS: S3)
#   Log Analytics workspace     - container logs, 30 days                         (AWS: CloudWatch)
#   Container Apps environment + app - runs the API, public HTTPS URL, 0-2 replicas (AWS: EC2)
#   Managed identity for GitHub - GitHub Actions logs in with OIDC, only from main, no secrets (AWS: IAM)
# At the end it prints the values to add as GitHub Actions variables.
# Delete everything again with: bash infra/azure/cleanup.sh
# ------------------------------------------------------------------
set -euo pipefail

LOCATION="${LOCATION:-uaenorth}"           # student subscriptions only allow a few regions (see README)
PROJECT="retail-sales-mlops"
RG="rg-retail-sales-mlops"
GITHUB_REPO="ammarhassan6/retail-sales-mlops"
APP="retail-sales-api"
ENV_NAME="cae-retail-api"
LOG_WORKSPACE="law-retail-api"
IDENTITY="id-github-deploy"
PULL_TOKEN="app-pull"            # registry token that can only pull images

# Give a role to an identity, but only if it doesn't have it yet (so the script can be re-run)
assign_role() {   # usage: assign_role <principal-id> <role> <scope>
  local count
  count=$(az role assignment list --assignee "$1" --role "$2" --scope "$3" --query "length(@)" -o tsv)
  if [ "$count" = "0" ]; then
    az role assignment create --assignee-object-id "$1" --assignee-principal-type ServicePrincipal \
      --role "$2" --scope "$3" -o none
  fi
}

SUB_ID=$(az account show --query id -o tsv)
TENANT_ID=$(az account show --query tenantId -o tsv)
SUFFIX=$(echo "$SUB_ID" | tr -d '-' | cut -c1-8)   # registry and storage names must be unique worldwide
ACR="retailmlops${SUFFIX}"
STORAGE="retailmlops${SUFFIX}"
echo "Subscription $SUB_ID, region $LOCATION"

echo "== Azure CLI extension + resource providers (first time takes a few minutes)"
az extension add --name containerapp --upgrade --yes --only-show-errors
for provider in Microsoft.App Microsoft.ContainerRegistry Microsoft.OperationalInsights \
                Microsoft.Storage Microsoft.ManagedIdentity; do
  az provider register --namespace "$provider" --wait
done

echo "== Resource group $RG"
az group create --name "$RG" --location "$LOCATION" --tags project="$PROJECT" -o none

echo "== Container Registry $ACR (Basic, no admin password)"
az acr show --resource-group "$RG" --name "$ACR" -o none 2> /dev/null || \
  az acr create --resource-group "$RG" --name "$ACR" --sku Basic --admin-enabled false \
    --tags project="$PROJECT" -o none

echo "== Storage account $STORAGE (private, HTTPS only, versioning on)"
az storage account create --resource-group "$RG" --name "$STORAGE" --sku Standard_LRS --kind StorageV2 \
  --https-only true --min-tls-version TLS1_2 --allow-blob-public-access false \
  --tags project="$PROJECT" -o none
az storage account blob-service-properties update --resource-group "$RG" --account-name "$STORAGE" \
  --enable-versioning true -o none
for container in raw models; do
  exists=$(az storage container-rm exists --resource-group "$RG" --storage-account "$STORAGE" \
    --name "$container" --query exists -o tsv)
  if [ "$exists" != "true" ]; then
    az storage container-rm create --resource-group "$RG" --storage-account "$STORAGE" --name "$container" -o none
  fi
done

echo "== Log Analytics workspace $LOG_WORKSPACE"
az monitor log-analytics workspace create --resource-group "$RG" --workspace-name "$LOG_WORKSPACE" \
  --retention-time 30 --tags project="$PROJECT" -o none
LOG_ID=$(az monitor log-analytics workspace show -g "$RG" -n "$LOG_WORKSPACE" --query customerId -o tsv)
LOG_KEY=$(az monitor log-analytics workspace get-shared-keys -g "$RG" -n "$LOG_WORKSPACE" --query primarySharedKey -o tsv)

echo "== Container Apps environment $ENV_NAME (takes a few minutes)"
if ! az containerapp env show -g "$RG" -n "$ENV_NAME" -o none 2> /dev/null; then
  az containerapp env create --resource-group "$RG" --name "$ENV_NAME" --location "$LOCATION" \
    --logs-workspace-id "$LOG_ID" --logs-workspace-key "$LOG_KEY" --tags project="$PROJECT" -o none
fi

echo "== Container app $APP"
# Starts with Microsoft's small sample image; the first GitHub deploy replaces it with our API.
if ! az containerapp show -g "$RG" -n "$APP" -o none 2> /dev/null; then
  az containerapp create --resource-group "$RG" --name "$APP" --environment "$ENV_NAME" \
    --image mcr.microsoft.com/k8se/quickstart:latest --target-port 80 --ingress external \
    --cpu 0.5 --memory 1.0Gi --min-replicas 0 --max-replicas 2 \
    --tags project="$PROJECT" -o none
fi
# The app pulls images with a registry TOKEN that may ONLY pull (built-in scope map _repositories_pull),
# valid 30 days. Its password goes straight into the app's encrypted secrets - never printed, never in GitHub.
# (Pulling with a managed identity failed on the Container Apps "express" environment.)
echo "== Pull-only registry token $PULL_TOKEN"
if az acr token show --registry "$ACR" --name "$PULL_TOKEN" -o none 2> /dev/null; then
  PULL_PASSWORD=$(az acr token credential generate --registry "$ACR" --name "$PULL_TOKEN" --password1 \
    --expiration-in-days 30 --query "passwords[0].value" -o tsv --only-show-errors)
else
  PULL_PASSWORD=$(az acr token create --registry "$ACR" --name "$PULL_TOKEN" --scope-map _repositories_pull \
    --expiration-in-days 30 --query "credentials.passwords[0].value" -o tsv --only-show-errors)
fi
az containerapp registry set -g "$RG" -n "$APP" --server "${ACR}.azurecr.io" \
  --username "$PULL_TOKEN" --password "$PULL_PASSWORD" -o none
unset PULL_PASSWORD

echo "== Identity for GitHub Actions (OIDC, only from the main branch)"
az identity create --resource-group "$RG" --name "$IDENTITY" --tags project="$PROJECT" -o none
CLIENT_ID=$(az identity show -g "$RG" -n "$IDENTITY" --query clientId -o tsv)
GITHUB_PRINCIPAL=$(az identity show -g "$RG" -n "$IDENTITY" --query principalId -o tsv)
# GitHub's OIDC token names the repo either as "owner/repo" or, in the newer format, with the
# account and repository ids ("owner@123/repo@456"). Trust both forms - still only the main branch.
REPO_IDS=$(curl -s "https://api.github.com/repos/${GITHUB_REPO}" | jq -r '"\(.owner.login)@\(.owner.id)/\(.name)@\(.id)"')
az identity federated-credential create --resource-group "$RG" --identity-name "$IDENTITY" \
  --name github-main --issuer https://token.actions.githubusercontent.com \
  --subject "repo:${GITHUB_REPO}:ref:refs/heads/main" --audiences api://AzureADTokenExchange -o none
az identity federated-credential create --resource-group "$RG" --identity-name "$IDENTITY" \
  --name github-main-ids --issuer https://token.actions.githubusercontent.com \
  --subject "repo:${REPO_IDS}:ref:refs/heads/main" --audiences api://AzureADTokenExchange -o none
# Permissions: manage resources in THIS resource group only + write to the "models" container only
RG_ID=$(az group show -n "$RG" --query id -o tsv)
STORAGE_ID=$(az storage account show -g "$RG" -n "$STORAGE" --query id -o tsv)
assign_role "$GITHUB_PRINCIPAL" Contributor "$RG_ID"
assign_role "$GITHUB_PRINCIPAL" "Storage Blob Data Contributor" "${STORAGE_ID}/blobServices/default/containers/models"

FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)

echo
echo "=================================================================="
echo " Done. Add these as GitHub Actions VARIABLES (not secrets):"
echo " Settings -> Secrets and variables -> Actions -> Variables -> New repository variable"
echo "=================================================================="
echo " AZURE_CLIENT_ID        = $CLIENT_ID"
echo " AZURE_TENANT_ID        = $TENANT_ID"
echo " AZURE_SUBSCRIPTION_ID  = $SUB_ID"
echo " AZURE_RESOURCE_GROUP   = $RG"
echo " ACR_NAME               = $ACR"
echo " CONTAINER_APP          = $APP"
echo " STORAGE_ACCOUNT        = $STORAGE"
echo "------------------------------------------------------------------"
echo " API address (our API after the first deploy): https://$FQDN"
