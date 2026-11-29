#!/usr/bin/env bash
# ------------------------------------------------------------------
# Deletes EVERYTHING setup.sh created, so nothing keeps costing money.
# Run it in AWS CloudShell after the demo:
#   bash infra/aws/cleanup.sh
# Afterwards delete the GitHub Actions variables too (then the deploy workflow is skipped),
# and check Billing the next day.
# The budget alert is kept on purpose.
# ------------------------------------------------------------------
set -uo pipefail     # no "-e": keep going if one resource is already gone

REGION="${AWS_REGION:-ap-south-1}"
PROJECT="retail-sales-mlops"
ECR_REPO="retail-sales-api"
LOG_GROUP="/retail-sales-api"
EC2_ROLE="retail-api-ec2-role"
DEPLOY_ROLE="retail-api-github-deploy"
SG_NAME="retail-api-sg"

export AWS_DEFAULT_REGION="$REGION"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
BUCKET="${PROJECT}-${ACCOUNT_ID}"

echo "== Terminating EC2 instances tagged project=$PROJECT"
IDS=$(aws ec2 describe-instances \
  --filters Name=tag:project,Values="$PROJECT" Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query "Reservations[].Instances[].InstanceId" --output text)
if [ -n "$IDS" ]; then
  aws ec2 terminate-instances --instance-ids $IDS > /dev/null
  aws ec2 wait instance-terminated --instance-ids $IDS     # the volume is deleted with the instance
fi

echo "== Security group"
SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" \
  --query "SecurityGroups[0].GroupId" --output text)
[ "$SG_ID" != "None" ] && aws ec2 delete-security-group --group-id "$SG_ID"

echo "== ECR repository (with all images)"
aws ecr delete-repository --repository-name "$ECR_REPO" --force > /dev/null

echo "== S3 bucket (all object versions, then the bucket)"
python3 -c "import boto3; boto3.resource('s3').Bucket('$BUCKET').object_versions.delete()"
aws s3api delete-bucket --bucket "$BUCKET"

echo "== CloudWatch log group"
aws logs delete-log-group --log-group-name "$LOG_GROUP"

echo "== IAM roles"
aws iam remove-role-from-instance-profile --instance-profile-name "$EC2_ROLE" --role-name "$EC2_ROLE"
aws iam delete-instance-profile --instance-profile-name "$EC2_ROLE"
aws iam detach-role-policy --role-name "$EC2_ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam detach-role-policy --role-name "$EC2_ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam delete-role-policy --role-name "$EC2_ROLE" --policy-name write-api-logs
aws iam delete-role --role-name "$EC2_ROLE"
aws iam delete-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy-retail-api
aws iam delete-role --role-name "$DEPLOY_ROLE"
aws iam delete-open-id-connect-provider \
  --open-id-connect-provider-arn "arn:aws:iam::${ACCOUNT_ID}:oidc-provider/token.actions.githubusercontent.com"

echo
echo "== Left over (should be empty):"
aws resourcegroupstaggingapi get-resources --tag-filters Key=project,Values="$PROJECT" \
  --query "ResourceTagMappingList[].ResourceARN" --output text
echo "Done. Remember to delete the GitHub Actions variables as well."
