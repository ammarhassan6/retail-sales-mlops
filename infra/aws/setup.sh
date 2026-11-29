#!/usr/bin/env bash
# ------------------------------------------------------------------
# One-time AWS setup for the retail sales API.
# Run it in AWS CloudShell (already logged in, no access keys needed):
#   git clone https://github.com/ammarhassan6/retail-sales-mlops.git
#   cd retail-sales-mlops && bash infra/aws/setup.sh
#
# Creates (all tagged project=retail-sales-mlops, all free-tier sized):
#   ECR repository  - stores the API Docker image (only the last 3 images kept)
#   S3 bucket       - private, versioned, encrypted: raw data copy + archive of deployed models
#   CloudWatch logs - container logs, kept 7 days
#   EC2 t3.micro    - Amazon Linux 2023 + Docker, runs the API on port 80 (no SSH, managed via SSM)
#   IAM             - a role for the EC2 instance, and a role GitHub Actions can assume via OIDC
#                     (only from the main branch of our repository, no stored access keys)
# At the end it prints the values to add as GitHub Actions variables.
# Delete everything again with: bash infra/aws/cleanup.sh
# ------------------------------------------------------------------
set -euo pipefail

REGION="${AWS_REGION:-ap-south-1}"
PROJECT="retail-sales-mlops"
GITHUB_REPO="ammarhassan6/retail-sales-mlops"
ECR_REPO="retail-sales-api"
LOG_GROUP="/retail-sales-api"
EC2_ROLE="retail-api-ec2-role"
DEPLOY_ROLE="retail-api-github-deploy"
SG_NAME="retail-api-sg"
INSTANCE_TYPE="t3.micro"

export AWS_DEFAULT_REGION="$REGION"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
BUCKET="${PROJECT}-${ACCOUNT_ID}"          # bucket names must be unique worldwide
echo "Account $ACCOUNT_ID, region $REGION"

# ---------- 1. ECR repository ----------
echo "== ECR repository"
aws ecr create-repository --repository-name "$ECR_REPO" \
  --image-scanning-configuration scanOnPush=true \
  --tags Key=project,Value="$PROJECT" > /dev/null || echo "   (already exists)"
# keep only the 3 newest images -> storage stays tiny
aws ecr put-lifecycle-policy --repository-name "$ECR_REPO" --lifecycle-policy-text '{
  "rules": [{"rulePriority": 1, "description": "keep last 3 images",
             "selection": {"tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 3},
             "action": {"type": "expire"}}]}' > /dev/null

# ---------- 2. S3 bucket ----------
echo "== S3 bucket $BUCKET"
if [ "$REGION" = "us-east-1" ]; then
  aws s3api create-bucket --bucket "$BUCKET" > /dev/null || echo "   (already exists)"
else
  aws s3api create-bucket --bucket "$BUCKET" \
    --create-bucket-configuration LocationConstraint="$REGION" > /dev/null || echo "   (already exists)"
fi
aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-versioning --bucket "$BUCKET" --versioning-configuration Status=Enabled
aws s3api put-bucket-encryption --bucket "$BUCKET" --server-side-encryption-configuration \
  '{"Rules": [{"ApplyServerSideEncryptionByDefault": {"SSEAlgorithm": "AES256"}}]}'
aws s3api put-bucket-tagging --bucket "$BUCKET" --tagging "TagSet=[{Key=project,Value=$PROJECT}]"

# ---------- 3. CloudWatch log group ----------
echo "== CloudWatch log group $LOG_GROUP"
aws logs create-log-group --log-group-name "$LOG_GROUP" --tags project="$PROJECT" || echo "   (already exists)"
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 7

# ---------- 4. IAM role for the EC2 instance ----------
# The instance may: pull images from ECR, be managed by SSM (deploys without SSH),
# and write container logs to our log group. Nothing else.
echo "== IAM role for EC2"
aws iam create-role --role-name "$EC2_ROLE" --tags Key=project,Value="$PROJECT" \
  --assume-role-policy-document '{"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
    "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}' > /dev/null \
  || echo "   (already exists)"
aws iam attach-role-policy --role-name "$EC2_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam attach-role-policy --role-name "$EC2_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam put-role-policy --role-name "$EC2_ROLE" --policy-name write-api-logs --policy-document "{
  \"Version\": \"2012-10-17\", \"Statement\": [{\"Effect\": \"Allow\",
    \"Action\": [\"logs:CreateLogStream\", \"logs:PutLogEvents\"],
    \"Resource\": \"arn:aws:logs:${REGION}:${ACCOUNT_ID}:log-group:${LOG_GROUP}:*\"}]}"
aws iam create-instance-profile --instance-profile-name "$EC2_ROLE" > /dev/null || echo "   (profile exists)"
aws iam add-role-to-instance-profile --instance-profile-name "$EC2_ROLE" --role-name "$EC2_ROLE" \
  2> /dev/null || true
sleep 15   # new instance profiles take a few seconds before EC2 can use them

# ---------- 5. Security group: only HTTP (port 80) in, no SSH ----------
echo "== Security group"
VPC_ID=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query "Vpcs[0].VpcId" --output text)
SG_ID=$(aws ec2 describe-security-groups --filters Name=group-name,Values="$SG_NAME" Name=vpc-id,Values="$VPC_ID" \
  --query "SecurityGroups[0].GroupId" --output text)
if [ "$SG_ID" = "None" ]; then
  SG_ID=$(aws ec2 create-security-group --group-name "$SG_NAME" --vpc-id "$VPC_ID" \
    --description "HTTP to the retail sales API" \
    --tag-specifications "ResourceType=security-group,Tags=[{Key=project,Value=$PROJECT}]" \
    --query GroupId --output text)
  aws ec2 authorize-security-group-ingress --group-id "$SG_ID" --protocol tcp --port 80 --cidr 0.0.0.0/0 > /dev/null
fi

# ---------- 6. EC2 instance ----------
echo "== EC2 instance"
INSTANCE_ID=$(aws ec2 describe-instances \
  --filters Name=tag:project,Values="$PROJECT" Name=instance-state-name,Values=pending,running,stopped \
  --query "Reservations[0].Instances[0].InstanceId" --output text)
if [ "$INSTANCE_ID" = "None" ]; then
  # latest Amazon Linux 2023 image, looked up from AWS's public parameter (no hard-coded AMI id)
  AMI_ID=$(aws ssm get-parameter --name /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
    --query Parameter.Value --output text)
  # runs once at first boot: install and start Docker
  USER_DATA=$'#!/bin/bash\ndnf install -y docker\nsystemctl enable --now docker\n'
  INSTANCE_ID=$(aws ec2 run-instances --image-id "$AMI_ID" --instance-type "$INSTANCE_TYPE" \
    --iam-instance-profile Name="$EC2_ROLE" --security-group-ids "$SG_ID" \
    --metadata-options HttpTokens=required \
    --block-device-mappings "DeviceName=/dev/xvda,Ebs={VolumeSize=16,VolumeType=gp3,Encrypted=true}" \
    --user-data "$USER_DATA" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=retail-sales-api},{Key=project,Value=$PROJECT}]" \
                         "ResourceType=volume,Tags=[{Key=project,Value=$PROJECT}]" \
    --query "Instances[0].InstanceId" --output text)
  aws ec2 wait instance-running --instance-ids "$INSTANCE_ID"
fi

# ---------- 7. GitHub Actions -> AWS via OIDC (no access keys) ----------
echo "== GitHub OIDC provider + deploy role"
aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
  --client-id-list sts.amazonaws.com --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 \
  > /dev/null 2>&1 || echo "   (provider exists)"
# Trust policy: ONLY workflows running on the main branch of our repository may use this role
aws iam create-role --role-name "$DEPLOY_ROLE" --tags Key=project,Value="$PROJECT" \
  --assume-role-policy-document "{
  \"Version\": \"2012-10-17\", \"Statement\": [{\"Effect\": \"Allow\",
    \"Principal\": {\"Federated\": \"arn:aws:iam::${ACCOUNT_ID}:oidc-provider/token.actions.githubusercontent.com\"},
    \"Action\": \"sts:AssumeRoleWithWebIdentity\",
    \"Condition\": {\"StringEquals\": {
      \"token.actions.githubusercontent.com:aud\": \"sts.amazonaws.com\",
      \"token.actions.githubusercontent.com:sub\": \"repo:${GITHUB_REPO}:ref:refs/heads/main\"}}}]}" \
  > /dev/null || echo "   (role exists)"
# Permissions: push to OUR ECR repo, run a deploy command on OUR instance, archive models in OUR bucket
aws iam put-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy-retail-api --policy-document "{
  \"Version\": \"2012-10-17\", \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": \"ecr:GetAuthorizationToken\", \"Resource\": \"*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"ecr:BatchCheckLayerAvailability\", \"ecr:InitiateLayerUpload\",
       \"ecr:UploadLayerPart\", \"ecr:CompleteLayerUpload\", \"ecr:PutImage\", \"ecr:BatchGetImage\",
       \"ecr:DescribeImages\"],
     \"Resource\": \"arn:aws:ecr:${REGION}:${ACCOUNT_ID}:repository/${ECR_REPO}\"},
    {\"Effect\": \"Allow\", \"Action\": \"ssm:SendCommand\",
     \"Resource\": [\"arn:aws:ec2:${REGION}:${ACCOUNT_ID}:instance/${INSTANCE_ID}\",
                  \"arn:aws:ssm:${REGION}::document/AWS-RunShellScript\"]},
    {\"Effect\": \"Allow\", \"Action\": [\"ssm:GetCommandInvocation\", \"ec2:DescribeInstances\"], \"Resource\": \"*\"},
    {\"Effect\": \"Allow\", \"Action\": \"s3:PutObject\", \"Resource\": \"arn:aws:s3:::${BUCKET}/models/*\"}]}"

PUBLIC_DNS=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
  --query "Reservations[0].Instances[0].PublicDnsName" --output text)

echo
echo "=================================================================="
echo " Done. Add these as GitHub Actions VARIABLES (not secrets):"
echo " Settings -> Secrets and variables -> Actions -> Variables -> New repository variable"
echo "=================================================================="
echo " AWS_REGION       = $REGION"
echo " AWS_ROLE_ARN     = arn:aws:iam::${ACCOUNT_ID}:role/${DEPLOY_ROLE}"
echo " ECR_REPOSITORY   = $ECR_REPO"
echo " EC2_INSTANCE_ID  = $INSTANCE_ID"
echo " S3_BUCKET        = $BUCKET"
echo "------------------------------------------------------------------"
echo " API address after the first deploy: http://$PUBLIC_DNS"
