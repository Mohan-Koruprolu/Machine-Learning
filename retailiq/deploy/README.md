# AWS deployment reference (not deployed)

The application runs locally in Compose and has a private ECS Fargate CloudFormation template. The template creates an ECS cluster, service, execution and task roles, and CloudWatch log group. It does **not** create a VPC, RDS instance, ECR repository, NAT gateway, load balancer or S3 bucket. Deploying AWS resources costs money; review regional pricing and remove resources when finished.

## Prerequisites

- AWS account/CLI, a VPC with private subnets and task security group; outbound connectivity to ECR, CloudWatch Logs, Secrets Manager and (if enabled) Bedrock via endpoints or NAT.
- PostgreSQL 16 on RDS with supported pgvector extension. Configure TLS (`sslmode=require` or verify-full with CA), restrict ingress from task security group, and create a database and restricted runtime principal.
- Initialize schema using a separate migration identity with extension/table privileges. Grant the runtime principal SELECT on warehouse/knowledge tables; do not use the migration owner for API traffic.
- Store full DATABASE_URL and a random APP_API_KEY as separate plain-string Secrets Manager secrets (never commit their values). If using customer-managed KMS keys, extend execution-role permission to the specific key.
- Build and push the Dockerfile to an existing private ECR repository; use an immutable tag or digest.
- Initialize the database before starting the service: run `python warehouse.py --if-empty` from a trusted network location with the migration URL.

## Template deployment

Validate without creating resources:

```bash
aws cloudformation validate-template --template-body file://deploy/ecs.yaml
```

Deploy explicitly after reviewing cost and IAM:

```bash
aws cloudformation deploy --stack-name retailiq-api \
  --template-file deploy/ecs.yaml --capabilities CAPABILITY_IAM \
  --parameter-overrides ImageUri=YOUR_ECR_IMAGE Subnets=subnet-EXAMPLE,subnet-EXAMPLE2 \
  SecurityGroup=sg-EXAMPLE DatabaseUrlSecretArn=YOUR_DB_SECRET_ARN ApiKeySecretArn=YOUR_API_SECRET_ARN
```

The ECS service is private; use a private client/VPN or add an authenticated TLS load balancer separately. CloudWatch logs capture service audit metadata. Prometheus/Grafana are provided for local Compose; cloud metric scraping and alarms require further configuration.

Optional Bedrock: set BedrockModelId and BedrockResourceArn to a supported model and its authorized resource. Cross-region inference profiles can require extra region/model permissions; keep scope minimal. The code uses Converse and validates tool identifiers; model errors fall back to deterministic routing. No external model inference has been validated in this repository yet.

For S3 ingestion, use `python s3_ingest.py s3://your-bucket/olist --limit 10000` from a trusted migration job with scoped `s3:GetObject` on that prefix. The ingestion deliberately replaces the current retail dataset. Public review text may contain personal data; review licensing, redaction and retention first.

Remove the ECS stack when finished: `aws cloudformation delete-stack --stack-name retailiq-api`. This does not remove independently created RDS, ECR, S3, networking or secrets.

## Validation status

The local CI tests exercise real pgvector and API paths. CloudFormation is a deployment reference, not evidence of an actual AWS deployment. Live AWS, cloud networking, credentials, IAM policy review, TLS ingress and cost controls need to be verified in the target account.
