# MLOps IaC Pipeline

Infrastructure-as-Code (IaC) pipeline for containerizing and deploying a machine learning service to **AWS ECS (Fargate)** using **Terraform**, with full local AWS Cloud via **Floci**.

![Terraform](https://img.shields.io/badge/Terraform-%3E%3D1.5-623CE4?logo=terraform&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?logo=docker&logoColor=white)
![AWS ECS](https://img.shields.io/badge/AWS-ECS%20Fargate-FF9900?logo=amazonaws&logoColor=white)
![Floci](https://img.shields.io/badge/Local%20Cloud-Floci-10B981)

## Overview

This repository automates the provisioning and local deployment of a containerized ML inference service. All AWS resources (VPC, Subnets, Security Groups, IAM Roles, CloudWatch Logs, and ECS Fargate Services) are provisioned locally against **Floci** using real Docker containers.

### Architecture

1. **Application Layer:** Containerized ML API (`[e.g., FastAPI]`) serving predictions over HTTP.
2. **Infrastructure Layer:** Terraform modules defining the VPC, networking, IAM execution role, CloudWatch log group, and ECS Fargate cluster/service.
3. **Local Emulation Layer:** Floci running on `http://localhost:4566`, backed by the host Docker daemon to execute ECS tasks as live containers.

---

## Project Structure

```text
mlops-iac-pipeline/
├── docker-compose.floci.yml   # Local Floci AWS emulator setup
├── Dockerfile                 # ML service container definition
├── infra/                     # Terraform IaC configuration
│   ├── providers.tf           # AWS provider routed to Floci endpoints
│   ├── variables.tf           # Configurable region, image, and port variables
│   ├── main.tf                # VPC, IAM, CloudWatch, and ECS resources
│   └── outputs.tf             # Cluster ARN, service name, and task definition ARN
├── src/                       # [ML model & API source code]
└── README.md
```

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) & Docker Compose
- [Terraform](https://developer.hashicorp.com/terraform/install) (`>= 1.5.0`)
- [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) (for inspecting local ECS services)

## Quick Start (Local Deployment with Floci)

### 1. Clone the Repository

```bash
git clone https://github.com/Mazinghorab/mlops-iac-pipeline.git
cd mlops-iac-pipeline
```

### 2. Start Floci

```bash
docker compose -f docker-compose.floci.yml up -d
```

The Floci Web Console is available at `http://localhost:4566/_floci/ui`.

### 3. Build the ML Service Image

Build the container image locally so Floci's Docker engine can launch it as an ECS task:

```bash
docker build -t mlops-iac-pipeline:latest .
```

### 4. Provision Infrastructure with Terraform

```bash
cd infra
terraform init
terraform plan
terraform apply -auto-approve
```

### 5. Verify the Deployment

Point the AWS CLI at Floci and inspect the running ECS service:

```bash
export AWS_ENDPOINT_URL=http://localhost:4566
export AWS_ACCESS_KEY_ID=test
export AWS_SECRET_ACCESS_KEY=test
export AWS_DEFAULT_REGION=us-east-1

aws ecs describe-services \
  --cluster mlops-iac-pipeline-cluster \
  --services mlops-iac-pipeline-service

docker ps
```

## Configuration

| Variable | Description | Default |
| :--- | :--- | :--- |
| `aws_region` | Target AWS region | `us-east-1` |
| `floci_endpoint` | Local Floci endpoint URL | `http://localhost:4566` |
| `project_name` | Resource naming prefix | `mlops-iac-pipeline` |
| `container_image` | Docker image tag or ECR URI | `mlops-iac-pipeline:latest` |
| `container_port` | Port exposed by the ML service | `8000` |
| `desired_count` | Number of ECS task replicas | `1` |

## Teardown

Destroy the Terraform-managed resources and stop Floci:

```bash
cd infra
terraform destroy -auto-approve
cd ..
docker compose -f docker-compose.floci.yml down
```
