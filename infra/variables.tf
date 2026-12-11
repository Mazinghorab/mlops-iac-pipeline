variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "floci_endpoint" {
  type    = string
  default = "http://localhost:4566"
}

variable "project_name" {
  type    = string
  default = "mlops-iac-pipeline"
}

variable "container_image" {
  description = "Local Docker image"
  type        = string
  default     = "mlops-iac-pipeline:latest"
}

variable "container_port" {
  description = "Port exposed by your ML service (e.g., 8000 for FastAPI/Uvicorn)"
  type        = number
  default     = 8000
}

variable "desired_count" {
  type    = number
  default = 1
}