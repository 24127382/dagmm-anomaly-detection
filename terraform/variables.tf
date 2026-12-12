variable "aws_region" {
  description = "AWS region"
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Project prefix for naming and tagging resources"
  type        = string
  default     = "ecg-anomaly"
}

variable "env" {
  description = "Environment name"
  type        = string
  default     = "demo-1w"
}

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.20.0.0/16"
}

variable "public_subnet_cidrs" {
  description = "Two public subnet CIDRs across two AZs for ALB and EC2"
  type        = list(string)
  default     = ["10.20.1.0/24", "10.20.2.0/24"]
}

variable "instance_type" {
  description = "EC2 instance type for 1-week demo"
  type        = string
  default     = "t3a.small"
}

variable "ami_id" {
  description = "Ubuntu 24.04 / Amazon Linux AMI ID in target region"
  type        = string
}

variable "key_name" {
  description = "Existing AWS EC2 Key Pair name for SSH"
  type        = string
  default     = ""
}

variable "allowed_ssh_cidr" {
  description = "Your IP CIDR allowed for SSH port 22 (e.g. 203.0.113.10/32)"
  type        = string
}

variable "s3_bucket_name" {
  description = "Unique private S3 bucket name for ECG signals, plots, and artifacts"
  type        = string
}