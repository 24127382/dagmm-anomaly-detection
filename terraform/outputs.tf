output "alb_dns_name" {
  value = aws_lb.app_alb.dns_name
}

output "ec2_public_ips" {
  value = aws_instance.workers[*].public_ip
}

output "s3_bucket_name" {
  value = aws_s3_bucket.ecg_bucket.bucket
}