output "url" {
  value = "https://${aws_cloudfront_distribution.app.domain_name}"
}

output "ecr_repository" {
  value = aws_ecr_repository.app.repository_url
}

output "db_address" {
  value = aws_db_instance.db.address
}

output "db_secret_arn" {
  value = aws_db_instance.db.master_user_secret[0].secret_arn
}

output "deploy_role_arn" {
  value = aws_iam_role.deploy.arn
}

output "eval_role_arn" {
  value = aws_iam_role.eval.arn
}

output "eval_bucket" {
  value = aws_s3_bucket.eval.bucket
}
