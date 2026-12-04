output "url" {
  value = "http://${aws_lb.app.dns_name}"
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
