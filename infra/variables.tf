variable "region" {
  type    = string
  default = "us-east-1"
}

variable "admin_cidr" {
  description = "The address allowed to reach the database, to load the data: your IP as x.x.x.x/32"
  type        = string
}

variable "github_repository" {
  description = "The repository whose workflow deploys, as GitHub writes it in the OIDC token: owner@id/name@id"
  type        = string
}

variable "create_github_oidc_provider" {
  description = "false when the account already has the GitHub Actions OIDC provider"
  type        = bool
  default     = true
}

variable "questions_per_5_minutes" {
  description = "Requests to /chat, /ask and /resume one IP may make in five minutes before CloudFront answers 429"
  type        = number
  default     = 20
}

variable "alert_email" {
  description = "Where the budget alert is sent"
  type        = string
}

variable "monthly_budget_usd" {
  description = "Monthly AWS spend that triggers the alert, actual or forecast"
  type        = number
  default     = 20
}
