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
  default     = "jmp-3@173391503/br-stats-agent@1474783799"
}

variable "create_github_oidc_provider" {
  description = "false when the account already has the GitHub Actions OIDC provider"
  type        = bool
  default     = true
}
