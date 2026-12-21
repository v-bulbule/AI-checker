Set-Location $PSScriptRoot
if (-not (Test-Path .env)) {
  function key { -join (1..2 | ForEach-Object { [guid]::NewGuid().ToString('N') }) }
  Set-Content .env -Encoding ascii -Value @("ENV=production", "DOCS_ENABLED=true", "AI_API_KEYS=backend:$(key)", "AI_API_ADMIN_KEYS=admin:$(key)", "AI_RESULT_SIGNING_KEY=$(key)")
  Write-Host "Created .env with new keys."
}
docker compose up -d --build
Write-Host "First start downloads about 3.6 GB. Watch: docker compose logs -f"
