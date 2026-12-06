# Run in the user's own PowerShell session, where Git Credential Manager is available.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
$expectedRemote = 'https://github.com/Mehrshad06/MK-CS.git'
$actualRemote = (& git remote get-url origin).Trim()
if ($actualRemote -ne $expectedRemote) { throw 'Unexpected remote; refusing to publish elsewhere.' }
if ((& git branch --show-current).Trim() -ne 'main') { throw 'Expected the prepared main branch.' }
if (& git status --porcelain) { throw 'Uncommitted changes exist; inspect them before publishing.' }
& git -c credential.username=Mehrshad06 push -u origin main
if ($LASTEXITCODE -ne 0) { throw 'Push failed. Authenticate with GitHub in your own session, then retry. No force push is used.' }
$localCommit = (& git rev-parse HEAD).Trim()
$remoteLine = (& git ls-remote origin refs/heads/main)
if ($LASTEXITCODE -ne 0 -or -not $remoteLine) { throw 'Could not verify the remote branch.' }
$remoteCommit = ($remoteLine -split '\s+')[0]
if ($remoteCommit -ne $localCommit) { throw 'Remote commit does not match the prepared local commit.' }
$receipt = @{ repository=$expectedRemote; local_commit=$localCommit; remote_commit=$remoteCommit; verified=$true }
$receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $projectRoot 'work/publication/user_push_receipt.json')
Write-Output "Verified: https://github.com/Mehrshad06/MK-CS/commit/$localCommit"
