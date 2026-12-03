param(
    [string]$RepoName = "basketbol-sut-kimliklendirme",
    [string]$Owner = "eladogannnn85-max",
    [ValidateSet("public", "private")]
    [string]$Visibility = "public"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "Git bulunamadi. Kurulum: winget install Git.Git"
}

if (-not (Test-Path ".git")) {
    git init -b main
}

git add .
git status

$hasCommit = $false
try {
    git rev-parse --verify HEAD *> $null
    $hasCommit = $true
} catch {
    $hasCommit = $false
}

if (-not $hasCommit) {
    git commit -m "feat: initial basketball shot biomechanics skeleton with multi-agent self-critique"
} else {
    $pending = git status --porcelain
    if ($pending) {
        git commit -m "chore: update project skeleton and self-critique audit"
    }
}

$remoteUrl = "https://github.com/$Owner/$RepoName.git"

if (Get-Command gh -ErrorAction SilentlyContinue) {
    gh auth status
    $exists = $true
    try {
        gh repo view "$Owner/$RepoName" *> $null
    } catch {
        $exists = $false
    }
    if (-not $exists) {
        gh repo create "$Owner/$RepoName" "--$Visibility" --source=. --remote=origin --push
    } else {
        if (-not (git remote | Select-String -SimpleMatch "origin")) {
            git remote add origin $remoteUrl
        }
        git push -u origin main
    }
} else {
    Write-Warning "GitHub CLI (gh) bulunamadi. GitHub uzerinde '$Owner/$RepoName' reposunu olusturup asagidaki komutlari calistirin:"
    Write-Host "git remote add origin $remoteUrl"
    Write-Host "git push -u origin main"
}
