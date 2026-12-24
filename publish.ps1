[CmdletBinding()]
param(
    [Parameter(Mandatory, Position=0, ValueFromRemainingArguments)]
    [string[]] $Paths,
    [switch] $CheckOnly
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Invoke-Git {
    param([string[]] $Arguments)
    $result = & git @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Git failed: git $($Arguments -join ' ')" }
    return $result
}
$branch = Invoke-Git @('branch','--show-current')
if ($branch -ne 'main') { throw 'Switch to main without discarding changes before publishing.' }
Invoke-Git @('fetch','origin','main') | Out-Null
if ((Invoke-Git @('rev-parse','HEAD')) -ne (Invoke-Git @('rev-parse','origin/main'))) {
    throw 'main differs from origin/main. Reconcile local commits or fast-forward safely before publishing.'
}
& git diff --cached --quiet
if ($LASTEXITCODE -ne 0) { throw 'The index already contains changes. Commit or unstage them yourself first.' }
$book = (Get-Content -Raw -Encoding utf8 '_data/books.json' | ConvertFrom-Json).'llm-engineering'
$selected = @()
$urls = @()
foreach ($inputPath in $Paths) {
    $full = (Resolve-Path -LiteralPath $inputPath).Path
    $root = (Get-Location).Path.TrimEnd('\') + '\'
    if (!$full.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)) { throw "Outside repository: $inputPath" }
    $path = $full.Substring($root.Length).Replace('\','/')
    if ($path -notmatch '^(?:(?:fa/)?book/(?:intro|chapters/[a-z0-9-]+)\.md|_posts/[0-9]{4}-[0-9]{2}-[0-9]{2}-[A-Za-z0-9_-]+\.(md|html)|pages/(?:about|privacy|roadmap)\.md)$') {
        throw "Not an eligible publication source: $path"
    }
    $text = Get-Content -LiteralPath $full -Raw -Encoding utf8
    if ($text -notmatch '(?s)\A(?:\uFEFF)?---\r?\n(.*?)\r?\n---(?:\r?\n|$)') { throw "Missing front matter: $path" }
    $front = $Matches[1]
    if ($front -match '(?im)^(?:published:\s*false|draft:\s*true)\s*$') { throw "Draft cannot be published: $path" }
    $urlMatch = [regex]::Match($front, '(?m)^permalink:\s*["'']?([^"''\r\n]+?)["'']?\s*$')
    if (!$urlMatch.Success) { throw "Missing explicit permalink: $path" }
    $url = $urlMatch.Groups[1].Value.Trim()
    if (!$url.StartsWith('/') -or $url.StartsWith('//')) { throw "Invalid permalink: $path" }
    if ($path -match '^(fa/)?book/') {
        $lang = if ($path.StartsWith('fa/')) { 'fa' } else { 'en' }
        $chapter = @($book.chapters | Where-Object {
            if ($lang -eq 'fa') {
                $_.status_fa -eq 'published' -and ($_.source_fa -eq $path -or ($_.url_fa -replace '^/','' -replace '\.html$','.md') -eq $path)
            } else { $_.status -eq 'published' -and $_.source -eq $path }
        })
        if ($chapter.Count -ne 1 -or $front -notmatch '(?m)^book_status:\s*published\s*$') {
            throw "Book source is not an already published edition: $path"
        }
        $expectedUrl = if ($lang -eq 'fa') { $chapter[0].url_fa } else { $chapter[0].url }
        if ($url -ne $expectedUrl) { throw "Canonical URL changed: $path" }
        & python scripts/book/book_editorial.py validate $chapter[0].number --lang $lang --file $full
        if ($LASTEXITCODE -ne 0) { throw "Book validation failed: $path" }
    } else {
        if ($front -notmatch '(?m)^lang:\s*(en|fa)\s*$') { throw "Missing language: $path" }
        if ($path.StartsWith('_posts/') -and $url -notmatch '^/(fa/)?writing/[a-z0-9-]+/$') { throw "Invalid article URL: $path" }
    }
    $changes = Invoke-Git @('status','--porcelain','--untracked-files=all','--',$path)
    if ($changes) { $selected += $path; $urls += $url }
}
$selected = @($selected | Select-Object -Unique)
if (!$selected.Count) { Write-Output 'No selected files have changes.'; exit 0 }
if ($CheckOnly) {
    $selected | ForEach-Object { Write-Output "Validated: $_" }
    exit 0
}
Invoke-Git (@('add','--') + $selected) | Out-Null
$message = if ($selected.Count -eq 1) { 'docs: publish ' + [IO.Path]::GetFileNameWithoutExtension($selected[0]) } else { "docs: publish $($selected.Count) manuscripts" }
Invoke-Git (@('commit','--only','-m',$message,'--') + $selected) | Out-Null
$sha = Invoke-Git @('rev-parse','HEAD')
try { Invoke-Git @('push','origin','main') | Out-Null }
catch { throw "Commit $sha is local. Push failed; reconcile main without force before retrying. $_" }
Write-Output "Commit: $sha"
$urls | ForEach-Object { Write-Output ("URL: https://mshojaei77.github.io" + $_) }
Write-Output 'Deployment: https://github.com/mshojaei77/mshojaei77.github.io/actions/workflows/publish-site.yml'
if (Get-Command gh -ErrorAction SilentlyContinue) {
    & gh run list --workflow publish-site.yml --branch main --commit $sha --limit 1 --json status,conclusion,url
}
