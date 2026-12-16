Set-Location $PSScriptRoot
$env:TEMP="$PWD\.cache\tmp"
$env:TMP=$env:TEMP
$env:PIP_CACHE_DIR="$PWD\.cache\pip"
$env:TORCH_HOME="$PWD\.cache\torch"
$env:CUDA_CACHE_PATH="$PWD\.cache\cuda"
$env:npm_config_cache="$PWD\.cache\npm"
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$py="$PWD\.venv\Scripts\python.exe"
$env:GIT_CONFIG_COUNT='1'
$env:GIT_CONFIG_KEY_0='safe.directory'
$env:GIT_CONFIG_VALUE_0=$PSScriptRoot.Replace('\','/')
