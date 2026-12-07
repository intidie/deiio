# Lanzador de auto-broll para el acceso directo del escritorio.
# - Doble clic: pide el audio (.mp3/.wav) y, opcionalmente, el guion (.txt).
# - Arrastrar archivos sobre el icono: usa el .mp3/.wav y el .txt soltados.
# La salida se crea junto al audio, en su propia carpeta: <carpeta_del_audio>\<nombre_audio>

$ErrorActionPreference = "Stop"
$repo = $PSScriptRoot
Set-Location $repo
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$Host.UI.RawUI.WindowTitle = "auto-broll"

function Exit-WithPause([int]$code) {
    Write-Host ""
    Read-Host "Pulsa Enter para cerrar"
    exit $code
}

function Select-File([string]$title, [string]$filter) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = $title
    $dialog.Filter = $filter
    if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { return $dialog.FileName }
    return $null
}

$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No existe el entorno virtual (.venv). Instalalo con:" -ForegroundColor Red
    Write-Host "  py -3.12 -m venv .venv; .\.venv\Scripts\python -m pip install -r requirements.txt"
    Exit-WithPause 1
}

# 1) Archivos: arrastrados sobre el icono o elegidos con el selector
$audio = $args | Where-Object { $_ -match '\.(mp3|wav)$' } | Select-Object -First 1
$script = $args | Where-Object { $_ -match '\.txt$' } | Select-Object -First 1

if (-not $audio) {
    $audio = Select-File "auto-broll: elige el audio de locucion" "Audio (*.mp3;*.wav)|*.mp3;*.wav"
    if (-not $audio) { Write-Host "Cancelado."; exit 0 }
    if (-not $script) {
        $script = Select-File "Guion original (opcional): Cancelar = sin guion" "Guion (*.txt)|*.txt"
    }
    # El selector de Windows carga extensiones (p. ej. Google Drive) que
    # escriben mensajes inofensivos en la consola: se limpian.
    Clear-Host
}

# 2) Tono del guion
Write-Host ""
Write-Host "Audio: $audio"
Write-Host "Guion: $(if ($script) { $script } else { '(sin guion)' })"
Write-Host ""
Write-Host "Tono del guion:"
Write-Host "  [1] Humor: tu biblioteca y tus creadores favoritos (Enter)"
Write-Host "  [2] Serio: finanzas, gancho con tus creadores, GIFs + imagenes del tema, huecos"
Write-Host "  [3] Ultra serio: totalmente serio, nada de humor y movimiento sobrio"
$toneChoice = Read-Host "Elige 1, 2 o 3"
$tone = switch ($toneChoice) { "2" { "serio" } "3" { "ultra_serio" } default { "humor" } }

# 3) Proveedor del LLM
Write-Host ""
Write-Host "Proveedor de IA:"
Write-Host "  [1] Groq / nube, gratis (Enter)"
Write-Host "  [2] Gemini / nube, gratis"
Write-Host "  [3] Ollama / local en tu PC"
Write-Host "  [4] Claude Code (usa tu plan Pro/Max)"
$choice = Read-Host "Elige 1, 2, 3 o 4"
$provider = switch ($choice) { "2" { "gemini" } "3" { "local" } "4" { "claude" } default { "cloud" } }

# 4) Comprobar la API key del proveedor en la nube
$keyVar = switch ($provider) { "cloud" { "GROQ_API_KEY" } "gemini" { "GEMINI_API_KEY" } default { $null } }
$keyUrl = switch ($provider) { "cloud" { "https://console.groq.com/keys" } "gemini" { "https://aistudio.google.com/apikey" } default { $null } }
if ($keyVar) {
    $envFile = Join-Path $repo ".env"
    if (-not (Test-Path $envFile)) { Copy-Item (Join-Path $repo ".env.example") $envFile }
    $pattern = "^$keyVar=\S+"
    if (-not (Select-String -Path $envFile -Pattern $pattern -Quiet)) {
        if (-not (Select-String -Path $envFile -Pattern "^#?\s*$keyVar=" -Quiet)) {
            Add-Content -Path $envFile -Value "`n$keyVar=" -Encoding utf8
        }
        Write-Host "Falta $keyVar en .env (consiguela gratis en $keyUrl)." -ForegroundColor Yellow
        Write-Host "  Se abre el Bloc de notas: pega la clave justo despues de $keyVar= (sin espacios ni #) y guarda con Ctrl+S." -ForegroundColor Yellow
        Start-Process notepad.exe $envFile
        Read-Host "Cuando hayas guardado .env, pulsa Enter aqui"
        if (-not (Select-String -Path $envFile -Pattern $pattern -Quiet)) {
            Write-Host "Sigue sin $keyVar. Abortando." -ForegroundColor Red
            Exit-WithPause 1
        }
    }
}

# 5) Ejecutar
$audioItem = Get-Item -LiteralPath $audio
$base = $audioItem.DirectoryName
$output = Join-Path $base $audioItem.BaseName   # carpeta del proyecto (main.py la crea nueva si ya existe)
$cliArgs = @("main.py", "--audio", $audioItem.FullName, "--provider", $provider, "--tone", $tone, "--output", $base)
if ($script) { $cliArgs += @("--script", $script) }
if (Test-Path (Join-Path $output "scenes.json")) {
    $reuse = Read-Host "Ya existe un analisis previo en esa carpeta. Reutilizarlo? [s/N]"
    if ($reuse -match '^[sS]') { $cliArgs += "--reuse" }
}

Write-Host ""
& $python @cliArgs
$code = $LASTEXITCODE

if ($code -eq 0) {
    Write-Host ""
    Write-Host "Listo. Importa timeline.xml en Premiere (Archivo > Importar)." -ForegroundColor Green
    # Carpeta del proyecto recien creada (puede llamarse nombre_2 si ya existia otra).
    $made = Get-ChildItem -LiteralPath $base -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    Start-Process explorer.exe $(if ($made) { $made.FullName } else { $base })
} else {
    Write-Host "auto-broll termino con errores (codigo $code)." -ForegroundColor Red
}
Exit-WithPause $code
