# auto-broll

Complemento de **LaFe-tool**: toma el audio de locución (`.mp3` / `.wav`), obtiene los tiempos exactos con `faster-whisper`, pide a un LLM (Groq o Ollama) qué B-roll poner en cada momento, descarga los recursos (memes, imágenes y video stock) y exporta un `timeline.xml` (XMEML v4) para Premiere Pro, en una secuencia vertical **1080x1920 a 30 fps**, con los clips en la pista **V2**.

No renderiza video: el render con subtítulos lo hace LaFe-tool y el ensamblaje final se hace en Premiere.

```
audio ─► transcriber ─► transcript.json
          (+ guion .txt opcional)
      ─► analyzer (Groq | Ollama) ─► scenes.json
      ─► fetcher  (DuckDuckGo | Pexels) ─► assets/broll_001.jpg …
      ─► exporter ─► timeline.xml
```

## Instalación (PowerShell)

```powershell
git clone https://github.com/intidie/deiio.git
cd deiio
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env   # pega tu GROQ_API_KEY (y PEXELS_API_KEY si la tienes)
```

> Si PowerShell bloquea `Activate.ps1`, ejecuta: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**GPU (opcional):** si hay CUDA disponible, faster-whisper la usa sola (`float16`). Si no, usa la CPU con `int8`.

**Modo local (opcional):** instala [Ollama](https://ollama.com) y descarga el modelo:

```powershell
ollama pull qwen2.5:7b
```

## Uso

```powershell
# Uso diario (Groq). Solo con el audio:
python main.py --audio "C:\LaFe\salida\locucion.mp3"

# Con el guion original, para que respete la ortografía, los nombres propios y las anotaciones [entre corchetes]:
python main.py --audio "C:\LaFe\salida\locucion.mp3" --script "C:\LaFe\guiones\video01.txt"

# Uso intensivo, sin límite diario (Ollama local) y un modelo Whisper más preciso:
python main.py --audio .\locucion.wav --script .\guion.txt --provider local --whisper-model small

# Carpeta de salida propia y reutilización de transcript/scenes ya generados:
python main.py --audio .\locucion.mp3 --output .\broll_video01 --reuse
```

| Opción | Descripción |
|---|---|
| `--audio` | Audio de locución `.mp3` o `.wav` (**requerido**) |
| `--script` | Guion original `.txt` (opcional) |
| `--output` | Carpeta de salida (por defecto `./output_<nombre_audio>`) |
| `--provider` | `cloud` (Groq, por defecto) o `local` (Ollama) |
| `--whisper-model` | `tiny`, `base` (por defecto), `small`, `medium`, `large-v3` |
| `--reuse` | Reutiliza `transcript.json` / `scenes.json` si ya existen |
| `-v` | Logs detallados |

### Salida

```
output_locucion/
├── transcript.json   # segmentos de Whisper (depuración)
├── scenes.json       # escenas del LLM, ya validadas y sin solapes
├── assets.json       # qué archivo corresponde a cada escena y de dónde salió
├── assets/           # broll_001.jpg, broll_002.png, broll_003.mp4 …
└── timeline.xml      # XMEML v4 para Premiere Pro
```

Si quieres cambiar una búsqueda, edita `scenes.json` y vuelve a ejecutar el comando con `--reuse`. Así no se vuelve a transcribir ni a llamar al LLM.

## Probar el pipeline paso a paso

1. Genera el video y la locución con LaFe-tool. Por ejemplo, `locucion.mp3` y el guion `guion.txt`.
2. Ejecuta:
   ```powershell
   python main.py --audio .\locucion.mp3 --script .\guion.txt -v
   ```
3. Revisa `output_locucion\scenes.json`: los tiempos deben coincidir con lo que se oye y las `search_query` deben estar en inglés.
4. Revisa `output_locucion\assets\`: los archivos van numerados en orden cronológico.
5. En Premiere Pro, ve a **Archivo → Importar** y elige `timeline.xml`. Se crea una secuencia 1080x1920 a 30 fps con:
   - **V1** vacía: arrastra ahí el video con subtítulos de LaFe-tool, empezando en `00:00:00:00`.
   - **V2** con el B-roll, sincronizado y con keyframes de escala y posición (`zoom_in`, `zoom_out`, `pan_left` o `static`).
   - **A1** con la locución como referencia. Puedes silenciarla o borrarla si ya usas el audio del video.
6. Si Premiere no encuentra algún archivo (por ejemplo, porque moviste la carpeta), usa **Vincular medios** y apunta a `assets\`.

### Ejemplo de guion

```text
Hoy te cuento por qué Elon Musk compró Twitter [meme de dinero volando].
Nadie lo esperaba [imagen de la sede de Twitter en San Francisco]...
```

Las anotaciones entre corchetes se usan como pista fuerte para el tipo de visual y la búsqueda. Los tiempos siempre salen del audio.

## Notas

- **DuckDuckGo** limita el número de peticiones. Si ves `Ratelimit`, espera un par de minutos y vuelve a lanzar con `--reuse`.
- **Pexels** es gratis: https://www.pexels.com/api/. Sin clave, las escenas `stock_video` usan imágenes.
- Las imágenes `.webp` y `.gif` se convierten a `.png` para que Premiere pueda importarlas.
- Revisa las licencias de las imágenes descargadas antes de publicar.
