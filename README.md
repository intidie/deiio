# auto-broll

Complemento de **LaFe-tool**: toma el audio de locución (`.mp3` / `.wav`), obtiene los tiempos exactos con `faster-whisper`, pide a un LLM (Groq, Gemini, Ollama o Claude Code) qué B-roll poner en cada momento, descarga los recursos (memes, imágenes y video stock) y exporta un `timeline.xml` (XMEML v4) para Premiere Pro, en una secuencia vertical **1080x1920 a 30 fps**, con los clips en la pista **V2**.

No renderiza video: el render con subtítulos lo hace LaFe-tool y el ensamblaje final se hace en Premiere.

```
audio ─► transcriber ─► transcript.json
          (+ guion .txt opcional)
      ─► analyzer (Groq | Gemini | Ollama | Claude Code) ─► scenes.json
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
notepad .env   # pega tu GROQ_API_KEY (y GEMINI_API_KEY / PEXELS_API_KEY si las tienes)
```

> Si PowerShell bloquea `Activate.ps1`, ejecuta: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**GPU (opcional):** si hay CUDA disponible, faster-whisper la usa sola (`float16`). Si no, usa la CPU con `int8`.

## Modo reacciones (por defecto)

Pone un **GIF de reacción por cada frase** del guion, al estilo de los comentarios de Instagram, **centrado y con su proporción original** (sin recortes) en la secuencia vertical 1080×1920.

1. Whisper da el tiempo exacto de cada palabra. La narración se parte **por frases**, en la puntuación, con un mínimo de 0,9 s y un máximo de 4 s. Para el ritmo antiguo de 2–3 palabras: `GIF_SEGMENTATION=words`.
2. El LLM recibe esos fragmentos y el catálogo de tu **biblioteca local**. Para cada fragmento elige un GIF de la biblioteca o, si ninguno encaja, propone una búsqueda para **Giphy**.
3. Lo que se descarga de Giphy **se guarda en la biblioteca** con sus etiquetas. Así crece sola y las búsquedas repetidas no gastan cuota (la clave gratuita de Giphy permite 100 búsquedas por hora).
4. En `timeline.xml`, cada GIF se coloca centrado con su proporción original, lo más grande que quepa en 1080 de ancho (`GIF_MAX_WIDTH` / `GIF_MAX_HEIGHT`). Con `--layout square` se recorta a un cuadro 1:1 como antes.
5. **Zoom y transiciones:** todo el tiempo, cada GIF hace zoom (alternando acercar y alejar), se desplaza lentamente en una dirección distinta y se balancea un poco. Además, entra con una transición de unos 9–14 fotogramas, distinta cada vez: `punch`, `pop`, `slide_left`, `slide_right`, `slide_up`, `spin`, `fade` y `shake`. Para usar solo algunas: `GIF_TRANSITIONS=punch,pop,fade`. Para cortes secos: `GIF_TRANSITIONS=none`.
6. **Imágenes fijas:** si un recurso no se mueve y su frase dura más de `GIF_STATIC_MAX_SEC` (2 s), el resto de la frase pasa a otro GIF.

### Tono del guion (`--tone`)

| Tono | Para qué | GIFs | Movimiento |
|---|---|---|---|
| `humor` (por defecto) | Reels de humor | Tu biblioteca local y tus creadores favoritos de Giphy | Dinámico: zoom, balanceo y 8 entradas distintas |
| `serio` | Finanzas y temas serios | Empieza con un GIF de tus creadores favoritos como gancho (`graggletwo`, `Itsburger010`; nunca los de marca de agua) y pone alguno suelto más, como mucho uno de cada siete frases. El resto prioriza el tema: para cada frase, la IA elige: **GIF** genérico de Giphy (conceptos: subida, caída, ahorro), **imagen de DuckDuckGo** (cosas concretas: personas, empresas, logos, sucesos como «Black Monday 1987») o **hueco** sin nada, para que se vea al presentador (presentación, opiniones, conclusiones, preguntas; uno de cada cuatro, aproximadamente) | Sin transiciones (corte seco), con zoom continuo |
| `ultra_serio` | Totalmente serio, cero humor | Vídeo stock de Pexels/Pixabay si tienes clave; si no, Giphy genérico filtrado: solo pasan GIFs cuyo título habla de finanzas, mercados o datos, y se descartan memes, dibujos, series cómicas y reacciones | Sobrio: zoom lento, sin balanceo, solo fundidos y deslizamientos |

- En el lanzador de doble clic se elige con **[1] Humor, [2] Serio o [3] Ultra serio**.
- Para ultra serio conviene poner `PEXELS_API_KEY` (gratis): el vídeo stock es más profesional que los GIFs. Sin clave funciona igual, solo con Giphy.
- Orden de fuentes propio: `SERIO_SOURCES` (GIFs), `SERIO_IMAGE_SOURCES` (imágenes) y `ULTRA_SERIO_SOURCES` en `.env`.
- Huecos del tono serio: si la IA deja menos del 15 % de frases vacías, se añaden huecos repartidos (nunca dos seguidos ni al principio). Cámbialo con `SERIO_GAP_RATIO` (p. ej. `0.25`; `0` = solo los que elija la IA).
- Si Giphy agota su cuota gratuita (100 búsquedas por hora), se desactiva en esa ejecución y los GIFs se sustituyen por imágenes de DuckDuckGo.
- El filtro de ultra serio se basa en el título y el autor de cada GIF de Giphy: es muy estricto, pero si algo se cuela, cámbialo a mano en Premiere.

### Biblioteca local
- **Configuración:** define la carpeta en `.env` con `GIF_LIBRARY_DIR=C:/ruta/a/tu/carpeta` (o usa `--library`). Acepta `.gif`, `.mp4`, `.webm`, `.mov`, `.png`, `.jpg` y `.webp`.
- **Etiquetado automático:** los archivos nuevos se describen con **Gemini** a partir de un fotograma (personaje, emoción y etiquetas en inglés) y se guardan en `library.json`, dentro de esa misma carpeta. **El nombre del archivo da igual**: basta con soltar GIFs en la carpeta. Sin `GEMINI_API_KEY`, se usa el nombre del archivo como etiqueta.
- **Solo favoritos en Giphy:** si hay `GIPHY_PRIORITY_USERS`, Giphy solo busca entre los GIFs de esos creadores y nunca descarga GIFs genéricos. Si la IA no encuentra nada exacto, usa el GIF de la biblioteca más parecido (`GIPHY_ONLY_FAVORITES=0` vuelve a permitir los genéricos).
- **Análisis compartido en el repositorio:** lo que Gemini describe se guarda también en `biblioteca/analisis_gifs.json`, que va en el repositorio. En otro equipo, cualquier GIF con el mismo nombre recupera su descripción sin volver a llamar a Gemini. Los de los creadores favoritos se vuelven a descargar solos. Si `GIF_LIBRARY_DIR` está vacío, se usa la carpeta `biblioteca_gifs` dentro del programa; para tener también tus GIFs propios, cópialos ahí. Tras añadir GIFs, sube el análisis actualizado con `git add biblioteca; git commit -m "Análisis de GIFs"; git push`.
- **Creadores con marca de agua:** `GIPHY_LOW_PRIORITY_USERS=rgull1t` (ya puesto en `.env.example`). Sus GIFs siguen disponibles, pero la IA solo los usa si encajan claramente mejor que los demás.
- **Creadores favoritos de Giphy:** pon `GIPHY_PRIORITY_USERS=graggletwo,rgull1t` en `.env`. Todos sus GIFs se descargan a la biblioteca y una vez al día se comprueba si hay nuevos. Se marcan como **FAVORITO**, y tanto la IA como la búsqueda local los eligen antes que el resto. En las búsquedas normales de Giphy, sus GIFs también salen primero. Solo funciona con perfiles públicos y verificados; si la API no devuelve nada, descarga sus GIFs a mano a la carpeta.
- **Tu humor:**
  - Gemini mira 3 fotogramas de cada GIF (inicio, mitad y final) y escribe en español en qué situación funciona como chiste.
  - En la carpeta de la biblioteca se crean dos archivos que puedes editar:
    - `estilo.txt`: describe con tus palabras tu tipo de humor, por ejemplo «irónico y absurdo, nada de GIFs de oficina genéricos».
    - `notas.txt`: una línea por GIF, con el formato `archivo.mp4 = cuándo lo usarías`.
  - La IA lee los dos archivos antes de elegir, y tus notas pesan más que la descripción automática.
- **Tamaño del cuadro (`--layout square`):** `GIF_SQUARE_SIZE` en `.env` (por defecto `1080`).
- **Modo anterior:** para volver a las escenas de 1,5–6 s con memes, imágenes y vídeo stock a pantalla completa, usa `--mode classic`.

## Proveedores de IA (`--provider`)

| Opción | Motor | Coste | Calidad | Requisitos |
|---|---|---|---|---|
| `cloud` (por defecto) | Groq · `openai/gpt-oss-120b` | Gratis, con límite diario | Muy buena | `GROQ_API_KEY` en `.env` |
| `gemini` | Google · `gemini-flash-latest` | Gratis, con límites por minuto y por día | Muy buena | `GEMINI_API_KEY` en `.env` ([créala aquí](https://aistudio.google.com/apikey)) |
| `local` | Ollama · `qwen2.5:7b` | Gratis y sin límite | Aceptable (modelo pequeño) | Ollama instalado; mejor con GPU |
| `claude` | Claude Code · `sonnet` | Gasta el uso de tu plan Pro/Max | La mejor (más escenas y más variadas) | Claude Code instalado y con sesión iniciada |

- **Ollama:** instala [Ollama](https://ollama.com) y ejecuta `ollama pull qwen2.5:7b`.
- **Claude Code:** ejecuta `claude` una vez y usa `/login` con tu cuenta Pro/Max. auto-broll lo llama en modo no interactivo (`claude -p`), sin herramientas ni MCP y sin guardar la sesión. Para cambiar de modelo, pon `CLAUDE_CODE_MODEL=opus` o `haiku` en `.env`.
- **Gemini:** crea la clave gratis en Google AI Studio. En el nivel gratuito, Google puede usar tus peticiones para mejorar sus productos. Es un buen respaldo cuando se acaba el límite diario de Groq.
- **Groq y Gemini** retiran modelos de vez en cuando. Si el modelo configurado ya no existe, auto-broll elige otro disponible y te avisa. Para fijar uno concreto, usa `GROQ_MODEL` o `GEMINI_MODEL` en `.env`.

## Fuentes de recursos

Para cada escena se prueban las fuentes de su tipo **en orden**, hasta que una descarga sale bien. Las que necesitan clave y no la tienen en `.env` se saltan solas. Sin ninguna clave, todo funciona con DuckDuckGo y las plantillas de memes.

| Tipo de escena | Orden por defecto |
|---|---|
| `meme` | **Giphy** → **Klipy** → Imgflip → memegen.link → webs de memes → DuckDuckGo |
| `image` | DuckDuckGo → Pixabay |
| `stock_video` | Pexels → Pixabay → DuckDuckGo |

| Fuente | Qué aporta | Clave |
|---|---|---|
| **Giphy** | GIFs de reacción en MP4. Es el mismo catálogo de los GIFs de **Instagram**, WhatsApp y Facebook. | `GIPHY_API_KEY` ([dashboard](https://developers.giphy.com/dashboard/), 100 peticiones/hora) |
| **Klipy** | GIFs y memes en MP4; sustituye a Tenor, que Google cerró en junio de 2026 | `KLIPY_API_KEY` ([partner.klipy.com](https://partner.klipy.com/)) |
| **Imgflip** | Las 100 plantillas de memes más usadas del mes | No |
| **memegen.link** | ~200 plantillas clásicas, con enlace a Know Your Meme | No |
| **Webs de memes** | Búsqueda en Know Your Meme, Imgflip, Reddit, 9GAG y Memedroid (a través de DuckDuckGo, sin scraping) | No |
| **DuckDuckGo** | Búsqueda general de imágenes | No |
| **Pexels** / **Pixabay** | Video stock vertical; Pixabay también da fotos libres | `PEXELS_API_KEY` / `PIXABAY_API_KEY` |

- **GIFs:** se descargan en MP4, que Premiere maneja mejor que los `.gif`. Si el GIF dura menos que la escena, `timeline.xml` lo repite en bucle.
- **Memes en el timeline:** se escalan para que **quepan enteros** en el cuadro 9:16, sin recortarse. El resto de recursos se escala para **cubrir** el cuadro completo.
- **Cambiar el orden de las fuentes:** usa `MEME_SOURCES`, `IMAGE_SOURCES` o `STOCK_VIDEO_SOURCES` en `.env` (ver `.env.example`).
- **Origen de cada archivo:** queda en `assets.json`, con la fuente y la página de donde salió. Giphy, Klipy y Pixabay piden que se mencione la fuente; revisa sus condiciones antes de publicar.
- **No disponibles:**
  - Reddit: su API ya no permite acceso sin aprobación.
  - Imgur: no acepta registros nuevos.
  - Know Your Meme: no tiene API.
  - Tenor: cerrado.

## Interfaz gráfica (recomendada)

```powershell
.\.venv\Scripts\pythonw.exe gui.pyw
```

- **Archivos:** elige el audio y el guion, o arrástralos a la ventana. La carpeta de salida se rellena sola, junto al audio.
- **Tono del guion:** Humor, Serio o Ultra serio.
- **Inteligencia artificial:** proveedor y modelo. La lista de modelos se consulta a cada proveedor (se guarda 24 h; ⟳ la actualiza).
- **Si un modelo se agota a mitad:** el trabajo se pone en pausa y aparece un aviso para elegir otro proveedor o modelo. Sigue desde la tanda en la que se quedó, sin repetir la transcripción. Si cancelas, la transcripción queda guardada y la próxima vez se reutiliza.
- **Claves API:** botón arriba a la derecha. Solo muestra si cada clave está puesta (nunca su valor) y permite pegar una nueva; se guarda en `.env`.
- **Opciones avanzadas:** modelo de Whisper, modo y encuadre.
- **Progreso:** los 4 pasos, barra de progreso, registro en vivo con avisos en color, botón Cancelar y, al terminar, «Abrir carpeta» con `timeline.xml` seleccionado.
- La ventana recuerda tus últimas elecciones (`%USERPROFILE%\.auto-broll\gui.json`).
- El trabajo pesado corre en un proceso aparte: la ventana no se congela.

Acceso directo en el escritorio:

```powershell
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\auto-broll.lnk")
$lnk.TargetPath = "$PWD\.venv\Scripts\pythonw.exe"
$lnk.Arguments = "`"$PWD\gui.pyw`""
$lnk.WorkingDirectory = "$PWD"
$lnk.Save()
```

En la terminal (sin ventana), si un modelo se agota, `main.py` pregunta igual: escribe `gemini`, `cloud:openai/gpt-oss-20b`, etc., o pulsa Enter para cancelar (código de salida 3). También puedes fijar el modelo con `--model`.

## Lanzador con doble clic (Windows, consola)

`run_auto_broll.ps1` abre un selector para el audio y otro para el guion (puedes cancelar el del guion si no tienes). También puedes arrastrar el `.mp3` y el `.txt` juntos sobre el acceso directo. Después te pregunta el tono del guion (humor, serio o ultra serio) y qué proveedor usar y, al terminar, abre la carpeta de salida, que se crea junto al audio.

Para crear el acceso directo en el escritorio:

```powershell
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut("$([Environment]::GetFolderPath('Desktop'))\auto-broll.lnk")
$lnk.TargetPath = "powershell.exe"
$lnk.Arguments = "-NoProfile -ExecutionPolicy Bypass -File `"$PWD\run_auto_broll.ps1`""
$lnk.WorkingDirectory = "$PWD"
$lnk.Save()
```

## Uso

```powershell
# Uso diario (Groq). Solo con el audio:
python main.py --audio "C:\LaFe\salida\locucion.mp3"

# Con el guion original, para que respete la ortografía, los nombres propios y las anotaciones [entre corchetes]:
python main.py --audio "C:\LaFe\salida\locucion.mp3" --script "C:\LaFe\guiones\video01.txt"

# Uso intensivo, sin límite diario (Ollama local) y un modelo Whisper más preciso:
python main.py --audio .\locucion.wav --script .\guion.txt --provider local --whisper-model small

# Con Gemini (gratis, respaldo de Groq):
python main.py --audio .\locucion.mp3 --script .\guion.txt --provider gemini

# Con Claude Code (usa tu plan Pro/Max):
python main.py --audio .\locucion.mp3 --script .\guion.txt --provider claude

# Guion de finanzas: serio (algún toque de humor) o ultra serio (nada de humor):
python main.py --audio .\locucion.mp3 --script .\guion.txt --tone serio
python main.py --audio .\locucion.mp3 --script .\guion.txt --tone ultra_serio

# Carpeta de salida propia y reutilización de transcript/scenes ya generados:
python main.py --audio .\locucion.mp3 --output .\broll_video01 --reuse
```

| Opción | Descripción |
|---|---|
| `--audio` | Audio de locución `.mp3` o `.wav` (**requerido**) |
| `--script` | Guion original `.txt` (opcional) |
| `--output` | Carpeta donde se crea la del proyecto, con el nombre del audio (por defecto, la carpeta actual) |
| `--tone` | `humor` (por defecto), `serio` o `ultra_serio` (ver «Tono del guion») |
| `--model` | Modelo concreto del proveedor (p. ej. `openai/gpt-oss-20b`, `gemini-flash-lite-latest`, `opus`) |
| `--provider` | `cloud` (Groq, por defecto), `gemini`, `local` (Ollama) o `claude` (Claude Code) |
| `--whisper-model` | `tiny`, `base` (por defecto), `small`, `medium`, `large-v3` |
| `--reuse` | Reutiliza `transcript.json` / `scenes.json` si ya existen |
| `-v` | Logs detallados |

### Salida

```
locucion/            # una carpeta por vídeo, con el nombre del audio
├── transcript.json   # segmentos de Whisper (depuración)
├── scenes.json       # escenas del LLM, ya validadas y sin solapes
├── assets.json       # qué archivo corresponde a cada escena y de dónde salió
├── assets/           # broll_001.jpg, broll_002.png, broll_003.mp4 …
└── timeline.xml      # XMEML v4 para Premiere Pro
```

Cada vídeo nuevo crea su propia carpeta (`locucion`, y `locucion_2` si repites el nombre): nunca se borra ni se sobrescribe lo anterior, así puedes seguir con Premiere abierto en un vídeo mientras generas otro. Con `--reuse` se reutiliza la transcripción y el análisis de la carpeta existente, y los recursos y el timeline nuevos se guardan al lado (`assets_2`, `timeline_2.xml`).

Si quieres cambiar una búsqueda, edita `scenes.json` y vuelve a ejecutar el comando con `--reuse`. Así no se vuelve a transcribir ni a llamar al LLM.

## Probar el pipeline paso a paso

1. Genera el video y la locución con LaFe-tool. Por ejemplo, `locucion.mp3` y el guion `guion.txt`.
2. Ejecuta:
   ```powershell
   python main.py --audio .\locucion.mp3 --script .\guion.txt -v
   ```
3. Revisa `locucion\scenes.json`: los tiempos deben coincidir con lo que se oye y las `search_query` deben estar en inglés.
4. Revisa `locucion\assets\`: los archivos van numerados en orden cronológico.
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
