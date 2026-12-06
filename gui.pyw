"""auto-broll con interfaz gráfica. Doble clic, o arrastra el audio y el guion encima.

Ejecútalo con el Python del entorno virtual: .venv\\Scripts\\pythonw.exe gui.pyw
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.gui import main  # noqa: E402

if __name__ == "__main__":
    main()
