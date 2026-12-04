"""Where the server writes: the pidfile the boot guard reads, and the serve and memory logs.

The pidfile guards one resident model per user account: the machine's memory is shared by every deployment on it, and two resident models is a state it does not recover from, so every deployment's boot guard has to find the same file. So of Locus's own state it alone is kept outside a deployment: at .cache/locus/mlx-server.pid in the home folder of the user's account, found from the account itself and not from the environment, so no process the user runs, whatever its HOME or XDG_CACHE_HOME, finds another pidfile and boots a second resident model past the first. Another account on the same machine has a pidfile of its own: its server is kept out only by serve.py's check that nothing else holds the port, which catches it when the two bind the same one.
The logs are state the deployment accretes, so they live under its data/ directory (deployment.py owns the name), resolved from cwd at the moment of use like every accreted family — the server opens its log at boot, so a boot outside a deployment still fails loud there, and importing this module depends on no cwd.
"""

import os
import pwd
from pathlib import Path

from locus.evidence.deployment import DATA_DIR, deployment_root

PIDFILE = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".cache" / "locus" / "mlx-server.pid"


def mlx_data() -> Path:
    return deployment_root() / DATA_DIR / "mlx"


def serve_log() -> Path:
    return mlx_data() / "serve.log"


def memory_log() -> Path:
    return mlx_data() / "memory.jsonl"


def rendered_prompt() -> Path:
    """The last request's rendered prompt, as the server handed it to the tokenizer (serve.py's install_prompt_recording writes it, latest request winning)."""
    return mlx_data() / "rendered_prompt.txt"


# The telemetry samples at 1Hz for the life of every request, on a server that stays resident for days.
# The log rolls at this size, one generation back.
MEMORY_LOG_MAX_BYTES = 64 * 1024**2
