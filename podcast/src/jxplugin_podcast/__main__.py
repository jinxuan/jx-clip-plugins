from jxplugin_shared import serve

from . import VERSION
from .pipeline import run

serve("podcast", VERSION, run)
