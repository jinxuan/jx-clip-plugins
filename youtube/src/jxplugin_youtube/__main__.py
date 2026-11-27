from jxplugin_shared import serve

from . import VERSION
from .plugin import process

serve("youtube", VERSION, process)
