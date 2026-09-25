# Make `python -m src` open the GUI launcher
import utils.clients
import utils.http_session
import utils.transport
import utils.session
from .gui_app import main

if __name__ == "__main__":
    main()
