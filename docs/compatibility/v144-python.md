# NeuroMod2 v144 runtime requirements

Use Python 3.11 or newer with SQLite serialization enabled for the evidence router and offline audit. The historical source package declares Python 3.10, but its router uses sqlite3.Connection.deserialize and its audit uses hashlib.file_digest. Both require 3.11 or newer.
