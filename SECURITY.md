# Security policy

FCG Workbench is a local research application. It reads and writes paths chosen
by the local user and therefore must remain bound to the loopback interface.
The bundled launcher starts the service at `127.0.0.1:8765`; do not expose it
to a LAN, the Internet, or a reverse proxy.

Please report suspected security issues privately to the repository maintainer
rather than opening a public issue with sensitive details.
