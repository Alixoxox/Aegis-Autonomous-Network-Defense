"""Real TLS records for offline captures, using stdlib MemoryBIO and no sockets.

The bundled certificate AND private key are public offline fixtures. Never use
them for a live service. OpenSSL supplies crypto entropy: wire ciphertext is
not bit reproducible from the generator's scenario seed.
"""

from functools import lru_cache
from pathlib import Path
import ssl


@lru_cache(maxsize=1)
def fixture_contexts():
    fixtures = Path(__file__).with_name("fixtures")
    certificate = str(fixtures / "offline-tls-cert.pem")
    private_key = str(fixtures / "offline-tls-key.pem")
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.load_verify_locations(cafile=certificate)
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(certificate, private_key)
    for context in (client, server):
        context.minimum_version = context.maximum_version = ssl.TLSVersion.TLSv1_2
        context.set_ciphers("ECDHE-RSA-AES128-GCM-SHA256")
        context.options |= ssl.OP_NO_TICKET
        context.set_alpn_protocols(["http/1.1"])
    return client, server


def tls_session(flow, start, exchanges):
    """Capture a verified TLS handshake, encrypted HTTP exchanges and shutdown.

    `exchanges` has the same (request, response, pause) shape as tcp_session.
    Bytes are encrypted and decrypted by OpenSSL; Scapy carries only TLS wire
    bytes. No SSLObject, socket or certificate ever connects to a network.
    """
    incoming = [ssl.MemoryBIO(), ssl.MemoryBIO()]
    outgoing = [ssl.MemoryBIO(), ssl.MemoryBIO()]
    client_context, server_context = fixture_contexts()
    peers = [client_context.wrap_bio(incoming[0], outgoing[0], server_hostname="svc.local"),
             server_context.wrap_bio(incoming[1], outgoing[1], server_side=True)]
    flow.open(start)

    def flush(side):
        wire = outgoing[side].read()
        if wire:
            flow.transfer(side, flow.last + flow.delay(side), wire)
            incoming[1 - side].write(wire)

    completed = [False, False]
    for _ in range(20):
        for side in (0, 1):
            if not completed[side]:
                try:
                    peers[side].do_handshake()
                    completed[side] = True
                except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                    pass
                flush(side)
        if all(completed):
            break
    else:
        raise ValueError("Offline TLS fixture did not complete its bounded handshake.")

    def send(side, plaintext):
        for offset in range(0, len(plaintext), 16384):
            chunk = plaintext[offset:offset + 16384]
            written = peers[side].write(chunk)
            if written != len(chunk):
                raise ValueError("Offline TLS fixture could not write a complete application chunk.")
            flush(side)
            received = bytearray()
            while len(received) < len(chunk):
                received.extend(peers[1 - side].read(len(chunk) - len(received)))
            if bytes(received) != chunk:
                raise ValueError("Offline TLS application bytes did not round-trip.")

    for request, response, pause in exchanges:
        send(0, request)
        send(1, response)
        flow.last += pause
    negotiated = {"tls_version": peers[0].version(), "tls_cipher": peers[0].cipher()[0],
                  "tls_alpn": peers[0].selected_alpn_protocol(), "tls_wire_seed_reproducible": False,
                  "tls_fixture_identity": "public_offline_fixture_svc.local"}
    # Client close_notify, server close_notify, then complete client unwrap.
    for side in (0, 1, 0):
        try:
            peers[side].unwrap()
        except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
            pass
        flush(side)
    flow.close(flow.last)
    return negotiated
