import hashlib

def sha256_stream(stream, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(chunk_size), b''):
        digest.update(chunk)
    return digest.hexdigest()
