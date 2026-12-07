"""HTTPS: certificate loading, serving over TLS, and the command line serving TLS end to end."""
import asyncio
import shutil
import socket
import ssl
import subprocess
import sys
import time

import pytest
from tornado.httpclient import AsyncHTTPClient
from tornado.httpserver import HTTPServer
from tornado.testing import bind_unused_port

from cgnd_web.app import make_app, tls_context

PAGES = ['/', '/gene/ENSG01', '/gene/ENSG01/spatial.svg', '/no/such/page', '/static/css/site.css']


def self_signed(directory, name):
    """A throwaway certificate for localhost / 127.0.0.1 and its key, as (certfile, keyfile)."""
    cert, key = directory / f'{name}.crt', directory / f'{name}.key'
    subprocess.run(['openssl', 'req', '-x509', '-newkey', 'ec', '-pkeyopt', 'ec_paramgen_curve:P-256', '-nodes',
                    '-days', '1', '-subj', '/CN=localhost', '-addext', 'subjectAltName=DNS:localhost,IP:127.0.0.1',
                    '-keyout', key, '-out', cert], check=True, capture_output=True)
    return cert, key


@pytest.fixture(scope='module')
def cert(tmp_path_factory):
    if not shutil.which('openssl'):
        pytest.skip('openssl not installed')
    return self_signed(tmp_path_factory.mktemp('tls'), 'site')


def fetch_all(app, paths, cert=None):
    """Responses to paths from a server for app: HTTPS if given (certfile, keyfile), checking the certificate
    against that same file (self-signed) rather than turning verification off."""
    async def go():
        sock, port = bind_unused_port()
        httpd = HTTPServer(app, ssl_options=cert and tls_context(*cert))
        httpd.add_sockets([sock])
        try:
            return [await AsyncHTTPClient().fetch(f'{"https" if cert else "http"}://127.0.0.1:{port}{p}',
                                                  raise_error=False, ca_certs=cert and str(cert[0]))
                    for p in paths]
        finally:
            httpd.stop()
    return asyncio.run(go())


def test_https_serves_every_kind_of_response(db, cert):
    responses = fetch_all(make_app(db), PAGES, cert)
    assert [r.code for r in responses] == [200, 200, 200, 404, 200]
    for path, r in zip(PAGES, responses):
        assert r.headers['X-Content-Type-Options'] == 'nosniff', path
        assert 'Strict-Transport-Security' not in r.headers, path  # the domain is HSTS preloaded


def test_tls_context(cert, tmp_path):
    certfile, keyfile = cert
    context = tls_context(certfile, keyfile)
    assert context.minimum_version >= ssl.TLSVersion.TLSv1_2
    combined = tmp_path / 'combined.pem'  # key inside the certificate file: no keyfile needed
    combined.write_bytes(certfile.read_bytes() + keyfile.read_bytes())
    tls_context(combined)
    other_cert, other_key = self_signed(tmp_path, 'other')
    with pytest.raises(ssl.SSLError):  # a key that is not the certificate's
        tls_context(certfile, other_key)
    with pytest.raises(OSError):
        tls_context(tmp_path / 'missing.pem', keyfile)


def run(*args, timeout=60):
    return subprocess.run([sys.executable, '-m', 'cgnd_web', *map(str, args)], capture_output=True, text=True,
                          timeout=timeout)


def test_command_line_refuses_bad_tls_arguments(db, cert, tmp_path):
    certfile, keyfile = cert
    r = run('--db', db, '--keyfile', keyfile)
    assert r.returncode != 0 and '--keyfile needs --certfile' in r.stderr
    r = run('--db', db, '--certfile', tmp_path / 'missing.pem', '--keyfile', keyfile)
    assert r.returncode != 0 and 'Cannot load the TLS certificate' in r.stderr
    _, other_key = self_signed(tmp_path, 'other')
    r = run('--db', db, '--certfile', certfile, '--keyfile', other_key)
    assert r.returncode != 0 and 'Cannot load the TLS certificate' in r.stderr


def test_command_line_serves_https(db, cert):
    certfile, keyfile = cert
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, '-m', 'cgnd_web', '--db', str(db), '--port', str(port),
                               '--address', '127.0.0.1', '--certfile', str(certfile), '--keyfile', str(keyfile)],
                              stderr=subprocess.PIPE, text=True)
    try:
        context = ssl.create_default_context(cafile=certfile)
        for _ in range(100):  # the server imports matplotlib and friends first
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=1) as raw, \
                        context.wrap_socket(raw, server_hostname='localhost') as tls:
                    version = tls.version()  # before the server closes the connection
                    tls.sendall(b'GET /gene/ENSG01 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n')
                    reply = b''.join(iter(lambda: tls.recv(65536), b''))
                break
            except (ConnectionRefusedError, ssl.SSLEOFError, OSError):
                assert server.poll() is None, server.stderr.read()
                time.sleep(0.2)
        else:
            pytest.fail('server did not start')
        head = reply.split(b'\r\n\r\n')[0].decode()
        assert head.startswith('HTTP/1.1 200')
        assert version in ('TLSv1.2', 'TLSv1.3')
        with socket.create_connection(('127.0.0.1', port), timeout=5) as raw:  # plain HTTP to the TLS port
            raw.sendall(b'GET / HTTP/1.1\r\nHost: localhost\r\n\r\n')
            try:
                assert not raw.recv(100).startswith(b'HTTP/')  # no page served without TLS
            except ConnectionResetError:
                pass  # or the connection is simply dropped
    finally:
        server.terminate()
        server.wait(10)
    assert 'Serving on https://127.0.0.1' in server.stderr.read()
