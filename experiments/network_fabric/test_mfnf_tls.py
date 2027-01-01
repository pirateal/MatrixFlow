import asyncio
import os
import ssl
import unittest

from mfnf_protocol import DATA, ACK, Frame, ProtocolError, read_frame, write_frame
from mfnf_tls import create_client_context, create_server_context

KEY = b"t" * 32


class TLSContextTests(unittest.TestCase):
    def setUp(self):
        self.cert = os.environ.get("MFNF_TEST_CERT", "")
        self.key = os.environ.get("MFNF_TEST_KEY", "")
        if not self.cert or not self.key:
            self.skipTest("ephemeral TLS test identity not configured")

    def test_client_requires_trusted_certificate_and_hostname(self):
        context = create_client_context(self.cert)
        self.assertTrue(context.check_hostname)
        self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
        self.assertGreaterEqual(context.minimum_version, ssl.TLSVersion.TLSv1_2)

    def test_server_requires_valid_identity_but_not_client_certificates(self):
        context = create_server_context(self.cert, self.key)
        self.assertEqual(context.verify_mode, ssl.CERT_NONE)
        self.assertGreaterEqual(context.minimum_version, ssl.TLSVersion.TLSv1_2)

    def test_invalid_identity_paths_are_protocol_errors(self):
        with self.assertRaises(ProtocolError):
            create_server_context("", self.key)
        with self.assertRaises(ProtocolError):
            create_server_context("/missing/cert.pem", "/missing/key.pem")


class TLSStreamIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_tls_stream_round_trip_with_binary_frame(self):
        cert = os.environ["MFNF_TEST_CERT"]
        key = os.environ["MFNF_TEST_KEY"]
        server_context = create_server_context(cert, key)
        client_context = create_client_context(cert)

        async def handler(reader, writer):
            try:
                request = await read_frame(reader, KEY)
                await write_frame(
                    writer, Frame(ACK, request.sequence, b"tls-ack"), KEY
                )
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(
            handler, "127.0.0.1", 0, ssl=server_context
        )
        port = server.sockets[0].getsockname()[1]
        async with server:
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", port, ssl=client_context,
                server_hostname="localhost"
            )
            try:
                tls = writer.get_extra_info("ssl_object")
                self.assertIn(tls.version(), ("TLSv1.2", "TLSv1.3"))
                await write_frame(writer, Frame(DATA, 41, b"tls-payload"), KEY)
                response = await asyncio.wait_for(read_frame(reader, KEY), 5)
                self.assertEqual(response, Frame(ACK, 41, b"tls-ack"))
            finally:
                writer.close()
                await writer.wait_closed()


if __name__ == "__main__":
    unittest.main()
