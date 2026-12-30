import json
import tempfile
import unittest
from pathlib import Path

from cryptography.exceptions import InvalidTag

from postgres_probe_crypto import create_keypair, decrypt_payload, encrypt_payload


class PostgresProbeCryptoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.private = self.root / "private.key"
        self.public = self.root / "public.json"
        self.payload = self.root / "payload.json"
        self.envelope = self.root / "credential.enc.json"
        self.decrypted = self.root / "decrypted.json"
        self.run_id = "test-run-123"
        self.slot = "controller-a"

    def test_only_matching_ephemeral_private_key_decrypts_credentials(self):
        create_keypair(self.private, self.public, self.run_id, self.slot)
        self.payload.write_text(json.dumps({"database_url": "postgresql://user:secret@host/db"}))
        encrypt_payload(self.public, self.payload, self.envelope, self.run_id, self.slot)
        decrypt_payload(self.private, self.envelope, self.decrypted, self.run_id, self.slot)
        self.assertEqual(json.loads(self.decrypted.read_text()), json.loads(self.payload.read_text()))
        self.assertEqual(self.private.stat().st_mode & 0o777, 0o600)

    def test_envelope_is_bound_to_workflow_run_and_controller_slot(self):
        create_keypair(self.private, self.public, self.run_id, self.slot)
        self.payload.write_text('{"token":"never-log-this"}')
        encrypt_payload(self.public, self.payload, self.envelope, self.run_id, self.slot)
        with self.assertRaises(ValueError):
            decrypt_payload(self.private, self.envelope, self.decrypted, self.run_id, "controller-b")
        with self.assertRaises(ValueError):
            decrypt_payload(self.private, self.envelope, self.decrypted, "other-run", self.slot)


    def test_two_runner_workflow_materializes_each_matrix_slot(self):
        workflow = (
            Path(__file__).resolve().parents[3]
            / ".github"
            / "workflows"
            / "matrixflow-two-runner-postgres-failover.yml"
        )
        source = workflow.read_text(encoding="utf-8")
        self.assertNotIn("__SLOT__", source)
        self.assertIn("CONTROLLER_SLOT: ${{ matrix.slot }}", source)
        self.assertIn("mf-pgprobe-key-${{ matrix.slot }}", source)
        self.assertIn("mf-pgprobe-result-${{ matrix.slot }}", source)


    def test_temporary_postgres_host_exports_url_before_alembic(self):
        workflow = (
            Path(__file__).resolve().parents[3]
            / ".github"
            / "workflows"
            / "matrixflow-two-runner-postgres-failover.yml"
        )
        source = workflow.read_text(encoding="utf-8")
        assignment = source.index("DATABASE_URL='postgresql+psycopg://")
        exported = source.index("export DATABASE_URL", assignment)
        migration = source.index("alembic upgrade head", assignment)
        self.assertLess(exported, migration)

    def test_ciphertext_tampering_is_rejected(self):
        create_keypair(self.private, self.public, self.run_id, self.slot)
        self.payload.write_text('{"password":"temporary"}')
        encrypt_payload(self.public, self.payload, self.envelope, self.run_id, self.slot)
        doc = json.loads(self.envelope.read_text())
        doc["ciphertext"] = doc["ciphertext"][:-4] + "AAAA"
        self.envelope.write_text(json.dumps(doc))
        with self.assertRaises(InvalidTag):
            decrypt_payload(self.private, self.envelope, self.decrypted, self.run_id, self.slot)


if __name__ == "__main__":
    unittest.main()
