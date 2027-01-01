#!/usr/bin/env python3
import tempfile
import unittest
from pathlib import Path

from fencing import FenceCoordinator, FenceError, FenceReceiptValidator


class FenceReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.db=Path(self.temp.name)/"controller.sqlite3"
        self.now=1000.0
        self.validator=FenceReceiptValidator({"test-provider"},
            lambda authority,receipt: authority=="test-provider" and receipt["proof"]["signature"]=="valid-signature",
            max_age_seconds=300,max_future_skew_seconds=30)
        self.coordinator=FenceCoordinator(self.db,self.validator)
        self.request={"operation_id":"fence-op-001","vm_id":"vm-source-01",
            "source_worker_id":"worker-a","infrastructure_instance_id":"instance-123",
            "instance_generation":"generation-7","source_execution_epoch":4}
        self.coordinator.begin(**self.request)

    def tearDown(self):
        self.temp.cleanup()

    def receipt(self):
        return {"version":1,"authority_id":"test-provider","adapter_id":"provider-adapter-v1",
            "source_worker_id":"worker-a","infrastructure_instance_id":"instance-123",
            "instance_generation":"generation-7","source_execution_epoch":4,
            "operation_id":"fence-op-001","status":"fenced","observed_at":999.0,
            "evidence_ref":"provider-operation/abc123","restart_blocked":True,
            "proof":{"key_id":"provider-key-1","signature":"valid-signature"}}

    def test_valid_independent_receipt_moves_requested_operation_to_fenced(self):
        result=self.coordinator.accept_receipt("fence-op-001",self.receipt(),now=self.now)
        self.assertEqual(result["state"],"fenced")
        self.assertEqual(result["receipt"]["infrastructure_instance_id"],"instance-123")
        self.assertIsNone(result["error"])

    def test_unknown_authority_invalid_signature_and_wrong_instance_are_rejected(self):
        receipt=self.receipt(); receipt["authority_id"]="untrusted-provider"
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)
        receipt=self.receipt(); receipt["proof"]["signature"]="forged"
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)
        receipt=self.receipt(); receipt["infrastructure_instance_id"]="other-instance"
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)

    def test_stale_future_and_restartable_receipts_are_rejected(self):
        receipt=self.receipt(); receipt["observed_at"]=1.0
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)
        receipt=self.receipt(); receipt["observed_at"]=self.now+60
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)
        receipt=self.receipt(); receipt["restart_blocked"]=False
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)

    def test_uncertain_operation_survives_controller_restart_and_accepts_same_receipt(self):
        uncertain=self.coordinator.mark_uncertain("fence-op-001","provider request timed out")
        self.assertEqual(uncertain["state"],"fencing_uncertain")
        restarted=FenceCoordinator(self.db,self.validator)
        fenced=restarted.accept_receipt("fence-op-001",self.receipt(),now=self.now)
        self.assertEqual(fenced["state"],"fenced")
        same=restarted.accept_receipt("fence-op-001",self.receipt(),now=self.now)
        self.assertEqual(same["state"],"fenced")

    def test_operation_id_is_idempotent_but_cannot_change_source_generation(self):
        again=self.coordinator.begin(**self.request)
        self.assertEqual(again["state"],"fencing_requested")
        changed={**self.request,"instance_generation":"generation-8"}
        with self.assertRaises(FenceError):
            self.coordinator.begin(**changed)

    def test_receipt_schema_is_exact_and_operation_identity_is_bound(self):
        receipt=self.receipt(); receipt["extra"]="not-allowed"
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)
        receipt=self.receipt(); receipt["operation_id"]="another-operation"
        with self.assertRaises(FenceError):
            self.coordinator.accept_receipt("fence-op-001",receipt,now=self.now)


if __name__=="__main__":
    unittest.main()
