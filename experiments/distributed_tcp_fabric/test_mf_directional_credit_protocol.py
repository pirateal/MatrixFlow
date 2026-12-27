"""Tests for independent MatrixFlow directional credit wire semantics."""
import socket
import unittest

from mf_directional_credit_protocol import (
    AbsoluteCreditLedger, RESULT_STREAM, TASK_STREAM,
    make_credit_frame, parse_credit_frame,
)
from mf_tcp_protocol import Frame, recv_frame, send_frame


class DirectionalCreditProtocolTests(unittest.TestCase):
    def test_task_and_result_grants_are_distinct_streams(self):
        task = make_credit_frame(1, 1, TASK_STREAM, 32)
        result = make_credit_frame(2, 1, RESULT_STREAM, 7)
        self.assertEqual(parse_credit_frame(task).absolute_limit, 32)
        self.assertEqual(parse_credit_frame(result).absolute_limit, 7)
        self.assertNotEqual(parse_credit_frame(task).stream_id,
                            parse_credit_frame(result).stream_id)

    def test_credit_frame_round_trip_over_tcp_socketpair(self):
        left, right = socket.socketpair()
        frame = make_credit_frame(2, 9, RESULT_STREAM, 13)
        try:
            send_frame(left, frame)
            self.assertEqual(parse_credit_frame(recv_frame(right)),
                             parse_credit_frame(frame))
        finally:
            left.close()
            right.close()

    def test_absolute_grants_do_not_accumulate_on_replay(self):
        ledger = AbsoluteCreditLedger()
        first = make_credit_frame(1, 1, TASK_STREAM, 16)
        newer = make_credit_frame(1, 2, TASK_STREAM, 8)
        self.assertTrue(ledger.apply(first))
        self.assertTrue(ledger.apply(newer))
        self.assertFalse(ledger.apply(first))
        self.assertEqual(ledger.limit, 8)

    def test_each_direction_has_its_own_ledger(self):
        downlink = AbsoluteCreditLedger()
        uplink = AbsoluteCreditLedger()
        downlink.apply(make_credit_frame(1, 1, TASK_STREAM, 48))
        uplink.apply(make_credit_frame(2, 1, RESULT_STREAM, 12))
        self.assertEqual((downlink.limit, uplink.limit), (48, 12))

    def test_invalid_stream_and_bounds_rejected(self):
        with self.assertRaises(ValueError):
            make_credit_frame(1, 1, 99, 4)
        with self.assertRaises(ValueError):
            make_credit_frame(1, 1, TASK_STREAM, 1_000_001)
        malformed = Frame(10, 1, 1, b"bad")
        with self.assertRaises(ValueError):
            parse_credit_frame(malformed)

    def test_wrong_frame_type_rejected(self):
        with self.assertRaises(ValueError):
            parse_credit_frame(Frame(3, 1, 1, b""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
