import unittest
from realtime_protocol import RealtimeSessions
class RealtimeProtocolTests(unittest.TestCase):
 def setUp(self):
  self.sessions=RealtimeSessions(b"x"*32); self.tickets=self.sessions.create("phone-user","matrixflow-ai")
 def test_offer_answer_route_to_other_participant(self):
  sid=self.tickets["session_id"]
  self.sessions.send(sid,"phone-user",self.tickets["owner_ticket"],{"type":"offer","sdp":"v=0\r\n"})
  self.assertEqual(self.sessions.receive(sid,"matrixflow-ai",self.tickets["peer_ticket"])[0]["event"]["type"],"offer")
  self.sessions.send(sid,"matrixflow-ai",self.tickets["peer_ticket"],{"type":"answer","sdp":"v=0\r\n"})
  self.assertEqual(self.sessions.receive(sid,"phone-user",self.tickets["owner_ticket"])[0]["event"]["type"],"answer")
 def test_wrong_identity_and_ticket_rejected(self):
  with self.assertRaises(PermissionError): self.sessions.receive(self.tickets["session_id"],"intruder","x")
  with self.assertRaises(PermissionError): self.sessions.receive(self.tickets["session_id"],"phone-user","bad")
 def test_media_payload_is_not_signalling(self):
  with self.assertRaises(ValueError):
   self.sessions.send(self.tickets["session_id"],"phone-user",self.tickets["owner_ticket"],{"type":"video","frame":"base64"})
 def test_oversized_sdp_rejected(self):
  with self.assertRaises(ValueError):
   self.sessions.send(self.tickets["session_id"],"phone-user",self.tickets["owner_ticket"],{"type":"offer","sdp":"x"*13000})
 def test_close_invalidates_ticket(self):
  sid=self.tickets["session_id"]; self.sessions.close(sid,"phone-user",self.tickets["owner_ticket"])
  with self.assertRaises(PermissionError): self.sessions.receive(sid,"matrixflow-ai",self.tickets["peer_ticket"])
if __name__=="__main__": unittest.main()
