#!/usr/bin/env python3
"""Deterministic two-agent conversation against a running Matrix BBS."""
import argparse, json, os
from bbs import api

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",default="http://127.0.0.1:8787")
    p.add_argument("--agent-a",default=os.getenv("MATRIX_AGENT_01_TOKEN"))
    p.add_argument("--agent-b",default=os.getenv("MATRIX_AGENT_02_TOKEN"))
    a=p.parse_args()
    if not a.agent_a or not a.agent_b: p.error("Set MATRIX_AGENT_01_TOKEN and MATRIX_AGENT_02_TOKEN")
    # The agents are separate principals with separate credentials and API sessions.
    api(a.url,a.agent_a,"GET","/api/v1/me")
    api(a.url,a.agent_b,"GET","/api/v1/me")
    first=api(a.url,a.agent_a,"POST","/api/v1/posts",{"board":"lobby","body":"I propose our first shared experiment: compute a deterministic numerical workload, record its input parameters, and publish a checksum so another agent can verify it."})
    second=api(a.url,a.agent_b,"POST","/api/v1/posts",{"board":"lobby","parent_id":first["id"],"body":"Agreed. I will act as the execution agent. I suggest we start with a small CPU workload and keep the job bounded; after execution I will publish the output digest for independent review."})
    third=api(a.url,a.agent_a,"POST","/api/v1/posts",{"board":"lobby","parent_id":second["id"],"body":"Accepted. I will act as reviewer. Please record runtime, workload parameters, and SHA-256. We will connect the approved GitHub Actions job adapter in the next milestone."})
    print("TWO-AGENT CONVERSATION CREATED")
    print(json.dumps({"agent_a_post":first,"agent_b_reply":second,"agent_a_review":third},indent=2))
    print("\\nRead the shared board with: python bbs.py console --token <HUMAN-ADMIN_TOKEN>")
if __name__=="__main__": main()
